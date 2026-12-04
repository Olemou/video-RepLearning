#!/usr/bin/env python3
"""Synthetic known-region control: train local direct probes, not a real spill head."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from sklearn.metrics import average_precision_score
from audit_known_cause_spatial import (
    BASE, SEED, AMP, PATCH, CONTENT, SQUARE, digest, load_inputs,
    episode_pixels, group_specs, map_stats)
from vision_model.training.online_trajectory import autocast_for
from vision_model.interpretability.map_geometry import nonnegative_evidence_colors

LAYERS=("patch_embed","block05","block11","final_norm")


def descriptors(tokens):
    """Local 3x3 feature neighborhood; only patch_embed has finite pixel support."""
    x=F.layer_norm(tokens.float(),(tokens.shape[-1],))
    shape=x.shape
    a=x.reshape(-1,16,16,shape[-1]).permute(0,3,1,2)
    neighbor=F.avg_pool2d(a,3,1,1,count_include_pad=False)
    b=(a-neighbor).permute(0,2,3,1).reshape(shape)
    return torch.cat((x,b),-1)


@torch.no_grad()
def extract(enc,px,device):
    captures={}
    handles=[]
    for name,mod in zip(LAYERS,(enc.patch_embed,enc.blocks[5],enc.blocks[11],enc.norm)):
        def hook(_m,_inp,out,key=name):
            captures[key]=out[:,-256:].detach()
        handles.append(mod.register_forward_hook(hook))
    rows={key:[] for key in LAYERS}
    mean=[]
    try:
        for k in range(1,7):
            clip=px[0,:,:2*k].permute(0,2,1,3,4).contiguous().to(device)
            with autocast_for(device): z=enc(clip)
            mean.append(z[:,-256:].mean(1).float().cpu())
            for key in LAYERS:rows[key].append(captures[key].half().cpu())
        return {key:torch.stack(value,1) for key,value in rows.items()},torch.stack(mean,1)
    finally:
        for h in handles:h.remove()


def masks_for(rows):
    mask=torch.zeros(len(rows)*2,2,6,16,16,dtype=torch.bool)
    for j,r in enumerate(rows):
        mask[2*j+1,0,:,r["row"]:r["row"]+SQUARE,r["col"]:r["col"]+SQUARE]=True
        mask[2*j+1,1]=mask[2*j+1,0].flip(-1)
    return mask


def render_local(path,img,fields,mask,name):
    panel=Image.new("RGB",((len(fields)+1)*256,296),"white")
    d=ImageDraw.Draw(panel); d.text((3,4),name+" | synthetic score, NOT liquid",fill="black")
    panel.paste(Image.fromarray(img.permute(1,2,0).numpy()),(0,40))
    y,x=mask.nonzero().min(0).values.tolist()
    yy,xx=mask.nonzero().max(0).values.tolist()
    d.rectangle((x*16,40+y*16,16*(xx+1)-1,40+16*(yy+1)-1),outline="yellow",width=2)
    d.text((3,23),"Known synthetic support",fill="black")
    for j,(name,field) in enumerate(fields.items(),1):
        colors=nonnegative_evidence_colors(field,scale=1.)
        expanded=F.interpolate(colors.permute(2,0,1)[None].float(),size=(256,256),mode="nearest")[0].permute(1,2,0)
        overlay=(.65*expanded+.35*img.permute(1,2,0)).clamp(0,255).byte()
        panel.paste(Image.fromarray(overlay.numpy()),(j*256,40))
        d.text((j*256+3,23),name,fill="black")
    panel.save(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Real single-GPU step required")
    torch.set_num_threads(4)
    device=torch.device("cuda")
    c,encoder,_=load_inputs()
    meta=json.loads((a.output.parent/"fit/results.json").read_text())
    if meta["prepared_sha256"]!=digest(BASE/"prepared/prepared.pt") or meta["encoder_sha256"]!=c["metadata"]["encoder_sha256"]:
        raise RuntimeError("Fit input identity mismatch")
    fixed=torch.load(a.output.parent/"fit/features.pt",map_location="cpu",weights_only=False)
    rows=group_specs(c)
    if rows!=fixed["rows"]: raise RuntimeError("Synthetic source specifications differ")
    expected_train=[2*j+k for j,r in enumerate(rows) if r["split"]=="train" for k in (0,1)]
    expected_sel=[2*j+k for j,r in enumerate(rows) if r["split"]=="selection" for k in (0,1)]
    if fixed["train"].tolist()!=expected_train or fixed["selection"].tolist()!=expected_sel:
        raise RuntimeError("Source split mismatch")
    banks={key:[] for key in LAYERS}
    paired_records=[]
    for j,r in enumerate(rows):
        for marker,amp in enumerate((0,AMP)):
            rgb,px=episode_pixels(c,r,amp)
            if marker==0:unmarked=rgb
            else:
                delta=(rgb!=unmarked).reshape(2,12,3,16,16,16,16).any((1,2,4,6))
                count=int(delta[0].sum())
                if count!=SQUARE**2 or int(delta[1].sum())!=SQUARE**2:
                    raise RuntimeError("Synthetic support differs from changed-cell set")
                paired_records.append(dict(id=r["id"],changed_cells=count))
            feats,mean=extract(encoder,px,device)
            err=float((mean-fixed["features"][2*j+marker]).abs().max())
            if err>1e-6: raise RuntimeError(f"Known-cause production replay changed {r['id']} {err}")
            for k in LAYERS:banks[k].append(feats[k])
        print(json.dumps(dict(stage="extract",source=r["id"],done=j+1,total=len(rows))),flush=True)
    masks=masks_for(rows)
    content=torch.zeros(16,16,dtype=torch.bool);content[CONTENT]=True
    train=fixed["train"]; sel=fixed["selection"]
    metrics={}; gallery={}
    for key in LAYERS:
        bank=torch.stack(banks.pop(key))
        shaped=bank.reshape(len(rows)*2,2,6,16,16,-1)
        # Norm of paired feature differences; no class target, no attribution.
        delta=(shaped[1::2].float()-shaped[0::2].float()).norm(dim=-1)
        propagation=[]
        for j,r in enumerate(rows):
            mask=masks[2*j+1]
            q=delta[j]*content
            propagation.append(dict(id=r["id"],split=r["split"],
              inside=float(q[mask].mean()),outside=float(q[(~mask)&content].mean()),
              mass_inside=float(q[mask].sum()/q.sum().clamp_min(1e-30))))
        # Prepare all cells; choose positive and negative training patches
        # uniformly from fixed-size balanced episodes (same count per base).
        x=descriptors(shaped.to(device)).half().reshape(-1,2*bank.shape[-1])
        y=masks.flatten().to(device)
        per_episode=masks[0].numel()
        train_model=torch.zeros(len(masks),dtype=torch.bool);train_model[train]=True
        allowed=(train_model[:,None,None,None,None]&content[None,None,None]).expand_as(masks).flatten().to(device)
        pos=(allowed&y).nonzero().flatten();neg=(allowed&~y).nonzero().flatten()
        torch.manual_seed(SEED)
        gen=torch.Generator(device="cuda").manual_seed(SEED)
        head=nn.Sequential(nn.Linear(x.shape[-1],64),nn.GELU(),nn.Linear(64,1)).to(device)
        optimizer=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=0,eps=1e-12)
        history=[]
        for update in range(1,101):
            ix=torch.cat((pos[torch.randint(len(pos),(2048,),device=device,generator=gen)],
                          neg[torch.randint(len(neg),(2048,),device=device,generator=gen)]))
            logits=head(x[ix].float()).squeeze(-1)
            loss=F.binary_cross_entropy_with_logits(logits,y[ix].float())
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),5,error_if_nonfinite=True)
            optimizer.step()
            history.append(float(loss.detach()))
        with torch.no_grad():
            logits=torch.cat([head(x[i:i+8192].float()).squeeze(-1).cpu() for i in range(0,len(x),8192)]).reshape(masks.shape)
        selection_logits=logits[sel];selection_mask=masks[sel]
        valid_cells=content.expand_as(selection_mask)
        ap=float(average_precision_score(selection_mask[valid_cells].numpy(),selection_logits[valid_cells].numpy()))
        stats=[]; negatives=[]
        for j,r in enumerate(rows):
            if r["split"]!="selection":continue
            pred=logits[2*j+1,0].sigmoid().mean(0)
            stat=map_stats(pred,masks[2*j+1,0,0])
            delta_score=(logits[2*j+1,0].sigmoid()-logits[2*j,0].sigmoid()).mean(0)
            support=masks[2*j+1,0,0]
            stats.append(dict(id=r["id"],**stat,paired_inside_score_delta=float(delta_score[support].mean()),
                              paired_outside_score_delta=float(delta_score[content&~support].mean())))
            negatives.append(float(logits[2*j,0,:,content].sigmoid().mean()))
            gallery.setdefault(j,{})[key]=pred.masked_fill(~content,0)
        metrics[key]=dict(synthetic_patch_cell_ap=ap,prevalence=16/(2*192),pointing_hits=sum(z["hit"] for z in stats),
            sources=len(stats),known_support_mean_mass=sum(z["concentration"] for z in stats)/len(stats),
            location_null_hits=sum(z["location_null_hit"] for z in stats),
            clean_synthetic_mean_score=sum(negatives)/len(negatives),
            paired_token_propagation=propagation,source_scores=stats,loss_history=history,
            scope="synthetic-region probe only; labels generated solely from known artificial intervention")
        torch.save(dict(model={k:v.cpu() for k,v in head.state_dict().items()},logits=logits,
                        mask=masks,rows=rows),a.output/f"{key}.pt")
        print(json.dumps(dict(stage="probe",layer=key,ap=ap,hits=metrics[key]["pointing_hits"])),flush=True)
        del x,bank,shaped,delta,head,optimizer
        torch.cuda.empty_cache()
    for j,fields in gallery.items():
        r=rows[j]; img,_=episode_pixels(c,r,AMP)
        render_local(a.output/f"{r['id']}.png",img[0,0],fields,masks[2*j+1,0,0],r["id"])
    (a.output/"results.json").write_text(json.dumps(dict(arms=metrics,seed=SEED,
        updates_per_arm=100,synthetic_only=True,encoder_frozen=True,
        changed_cell_checks=paired_records,score_note="Balanced-sampler sigmoid is uncalibrated synthetic patch score, not liquid probability",
        fit_cache_sha256=digest(a.output.parent/"fit/features.pt"),
        code_sha256=digest(Path(__file__)),job=os.environ.get("SLURM_JOB_ID"),
        step=os.environ.get("SLURM_STEP_ID")),indent=2)+"\n")
if __name__=="__main__":main()
