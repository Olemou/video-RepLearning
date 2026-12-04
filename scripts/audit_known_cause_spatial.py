#!/usr/bin/env python3
"""Known-location instrument control on real-source pairs; never spill training.

Both synthetic classes occur on each base source. The only changed input is a
seeded, integer zero-sum intensity transfer inside one patch-aligned square.
This is a measurement calibration, not a synthetic liquid reference.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from prepare_experiment81 import digest, normalize_bank
from vision_model.models.encoder import load_pretrained_encoder
from vision_model.training.trajectory import TrajectoryModel, trajectory_loss
from vision_model.training.online_trajectory import OnlinePrefixEncoder, collect_prefix_features
from vision_model.interpretability.online_trajectory import explain_prefix_group
from vision_model.interpretability.attention_competition import explain_attention_competition
from vision_model.interpretability.prefix_input_gradients import prefix_input_gradient
from vision_model.interpretability.map_geometry import nonnegative_evidence_colors

BASE = ROOT / "reports/experiments/experiment_81_execution_20261106"
SEED = 239
PATCH = 16
SIDE = 16
CONTENT = (slice(2, 14), slice(0, 16))
SQUARE = 4
AMP = 48


def support_for(seed: int, side: int = SQUARE):
    """Random location within 4:3 content, independent of image/real label."""
    g = torch.Generator().manual_seed(seed)
    row = int(torch.randint(2, 15-side, (), generator=g))
    col = int(torch.randint(0, 17-side, (), generator=g))
    mask = torch.zeros(SIDE, SIDE, dtype=torch.bool)
    mask[row:row+side, col:col+side] = True
    return row, col, mask


def plant_marker(pixels: torch.Tensor, row: int, col: int, amplitude: int,
                 orientation: int, side: int = SQUARE):
    """Input [frame,channel,256,256] uint8. Transfer equal intensity between
    paired pixels, exactly preserving every frame/channel pixel sum. No
    clipping, no changed pixel outside the known synthetic support.
    """
    if pixels.ndim != 4 or pixels.shape[-2:] != (256, 256) or pixels.dtype != torch.uint8:
        raise ValueError("Expected native letterboxed uint8 clip")
    if not 2 <= row <= 14-side or not 0 <= col <= 16-side or amplitude <= 0:
        raise ValueError("Marker must be content-contained with positive amplitude")
    if side % 2 or orientation not in (0, 1):
        raise ValueError("Require even marker side and horizontal/vertical orientation")
    output = pixels.clone()
    block = output[..., row*PATCH:(row+side)*PATCH, col*PATCH:(col+side)*PATCH]
    native = block.to(torch.int16)
    if orientation:
        native = native.transpose(-1,-2).contiguous()
    dark, bright = native.chunk(2,-1)
    delta = torch.minimum(torch.full_like(dark, amplitude), torch.minimum(dark, 255-bright))
    transferred = torch.cat((dark-delta, bright+delta), -1)
    if orientation:
        transferred = transferred.transpose(-1,-2)
    block.copy_(transferred.to(torch.uint8))
    if torch.equal(output,pixels):
        raise RuntimeError("Synthetic cue has no changed pixels")
    if not torch.equal(output.to(torch.int64).sum((-1,-2)), pixels.to(torch.int64).sum((-1,-2))):
        raise RuntimeError("Marker changed the global pixel sum")
    return output


def group_specs(prepared):
    rows = []
    for role, indices in (("train", prepared["train_indices"]), ("selection", prepared["selection_indices"])):
        for i in indices.tolist():
            if int(prepared["labels"][i]) != 0:
                continue
            r,c,_ = support_for(SEED + 104729 + i*1009)
            rows.append(dict(index=i, id=prepared["ids"][i], split=role,
                sha256=prepared["source_sha256"][i], row=r, col=c, orientation=i%2))
    if len({r["sha256"] for r in rows}) != len(rows):
        raise RuntimeError("Duplicate base source")
    return rows


def episode_pixels(prepared, row, amplitude):
    original = prepared["pixels"][row["index"],0].clone()
    pixels = original if amplitude == 0 else plant_marker(original, row["row"], row["col"],
                                                           amplitude, row["orientation"])
    # Both views receive the exact same intervention under reflection.
    bank = torch.stack((pixels, pixels.flip(-1)))
    return bank, normalize_bank(bank, prepared["normalization"]).float()[None]


def embeddings(model, feature, valid, times, *, grad=False):
    n,v,t,d = feature.shape
    return model(feature.reshape(n*v,t,d),
                 valid[:,None].expand(-1,v,-1).reshape(n*v,t),
                 times[:,None].expand(-1,v,-1).reshape(n*v,t),
                 detach_teacher=not grad)["embedding"].reshape(n,v,-1)


def metrics(z, labels, train, query):
    p = F.normalize(torch.stack([z[train][labels[train]==k,0].mean(0) for k in (0,1)]),dim=-1)
    margin = z[query,0] @ (p[1]-p[0])
    y = labels[query]
    pair = margin.reshape(-1,2)
    return p, dict(accuracy=float(((margin>0)==y.bool()).float().mean()),
        paired_order=float((pair[:,1]>pair[:,0]).float().mean()),
        both_correct=float(((pair[:,0]<0)&(pair[:,1]>0)).float().mean()),
        mean_paired_difference=float((pair[:,1]-pair[:,0]).mean()),
        margins=margin.tolist())


def encode_one(wrapper, px, valid, device):
    return collect_prefix_features(wrapper, px, valid, device, chunk_sources=1)


def load_inputs():
    c = torch.load(BASE/"prepared/prepared.pt", map_location="cpu", weights_only=False, mmap=True)
    if not c["valid"].all() or c["pixels"].shape[-2:] != (256,256):
        raise RuntimeError("This control is defined on complete 12-frame 256-grid study clips")
    if digest(Path(c["metadata"]["encoder_dir"])/"model.safetensors")!=c["metadata"]["encoder_sha256"]:
        raise RuntimeError("Frozen encoder checkpoint changed")
    enc = load_pretrained_encoder(c["metadata"]["encoder_dir"],local_files_only=True).encoder
    enc = enc.eval().requires_grad_(False).to("cuda")
    return c, enc, OnlinePrefixEncoder(enc)


def fit(args):
    target = args.output/"fit"
    target.mkdir(parents=True,exist_ok=False)
    c, enc, wrapper = load_inputs()
    device = torch.device("cuda")
    rows = group_specs(c)
    if len(rows)!=40 or sum(r["split"]=="train" for r in rows)!=32:
        raise RuntimeError("Expected fixed 32/8 study clean source groups")
    features, valid, times, labels = [],[],[],[]
    for j,r in enumerate(rows):
        v = c["valid"][r["index"]:r["index"]+1]
        for amp in (0,AMP):
            _,px=episode_pixels(c,r,amp)
            feature=encode_one(wrapper,px,v,device).cpu()[0]
            features.append(feature)
            valid.append(v[0]); times.append(c["timestamps"][r["index"]])
            labels.append(int(amp>0))
        print(json.dumps(dict(stage="fit_extract",source=r["id"],done=j+1,total=len(rows))),flush=True)
    x=torch.stack(features).to(device)
    v=torch.stack(valid).to(device)
    t=torch.stack(times).to(device)
    y=torch.tensor(labels,device=device)
    train=torch.tensor([2*j+b for j,r in enumerate(rows) if r["split"]=="train" for b in (0,1)],device=device)
    sel=torch.tensor([2*j+b for j,r in enumerate(rows) if r["split"]=="selection" for b in (0,1)],device=device)
    with torch.no_grad():
        raw=F.normalize(x.mean(2),dim=-1)
        _,raw_metric=metrics(raw,y,train,sel)
    records=[]
    # Two fixed independent adapter seeds, no best-seed selection.
    for seed in (SEED, SEED+10000):
        torch.manual_seed(seed)
        model=TrajectoryModel(1024).to(device)
        def make_optimizer():
            return torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=0,eps=1e-12)
        opt=make_optimizer()
        history=[]
        for update in range(args.updates+1):
            if update:
                model.train()
                if update==21:opt=make_optimizer()
                opt.zero_grad(set_to_none=True)
                loss,_,_=trajectory_loss(model,x[train],v[train],t[train],y[train],epoch=update)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
                opt.step()
            model.eval()
            with torch.no_grad():
                z=embeddings(model,x,v,t)
                p, ev=metrics(z,y,train,sel)
                _,tr=metrics(z,y,train,train)
                _,a,_=trajectory_loss(model,x[train],v[train],t[train],y[train],epoch=20)
                _,b,_=trajectory_loss(model,x[sel],v[sel],t[sel],y[sel],epoch=20)
            line=dict(update=update,train_accuracy=tr["accuracy"],selection_accuracy=ev["accuracy"],
                      paired_order=ev["paired_order"],both_correct=ev["both_correct"])
            for split,details in (("train",a),("selection",b)):
                for name in ("total_loss","semantic_loss","alignment_loss","prediction_loss","retention_loss","persistence_loss"):
                    line[f"{split}_{name}"]=float(details[name])
            history.append(line)
            if update%10==0:print(json.dumps(dict(stage="fit",seed=seed,**line)),flush=True)
        fn=target/f"seed_{seed}.pt"
        torch.save(dict(model={k:q.cpu() for k,q in model.state_dict().items()},
                        prototypes=p.cpu(),z=z.cpu(),history=history,seed=seed),fn)
        with (target/f"history_{seed}.csv").open("w") as handle:
            w=csv.DictWriter(handle,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
        records.append(dict(seed=seed,train=tr,selection=ev,checkpoint_sha256=digest(fn)))
    torch.save(dict(features=x.cpu(),valid=v.cpu(),timestamps=t.cpu(),labels=y.cpu(),
                     rows=rows,train=train.cpu(),selection=sel.cpu()),target/"features.pt")
    result=dict(protocol="paired known-cause control only; NOT spill classification/localization",
        marker="4x4 content patch square; integer sum-preserving dark/bright transfer; non-liquid synthetic",
        amp=AMP,base_source_count=len(rows),train_bases=len(train)//2,selection_bases=len(sel)//2,
        seeds=[SEED,SEED+10000],updates_per_seed=args.updates,raw_baseline=raw_metric,arms=records,
        encoder_sha256=c["metadata"]["encoder_sha256"],prepared_sha256=digest(BASE/"prepared/prepared.pt"),
        code_sha256=digest(Path(__file__)),job=os.environ.get("SLURM_JOB_ID"),
        step=os.environ.get("SLURM_STEP_ID"),host=socket.gethostname(),gpu=torch.cuda.get_device_name())
    (target/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(dict(stage="fit_complete",raw=raw_metric["accuracy"],
                          arms=[r["selection"] for r in records])),flush=True)


def spatial_map(gradient):
    """Aggregate real input VJP magnitude over 12 frames and 3 channels."""
    return F.avg_pool2d(gradient[0,0].abs().mean((0,1))[None,None],PATCH)[0,0]


def map_stats(field, mask):
    support=torch.zeros(16,16,dtype=torch.bool);support[CONTENT]=True
    field=field.float().masked_fill(~support,0)
    if not torch.isfinite(field).all() or (field<0).any():raise RuntimeError("Expected nonnegative map")
    total=float(field.sum())
    peak=int(field.masked_fill(~support,-torch.inf).flatten().argmax())
    tied=int(((field==field.flatten()[peak])&support).sum())
    unique_peak=total>0 and tied==1
    # The random-location generator constrains squares to content, so a
    # central peak is more likely to be covered than a boundary peak.
    chance=torch.zeros_like(field)
    choices=0
    for row in range(2,15-SQUARE):
        for col in range(17-SQUARE):
            chance[row:row+SQUARE,col:col+SQUARE]+=1
            choices+=1
    chance/=choices
    return dict(hit=bool(mask.flatten()[peak]) if unique_peak else False,
                concentration=float(field[mask].sum()/total) if total>0 else 0.,
                location_null_hit=float(chance.flatten()[peak]) if unique_peak else 0.,
                peak_ties=tied,
                location_null_concentration=float((field*chance).sum()/total) if total>0 else 0.,
                peak=[peak//16,peak%16],nonzero=total>0,area_chance=float(mask.sum()/support.sum()))


def render(path, source, image, fields, scales, mask):
    n=len(fields)+1; width=256
    panel=Image.new("RGB",(n*width,300),"white")
    d=ImageDraw.Draw(panel)
    d.text((4,3),source+" | synthetic known cause, NOT liquid",fill="black")
    raw=image.permute(1,2,0).numpy()
    panel.paste(Image.fromarray(raw),(0,40))
    cells=mask.nonzero()
    mi=cells.min(0).values; mx=cells.max(0).values+1
    d.rectangle((int(mi[1])*PATCH,40+int(mi[0])*PATCH,int(mx[1])*PATCH-1,
                 40+int(mx[0])*PATCH-1),outline="yellow",width=2)
    d.text((4,22),"Input / synthetic support",fill="black")
    for j,(name,field) in enumerate(fields.items(),1):
        color=nonnegative_evidence_colors(field.clamp_min(0),scale=scales[name])
        colored=F.interpolate(color.permute(2,0,1)[None].float(),size=(256,256),mode="nearest")[0].permute(1,2,0)
        mixed=(.65*colored+.35*image.permute(1,2,0)).clamp(0,255).byte().numpy()
        panel.paste(Image.fromarray(mixed),(j*width,40))
        d.text((j*width+4,22),name,fill="black")
    panel.save(path)


def explain(args):
    out=args.output/"explanations"
    out.mkdir(parents=True,exist_ok=False)
    fit_dir=args.output/"fit"
    c,enc,wrapper=load_inputs()
    fit_meta=json.loads((fit_dir/"results.json").read_text())
    if (fit_meta["prepared_sha256"]!=digest(BASE/"prepared/prepared.pt")
        or fit_meta["code_sha256"]!=digest(Path(__file__))
        or fit_meta["encoder_sha256"]!=c["metadata"]["encoder_sha256"]
        or fit_meta["arms"][0]["checkpoint_sha256"]!=digest(fit_dir/f"seed_{SEED}.pt")):
        raise RuntimeError("Fit/explanation provenance mismatch")
    saved=torch.load(fit_dir/"features.pt",map_location="cpu",weights_only=False)
    if saved["rows"]!=group_specs(c):raise RuntimeError("Saved synthetic source definitions changed")
    # Predeclared seed, not selected according to held-out results.
    model_data=torch.load(fit_dir/f"seed_{SEED}.pt",map_location="cpu",weights_only=False)
    device=torch.device("cuda")
    model=TrajectoryModel(1024).to(device)
    model.load_state_dict(model_data["model"],strict=True)
    model.eval().requires_grad_(False)
    proto=model_data["prototypes"].to(device)
    direction=proto[1]-proto[0]
    rows=saved["rows"]
    calibration=[j for j,r in enumerate(rows) if r["split"]=="train"][:4]
    evaluation=[j for j,r in enumerate(rows) if r["split"]=="selection"]
    payload=[]; scales=None
    for j in calibration+evaluation:
        r=rows[j]
        v=c["valid"][r["index"]:r["index"]+1]
        t=c["timestamps"][r["index"]:r["index"]+1].to(device)
        valid=v.to(device)
        def scores(f, chosen=direction):
            z=embeddings(model,f,valid,t,grad=True)
            return z[:,0] @ chosen
        _,clean=episode_pixels(c,r,0)
        for amplitude in ((AMP,) if j in calibration else (AMP,AMP//2)):
            rgb,px=episode_pixels(c,r,amplitude)
            feature=encode_one(wrapper,px,v,device)
            score=float(scores(feature)[0])
            with torch.no_grad():
                original_feature=encode_one(wrapper,clean,v,device)
                orig=float(scores(original_feature)[0])
            # Exact paired restoration is the negative input, never an erase fill.
            _,_,mask=support_for(SEED+104729+r["index"]*1009)
            pixmask=mask.repeat_interleave(PATCH,0).repeat_interleave(PATCH,1)
            restored=px.clone()
            restored[0,0]=torch.where(pixmask,clean[0,0],px[0,0])
            restored[0,1]=restored[0,0].flip(-1)
            if not torch.equal(restored,clean): raise RuntimeError("Synthetic restoration not exact")
            restoration=float(scores(encode_one(wrapper,restored,v,device))[0])
            # Non-overlapping sham restoration must leave the marked input intact.
            # Same-area disjoint sham restoration, selected from the allowed
            # locations without reference to the model or map.
            candidates=[]
            for rr in range(2,15-SQUARE):
                for cc in range(17-SQUARE):
                    if not mask[rr:rr+SQUARE,cc:cc+SQUARE].any():
                        candidates.append((rr,cc))
            gg=torch.Generator().manual_seed(SEED+17+j)
            rr,cc=candidates[int(torch.randint(len(candidates),(),generator=gg))]
            sham=torch.zeros_like(pixmask)
            sham[rr*PATCH:(rr+SQUARE)*PATCH,cc*PATCH:(cc+SQUARE)*PATCH]=True
            sham_rgb=torch.where(sham,clean[0,0],px[0,0])
            if not torch.equal(sham_rgb,px[0,0]): raise RuntimeError("Sham changes marked pixels")
            if abs(restoration-orig)>1e-5: raise RuntimeError("Restored score differs from unmarked score")
            normalized_mean_difference=float((px.mean((-1,-2))-clean.mean((-1,-2))).abs().max())
            ante=prefix_input_gradient(wrapper,px,v,lambda f:scores(f)[0],device)
            neg=prefix_input_gradient(wrapper,px,v,lambda f:-scores(f)[0],device)
            if amplitude==AMP:
                ref_error=float((feature.cpu()[0]-saved["features"][2*j+1]).abs().max())
            else:ref_error=None
            saved_base=float(model_data["z"][2*j,0].to(device)@direction)
            saved_positive=float(model_data["z"][2*j+1,0].to(device)@direction) if amplitude==AMP else None
            fit_margin_error=max(abs(saved_base-orig),abs(saved_positive-score) if saved_positive is not None else 0.)
            if (ref_error is not None and ref_error>1e-6) or abs(ante["score"]-score)>1e-5 or fit_margin_error>1e-5:
                raise RuntimeError("Saved-fit or production input replay failed")
            reversal_error=float((ante["gradient"]+neg["gradient"]).abs().max())
            if reversal_error>1e-6:raise RuntimeError("Signed gradient reversal failed")
            normalized_difference=(px-clean).abs()
            if not normalized_difference.any():raise RuntimeError("Marker disappeared after normalization")
            if normalized_difference[0,0,...,~pixmask].any():
                raise RuntimeError("Normalization spread cue outside support")
            a=explain_prefix_group(enc,px,scores,device)
            b=explain_attention_competition(enc,px,a["explicit_features"],scores,device)
            fields=dict(input_VJP=spatial_map(ante["gradient"]),
                final_Agrad=a["final_attention_gradient"][0].mean(0),
                all_positive_grad=a["multilayer_positive"][0].mean(0),
                logit_positive=b["logit_positive"][0].mean((0,1)),
                raw_rollout=a["rollout"][0].mean(0))
            # No map-specific selection or per-image re-normalization.
            data=dict(index=j,id=r["id"],split=r["split"],amplitude=amplitude,
                source_score=orig,marked_score=score,restored_score=restoration,
                paired_delta=score-orig,feature_cache_max_error=ref_error,fit_margin_max_error=fit_margin_error,
                sham_score=score,sham_exact_input=True,
                normalized_mean_max_difference=normalized_mean_difference,
                normalized_cue_mean_abs=float(normalized_difference.mean()),
                explicit_margin_difference=abs(float(a["explicit_scores"][0])-score),
                production_vjp_score_error=abs(ante["score"]-score),
                production_vjp_replay_error=ante["replay_max_error"],
                signed_reversal_error=reversal_error,
                explicit_decision_agreement=(float(a["explicit_scores"][0])>0)==(score>0),
                explicit_margin=float(a["explicit_scores"][0]),
                explicit_feature_error=float((a["explicit_features"]-feature.cpu()).abs().max()),
                explicit_self_replay_error=a["replay_max_feature_error"],
                statistics={k:map_stats(f,mask) for k,f in fields.items()})
            payload.append(dict(data=data,fields=fields,mask=mask,image=rgb[0,0]))
            torch.save(payload[-1],out/f'{r["id"]}_{amplitude}.pt')
            print(json.dumps(dict(stage="explain",**data)),flush=True)
        if j==calibration[-1]:
            scales={key:max(float(torch.quantile(torch.cat([p["fields"][key][CONTENT].flatten()
                    for p in payload]),.995)),1e-30) for key in payload[0]["fields"]}
            (out/"scales.json").write_text(json.dumps(scales,indent=2))
        if scales:
            for p in payload:
                if p["data"]["index"]==j or j==calibration[-1]:
                    d=p["data"]
                    render(out/f'{d["id"]}_{d["amplitude"]}.png',f'{d["id"]} {d["split"]} amp={d["amplitude"]}',
                           p["image"],p["fields"],scales,p["mask"])
    checks=[p["data"] for p in payload if p["data"]["split"]=="selection"]
    summary={}
    for amp in (AMP,AMP//2):
        ds=[p for p in checks if p["amplitude"]==amp]
        summary[str(amp)]=dict(pairs=len(ds),paired_correct=sum(p["marked_score"]>0>p["source_score"] for p in ds),
            positive_effect=sum(p["paired_delta"]>0 for p in ds),
            methods={k:dict(hits=sum(p["statistics"][k]["hit"] for p in ds),
                            mean_concentration=sum(p["statistics"][k]["concentration"] for p in ds)/len(ds),
                            expected_null_hits=sum(p["statistics"][k]["location_null_hit"] for p in ds),
                            mean_null_concentration=sum(p["statistics"][k]["location_null_concentration"] for p in ds)/len(ds))
                     for k in payload[0]["fields"]})
    (out/"results.json").write_text(json.dumps(dict(sources=[p["data"] for p in payload],
        summary=summary,scales=scales,chance=SQUARE**2/192,
        checkpoint_sha256=digest(fit_dir/f"seed_{SEED}.pt"),job=os.environ.get("SLURM_JOB_ID"),
        step=os.environ.get("SLURM_STEP_ID"),not_real_liquid=True),indent=2)+"\n")
    print(json.dumps(dict(stage="explain_complete",summary=summary)),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--stage",choices=("fit","explain"),required=True)
    p.add_argument("--updates",type=int,default=100)
    args=p.parse_args()
    if not torch.cuda.is_available() or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run in the real allocated GPU job")
    if torch.cuda.device_count()!=1:raise RuntimeError("This bounded diagnostic is single GPU")
    if args.updates!=100:raise ValueError("Fixed predeclared 100-update budget")
    torch.set_num_threads(4)
    (fit if args.stage=="fit" else explain)(args)


if __name__=="__main__":
    main()
