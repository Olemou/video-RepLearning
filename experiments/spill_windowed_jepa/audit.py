#!/usr/bin/env python3
"""Frozen-checkpoint external evaluation and local attention instrument audit."""
from __future__ import annotations
import argparse,json,os,shutil,socket,sys,time
from pathlib import Path
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from PIL import Image,ImageDraw
from train import ROOT,BASE,EXP,GROUP,SEED,write,dense_maps,overlay,local_split,tile_images,tile_masks,SIGNS,digest
from model import WindowModel,normalized_rgb,THIRD
from vision_model.training.online_trajectory import explicit_prefix_forward
from vision_model.interpretability.map_geometry import nonnegative_evidence_colors

CACHE=Path("/scratch/olemou/spill_dense_20261204/additional52.pt")
MODES=("frozen","last4","full","full_deep","dense21","invariant")


def load_case(run,device):
    settings=json.loads((run/"settings.json").read_text());ref=json.loads((run/"checkpoint_reference.json").read_text())
    cp=Path(ref["path"])
    if digest(cp)!=ref["sha256"] or settings["split_sha256"]!=digest(GROUP/"split.json") or settings["global_checkpoint_sha256"]!=digest(GROUP/"relative_prefix/checkpoint.pt"):
        raise RuntimeError("Checkpoint/split/global provenance mismatch")
    if digest(Path(settings["raw_checkpoint_identity"])/"model.safetensors")!=settings["encoder_model_sha256"]:
        raise RuntimeError("Frozen checkpoint drift")
    model=WindowModel(settings["raw_checkpoint_identity"],settings["mode"],seed=settings["seed"])
    ck=torch.load(cp,map_location="cpu",weights_only=False,mmap=True)
    if ck["mode"]!=settings["mode"] or ck["updates"]!=100:raise RuntimeError("Incorrect mode/updates")
    if settings["mode"] in ("frozen","dense21","invariant"):
        missing,unexpected=model.load_state_dict(ck["state"],strict=False)
        if unexpected or set(missing)!={k for k in model.state_dict() if k.startswith("encoder.")}:
            raise RuntimeError("Partial frozen state mismatch")
    else:model.load_state_dict(ck["state"],strict=True)
    return model.eval().requires_grad_(False).to(device),settings,ref


def score_rows(fields,source_labels,groups,thresholds,fitq):
    records={}
    for k,field in fields.items():
        mx=field.flatten(1).max(1).values
        marks=mx>thresholds[k]
        per_sign=field.amax((1,3,4))
        gp={}
        for j,y in enumerate(source_labels.tolist()):
            if y:gp.setdefault(groups[j],[]).append(bool(marks[j]))
        records[k]=dict(threshold=thresholds[k],fit_q95=fitq[k],
              clean_count=int((source_labels==0).sum()),spill_count=int((source_labels==1).sum()),
              clean_alerts=int(marks[source_labels==0].sum()),spill_alerts=int(marks[source_labels==1].sum()),
              fit_threshold_clean_alerts=int((mx[source_labels==0]>fitq[k]).sum()),fit_threshold_spill_alerts=int((mx[source_labels==1]>fitq[k]).sum()),
              auc=float(roc_auc_score(source_labels.numpy(),mx.numpy())),scores=mx.tolist(),sign_maxima=per_sign.tolist(),
              spill_groups=len(gp),groups_any_alert=sum(any(v) for v in gp.values()),groups_all_observed_alert=sum(all(v) for v in gp.values()))
    return records


def persistence_score(z):
    """At least two observations at same native cell and same sign. Eval only."""
    if z.shape[1]!=6:raise ValueError("Six observed tubelets required for fixed rule")
    return z.topk(2,dim=1).values[:,1].flatten(1).max(1).values


def external(model,settings,run,out,device):
    if not CACHE.exists():raise FileNotFoundError(CACHE)
    meta=json.loads(CACHE.with_suffix(".json").read_text())
    # metadata file is source/hash checked by CPU cache prep
    expected=meta.get("cache_sha256") or meta.get("tensor_sha256") or meta.get("cache",{}).get("sha256")
    if expected is None:raise RuntimeError("Missing external cache checksum")
    if digest(CACHE)!=expected:raise RuntimeError("External cache bytes changed")
    c=torch.load(CACHE,map_location="cpu",weights_only=False,mmap=True)
    if c["pixels"].shape!=(52,12,3,192,256) or not c["valid"].all():raise RuntimeError("Unexpected complete source cache")
    # Verify IDs and known cold groups excluded from all original80, no fit.
    if set(c["ids"])&set(settings["source_ids"]):raise RuntimeError("Source ID overlap")
    prepared=torch.load(EXP/"prepared/prepared.pt",map_location="cpu",weights_only=False,mmap=True)
    if set(c["source_sha256"])&set(prepared["source_sha256"]):raise RuntimeError("Hash overlap")
    saved_native=torch.load(run/"real_native_scores.pt",map_location="cpu",weights_only=True)
    ref_pixels=torch.stack([prepared["pixels"][i,0,:,:,32:224,:].float().mean(1)/255 for i in range(4)]).reshape(24,2,192,256).to(device)
    replay=dense_maps(model,ref_pixels)
    replay_error={k:float((v.reshape(4,6,2,12,16)-saved_native[k][:4]).abs().max()) for k,v in replay.items()}
    if max(replay_error.values())>1e-6:raise RuntimeError(f"Checkpoint replay changed {replay_error}")
    write(out/"checkpoint_replay.json",replay_error)
    data=torch.stack([x.float().mean(1)/255 for x in c["pixels"]]).reshape(52,6,2,192,256).to(device)
    fields={}
    for i in range(0,52,4):
        maps=dense_maps(model,data[i:i+4].flatten(0,1))
        for k,z in maps.items():fields.setdefault(k,[]).append(z.reshape(-1,6,2,12,16))
    fields={k:torch.cat(v) for k,v in fields.items()}
    cal=json.loads((run/"calibration.json").read_text())
    report=score_rows(fields,c["labels"],c["group_ids"],{k:v["calibration_max"] for k,v in cal.items()},{k:v["fit_q95"] for k,v in cal.items()})
    native=torch.load(run/"real_native_scores.pt",map_location="cpu",weights_only=True)
    calidx=[settings["source_ids"].index(v) for v in settings["calibration_ids"]]
    selidx=[settings["source_ids"].index(v) for v in settings["selection_ids"]]
    slabel=prepared["labels"][selidx]
    persist={}
    for k,z in fields.items():
        s0=persistence_score(native[k]);s=persistence_score(z)
        threshold=float(s0[calidx].max());a=s>threshold;at=s0[selidx]>threshold
        persist[k]=dict(threshold=threshold,calibration_scores=s0[calidx].tolist(),
             selection_clean_alerts=int(at[slabel==0].sum()),selection_spill_alerts=int(at[slabel==1].sum()),
             additional_clean_alerts=int(a[c["labels"]==0].sum()),additional_spill_alerts=int(a[c["labels"]==1].sum()),
             additional_auc=float(roc_auc_score(c["labels"].numpy(),s.numpy())),scores=s.tolist())
    torch.save(fields,out/"additional_native_scores.pt")
    write(out/"additional_results.json",dict(cache_sha256=expected,ids=c["ids"],source_sha256=c["source_sha256"],labels=c["labels"],
        joint_max=report,persistent_eval_only=persist,thresholds_source="12 original training clean held out from local fit",real_liquid_localization_validated=False))
    # Primary final readout, fixed 6 frames all52, no selected favorable example.
    key="dense21_final" if settings["mode"]=="dense21" else "final"
    gallery=out/"additional_gallery";gallery.mkdir()
    html=["<!doctype html><meta charset='utf-8'><h1>Dual local scores, additional52 files</h1><p>Known original80 cold events excluded. Historically exposed; clean scenes unknown. No real polarity labels.</p>"]
    for i,name in enumerate(c["ids"]):
        folder=gallery/name;folder.mkdir()
        for t in range(6):
            im=c["pixels"][i,2*t+1].permute(1,2,0);z=fields[key][i,t]
            canvas=Image.new("RGB",(5*256,260),"white");d=ImageDraw.Draw(canvas)
            d.text((4,3),f"{name} | frame {int(c['frame_indices'][i,2*t+1])} | {settings['mode']} | binary data label {int(c['labels'][i])}",fill="black")
            d.text((4,23),"Dark/bright appearance proxy, not verified physical polarity or material. Shared fixed score/threshold scales.",fill="black")
            examples=[(z[0].sigmoid(),1.,"Dark"),(z[1].sigmoid(),1.,"Bright"),(z.max(0).values.sigmoid(),1.,"Joint"),
                      ((z.max(0).values-cal[key]["calibration_max"]).clamp_min(0),4.,"Heldout cal excess")]
            canvas.paste(Image.fromarray(im.numpy()),(0,68));d.text((4,48),"Original",fill="black")
            for j,(value,scale,caption) in enumerate(examples,1):
                canvas.paste(overlay(im,value,scale),(j*256,68));d.text((j*256+4,48),caption,fill="black")
            canvas.save(folder/f"tubelet_{t+1}.png")
        html.append(f'<h2>{name}</h2><p>'+ " ".join(f'<a href="{name}/tubelet_{t}.png">{t}</a>' for t in range(1,7))+f'</p><img loading="lazy" style="max-width:100%" src="{name}/tubelet_4.png">')
    (gallery/"index.html").write_text("\n".join(html))


def production(model,x):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        t=model.encoder(normalized_rgb(x))
    return model.heads["final"](t),t


def explicit(model,x):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        _,a,t=explicit_prefix_forward(model.encoder,normalized_rgb(x))
    return model.heads["final"](t),a,t


def grad_maps(model,x,sign,query_weights):
    # Same actual local scalar, one native window. Query weight fixed/detached.
    x=x.detach().clone().requires_grad_()
    z,prod=production(model,x)
    target=(z[0,sign]*query_weights).sum()
    gi,=torch.autograd.grad(target,x)
    # independent explicit attention forward and derivative.
    xx=x.detach().requires_grad_();y,attn,ex=explicit(model,xx)
    target2=(y[0,sign]*query_weights).sum()
    gradients=torch.autograd.grad(target2,attn)
    raw=[];weighted=[];logit=[];positive=[];signed=[]
    for a,g in zip(attn,gradients):
        raw.append((a.detach()[0].mean(0)*query_weights.flatten()[:,None]).sum(0).cpu())
        weighted.append((a*g).clamp_min(0).mean((0,1,2)).cpu())
        positive.append(g.clamp_min(0).mean((0,1,2)).cpu())
        signed.append((a*g).mean((0,1,2)).cpu())
        logit.append((a*(g-(a*g).sum(-1,keepdim=True))).clamp_min(0).mean((0,1,2)).cpu())
    q=query_weights.flatten()
    for a in reversed(attn):
        q=.5*(q@a[0].detach().float().mean(0)+q)
    fields={"input_VJP":F.avg_pool2d(gi.detach().abs().mean(1,keepdim=True),16,16)[0,0].cpu(),
            "final_Agrad":weighted[-1].reshape(4,4),"all_Agrad":torch.stack(weighted).mean(0).reshape(4,4),
            "logit_VJP":torch.stack(logit).mean(0).reshape(4,4),"raw_rollout":q.reshape(4,4).cpu()}
    # Repeat production gradient, signed reversal (actual path). No relaxed
    # criterion silently substitutes exact numerical determinism.
    xx=x.detach().requires_grad_();v,_=production(model,xx);gr,=torch.autograd.grad((v[0,sign]*query_weights).sum(),xx)
    xx=x.detach().requires_grad_();v,_=production(model,xx);gn,=torch.autograd.grad(-(v[0,sign]*query_weights).sum(),xx)
    norm=gi.double().norm().clamp_min(1e-30)
    with torch.no_grad():
        y2,_,ex2=explicit(model,x.detach())
        # central finite-difference along fixed normalized signed input
        # derivative direction, not a damaging arbitrary fill.
        direction=gi.sign();eps=.5/255
        p1,_=production(model,(x.detach()+eps*direction).clamp(0,1));p0,_=production(model,(x.detach()-eps*direction).clamp(0,1))
        actual=float(((p1[0,sign]-p0[0,sign])*query_weights).sum())
        linear=float((gi*((x.detach()+eps*direction).clamp(0,1)-(x.detach()-eps*direction).clamp(0,1))).sum())
    info=dict(production_score=float(target.detach()),explicit_score=float(target2.detach()),explicit_feature_error=float((prod-ex).abs().max()),
      explicit_self_replay_error=float((ex-ex2).abs().max()),explicit_score_replay_error=float((y-y2).abs().max()),
      gradient_repeat_relative=float((gi-gr).double().norm()/norm),gradient_reversal_relative=float((gi+gn).double().norm()/norm),
      finite_difference_eps=eps,directional_actual_change=actual,directional_linear_estimate=linear)
    layers=dict(raw=torch.stack(raw).reshape(-1,4,4),positive_probability_grad=torch.stack(positive).reshape(-1,4,4),
        positive_Agrad=torch.stack(weighted).reshape(-1,4,4),signed_Agrad=torch.stack(signed).reshape(-1,4,4),positive_logit_vjp=torch.stack(logit).reshape(-1,4,4))
    return fields,info,layers


@torch.no_grad()
def block_deltas(model,base,changed,inner):
    clip=torch.cat((base,changed),0)
    fields=[]
    with torch.autocast("cuda",dtype=torch.bfloat16):
        z=model.encoder.patch_embed(normalized_rgb(clip))
        fields.append((z[1].float()-z[0].float()).norm(dim=-1).reshape(4,4).cpu())
        for b in model.encoder.blocks:
            z=b(z,frames=1,height=4,width=4)
            fields.append((z[1].float()-z[0].float()).norm(dim=-1).reshape(4,4).cpu())
        z=model.encoder.norm(z)
        fields.append((z[1].float()-z[0].float()).norm(dim=-1).reshape(4,4).cpu())
    all=torch.stack(fields)
    mass=all[:,inner.cpu()].sum(1)/all.flatten(1).sum(1).clamp_min(1e-30)
    return all,mass

def attention_audit(model,settings,run,out,device):
    if settings["mode"]=="dense21":
        write(out/"attention_scope.json",dict(status="not_run",reason="Official 2.1 differs in RoPE/modality; no unverified explicit 2.0 adaptation"))
        return
    # All 16 fixed selection bases, both generated signs, variant0 fixed before fit.
    data=torch.load(run/"synthetic_variant0.pt",map_location="cpu",weights_only=False)
    variants=data["variants"].to(device);masks=data["masks"].to(device)
    n=len(variants);ids=data["ids"].tolist()
    tiles=tile_images(variants.flatten(0,1)).reshape(n,5,12,2,64,64)
    m=tile_masks(masks).permute(0,2,1,3,4)
    records=[];payload=[]
    for j in range(n):
        for sign in range(2):
            # Known experimental support defines scalar query; no real ROI.
            mask=m[j,sign];chosen=int(mask.sum((-2,-1)).argmax());inner=mask[chosen]>=.5
            if not inner.any():records.append(dict(id=settings["source_ids"][ids[j]],sign=SIGNS[sign],status="abstain_no_native_inner"));continue
            w=inner.float()/inner.sum()
            x=tiles[j:j+1,1+sign,chosen];base=tiles[j:j+1,0,chosen]
            scores,info,layers=grad_maps(model,x,sign,w)
            with torch.no_grad():
                bz,_=production(model,base);restore=torch.where(x!=base,base,x);rz,_=production(model,restore)
                base_score=float((bz[0,sign]*w).sum());rest=float((rz[0,sign]*w).sum())
            stats={}
            for k,a in scores.items():
                mass=float(a.abs()[inner.cpu()].sum()/a.abs().sum().clamp_min(1e-30))
                hit=bool(a.max()>0 and (a==a.max()).sum()==1 and inner.cpu().flatten()[a.argmax()])
                stats[k]=dict(mass=mass,peak_hit=hit)
            prop,mass=block_deltas(model,base,x,inner)
            record=dict(id=settings["source_ids"][ids[j]],sign=SIGNS[sign],tile=chosen,
                        all_block_feature_change_mass=mass.tolist(),
                        inner_count=int(inner.sum()),base_score=base_score,restoration_error=abs(rest-base_score),
                        paired_effect=info["production_score"]-base_score,**info,statistics=stats,status="measured")
            records.append(record);payload.append(dict(record=record,fields=scores,layers=layers,block_feature_deltas=prop,inner=inner.cpu(),image=x[0,-1].cpu()))
    torch.save(payload,out/"native_attention_fields.pt")
    write(out/"attention_results.json",dict(scope="synthetic local score within 64px window, query selected from known generated support (not real material or global attention)",
        sources=records,all_heads=True,all_layers=True,official_legrad=False,rollout_class_specific=False,
        localization_validated=False))


@torch.no_grad()
def resolution_audit(model,settings,run,out,device):
    """Same sampled frames at twice content resolution, no new training.
    Thresholds from only the same 12 local-heldout clean sources.
    """
    c=torch.load(EXP/"prepared/prepared.pt",map_location="cpu",weights_only=False,mmap=True)
    names=list(dict.fromkeys(settings["calibration_ids"]+settings["selection_ids"]+
                        [x for x in ("cold_folderImage56","cold_folderImage62","cold_folderImage10") if x in c["ids"]]))
    idx=[c["ids"].index(n) for n in names]
    high=torch.stack([F.interpolate(c["rgb"][i].float(),size=(384,512),mode="bilinear",align_corners=False,antialias=True).round().clamp(0,255).mean(1)/255 for i in idx]).reshape(-1,6,2,384,512).to(device)
    fields={}
    for i in range(0,len(high),2):
        for k,v in dense_maps(model,high[i:i+2].flatten(0,1)).items():
            fields.setdefault(k,[]).append(v.reshape(-1,6,2,24,32))
    fields={k:torch.cat(v) for k,v in fields.items()}
    low=torch.load(run/"real_native_scores.pt",map_location="cpu",weights_only=True)
    cal=torch.tensor([names.index(n) for n in settings["calibration_ids"]])
    sel=torch.tensor([names.index(n) for n in settings["selection_ids"]])
    ls=c["labels"][torch.tensor(idx)[sel]]
    old_cal=json.loads((run/"calibration.json").read_text())
    results={}
    # Fixed half-window shift at the original resolution. Only compare aligned
    # native cells after reflection padding; this changes the window context.
    original=torch.stack([c["pixels"][i,0,:,:,32:224,:].float().mean(1)/255 for i in idx]).reshape(-1,6,2,192,256).to(device)
    shifted=dense_maps(model,F.pad(original[:,3],(32,32,32,32),mode="reflect"))
    for k,z in fields.items():
        threshold=float(z[cal].flatten(1).max(1).values.max());mx=z[sel].flatten(1).max(1).values
        a=mx>threshold;old=low[k][idx,3];delta=(shifted[k][...,2:-2,2:-2]-old).abs().flatten(1)
        results[k]=dict(high_calibration_max=threshold,low_calibration_max=old_cal[k]["calibration_max"],
                        selection_clean_alerts=int(a[ls==0].sum()),selection_spill_alerts=int(a[ls==1].sum()),
                        selection_auc=float(roc_auc_score(ls.numpy(),mx.numpy())),score_maxima=mx.tolist(),
                        fixed_shift_mean_abs_delta=delta.mean(1).tolist(),fixed_shift_max_abs_delta=delta.max(1).values.tolist())
    torch.save(dict(ids=names,fields=fields,shifted_tubelet4=shifted),out/"highres_fields.pt")
    write(out/"resolution_results.json",dict(ids=names,settings=results,high_shape=[384,512],native_cell=16,shift_pixels=32,no_real_masks=True))
    key="dense21_final" if settings["mode"]=="dense21" else "final"
    gallery=out/"resolution_gallery";gallery.mkdir()
    for j,n in enumerate(names):
        if n in settings["calibration_ids"]:continue
        i=idx[j];im=(high[j,3,-1].cpu()*255).round().byte()[...,None].expand(-1,-1,3).contiguous()
        small=c["pixels"][i,0,7,:,32:224,:].permute(1,2,0)
        old=low[key][i,3];new=fields[key][j,3]
        canvas=Image.new("RGB",(5*512,440),"white");d=ImageDraw.Draw(canvas)
        d.text((6,5),f"{n} | {settings['mode']} | same source frame {int(c['frame_indices'][i,7])} | fixed sigmoid (not probability / masks)",fill="black")
        for t,(img,vals,title) in enumerate(((im,None,"Original higher-res"),(small,old[0],"Dark 256 content"),(im,new[0],"Dark 512 content"),(small,old[1],"Bright 256 content"),(im,new[1],"Bright 512 content"))):
            view=Image.fromarray(img.numpy()) if vals is None else overlay(img,vals.sigmoid(),1.)
            canvas.paste(view.resize((512,384),resample=Image.Resampling.NEAREST),(t*512,56));d.text((t*512+6,30),title,fill="black")
        canvas.save(gallery/(n+".png"))
    return results

def real_attention(model,settings,run,out,device):
    if settings["mode"]=="dense21":return
    c=torch.load(EXP/"prepared/prepared.pt",map_location="cpu",weights_only=False,mmap=True)
    key="final";native=torch.load(run/"real_native_scores.pt",map_location="cpu",weights_only=True)[key]
    fit=[x for x in settings["fit_ids"] if x.startswith("clean")][:2]+[x for x in settings["fit_ids"] if x.startswith("cold")][:2]
    names=list(dict.fromkeys(fit+settings["selection_ids"]+[x for x in ("cold_folderImage56","cold_folderImage62","cold_folderImage10") if x in c["ids"]]))
    records=[];samples=[]
    for n in names:
        i=c["ids"].index(n);raw=c["pixels"][i,0,6:8,:,32:224,:]
        x=raw.float().mean(1).div(255).unsqueeze(0).to(device)
        for sign in (0,1):
            row,col=divmod(int(native[i,3,sign].argmax()),16);tile=tile_images(x)[:,row//4*4+col//4]
            w=torch.zeros((4,4),device=device);w[row%4,col%4]=1
            maps,info,layers=grad_maps(model,tile,sign,w)
            record=dict(id=n,sign=SIGNS[sign],native_query=[row,col],cached_target=float(native[i,3,sign,row,col]),**info)
            records.append(record);samples.append(dict(record=record,maps=maps,layers=layers))
    metrics=list(samples[0]["maps"])
    scales={k:max(float(torch.cat([s["maps"][k].flatten() for s in samples if s["record"]["id"] in fit]).quantile(.995)),1e-12) for k in metrics}
    gallery=out/"real_attention_gallery";gallery.mkdir()
    for sample in samples:
        r=sample["record"];n=r["id"];i=c["ids"].index(n);row,col=r["native_query"];y=row//4*64;x=col//4*64
        im=c["pixels"][i,0,7,:,32:224,:].permute(1,2,0);sidx=SIGNS.index(r["sign"])
        canvas=Image.new("RGB",(7*256,248),"white");d=ImageDraw.Draw(canvas)
        d.text((5,4),f"{n} | {r['sign']} | query = predicted peak; only its independent window has a gradient path. No spill ROI.",fill="black")
        canvas.paste(Image.fromarray(im.numpy()),(0,56));d.text((4,36),"Original",fill="black")
        canvas.paste(overlay(im,native[i,3,sidx].sigmoid(),1.),(256,56));d.text((260,36),"Direct local score",fill="black")
        for j,k in enumerate(metrics,2):
            img=Image.fromarray(im.numpy());tile=overlay(im[y:y+64,x:x+64],sample["maps"][k],scales[k]);img.paste(tile,(x,y))
            canvas.paste(img,(256*j,56));d.text((256*j+4,36),k,fill="black")
        canvas.save(gallery/(n+"_"+r["sign"]+".png"))
    torch.save(samples,out/"real_attention_fields.pt")
    write(out/"real_attention_results.json",dict(records=records,fixed_scales=scales,scale_fit_sources=fit,query="native predicted peak, tubelet4",not_liquid_mask=True))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--external-only",action="store_true")
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or not os.environ.get("SLURM_JOB_ID"):raise RuntimeError("Actual allocation")
    torch.set_num_threads(4);device=torch.device("cuda:0")
    m,s,r=load_case(a.run,device);a.output.mkdir(parents=True,exist_ok=False)
    write(a.output/"metadata.json",dict(mode=s["mode"],checkpoint_sha256=r["sha256"],job=os.environ["SLURM_JOB_ID"],step=os.environ.get("SLURM_STEP_ID"),host=socket.gethostname(),gpu=torch.cuda.get_device_name(0),
       code_sha256=digest(Path(__file__)),no_training=True))
    shutil.copyfile(__file__,a.output/"audit_source.py")
    # New rule is diagnostic; predeclared before results and no threshold tuning.
    external(m,s,a.run,a.output,device)
    if not a.external_only:
        attention_audit(m,s,a.run,a.output,device)
        resolution_audit(m,s,a.run,a.output,device)
        real_attention(m,s,a.run,a.output,device)
if __name__=="__main__":main()
