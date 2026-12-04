#!/usr/bin/env python3
"""Dual-polarity patch feature and local encoder trainability comparison."""
from __future__ import annotations
import argparse,hashlib,json,os,shutil,socket,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).parent
sys.path[:0]=[str(HERE),str(ROOT/"src"),str(ROOT/"scripts")]
import torch
import torch.nn.functional as F
from PIL import Image,ImageDraw
from sklearn.metrics import average_precision_score,roc_auc_score
from dual_renderer import render_dual
from model import WindowModel,tile_images,tile_masks,stitch,THIRD,V21_SHA,V21_COMMIT,_legacy
from loss import counts_for,loss_sums,reduce,SIGNS
from invariance import context_invariance_sum,context_invariance_count
from prepare_experiment81 import digest
from train_grouped_trajectory import prepare_grouped_data
from report_experiment81 import panel,font
from vision_model.interpretability.map_geometry import nonnegative_evidence_colors

BASE=ROOT/"reports/experiments"
EXP=BASE/"experiment_81_execution_20261106"
GROUP=BASE/"spill_event_grouped_80_20261204"
SEED=239
UPDATES=100
MICRO=4
INFER_CHUNK=64
SCRATCH=Path("/scratch/olemou/spill_dense_20261204")

def jsonable(x):
    if torch.is_tensor(x):return x.detach().cpu().tolist()
    if isinstance(x,dict):return {k:jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [jsonable(v) for v in x]
    return x

def write(path,d):
    path.write_text(json.dumps(jsonable(d),indent=2,allow_nan=False)+"\n")

def local_split(c,train,sel):
    clean=[i for i in train.tolist() if int(c["labels"][i])==0]
    cal=sorted(clean,key=lambda i:hashlib.sha256(f"239:clean_calibration:{c['ids'][i]}".encode()).digest())[:12]
    fit=[i for i in train.tolist() if i not in cal]
    assert len(fit)==52 and len(cal)==12 and len(sel)==16 and len(set(fit+cal+sel.tolist()))==80
    return torch.tensor(fit),torch.tensor(cal),sel


def batch_generate(data,ids,labels,seed,family):
    g=torch.Generator(device=data.device).manual_seed(seed)
    t=torch.randint(6,(len(ids),),generator=g,device=data.device)
    base=data[ids,t]
    v,m,metadata=render_dual(base,g,family=family)
    n=len(ids)
    if tuple(v.shape)!=(n,5,2,192,256) or tuple(m.shape)!=(n,4,12,16):
        raise RuntimeError("Dual renderer returned mismatched geometry")
    # Independently verify all actual nonzero changed masks.
    actual=F.avg_pool2d((v[:,1:]!=v[:,:1]).any(2).float(),16,16)
    if not torch.equal(actual,m.float()):raise RuntimeError("Generated support mismatch")
    # Capture the window with the largest common support of both same-sign
    # nuisance and the two signs. No image label/model/real location involved.
    mm=tile_masks(m).permute(0,2,1,3,4) # [B,4,N,4,4]
    common=torch.minimum(mm[:,0],mm[:,2])+torch.minimum(mm[:,1],mm[:,3])+torch.minimum(mm[:,0],mm[:,1])
    quality=(common+.1*(mm[:,0]+mm[:,1])).sum((-2,-1))
    chosen=quality.argmax(1)
    if (quality.max(1).values==0).any():raise RuntimeError("No actual generated support for entire source")
    all_tiles=tile_images(v.flatten(0,1)).reshape(n,5,12,2,64,64)
    ar=torch.arange(n,device=data.device)
    selected=all_tiles[ar,:,chosen] # [B,5,2,64,64] advanced indexed
    selected_masks=mm.permute(0,2,1,3,4)[ar,chosen]
    rt=torch.randint(6,(n,),generator=g,device=data.device)
    rw=torch.randint(12,(n,),generator=g,device=data.device)
    rand=tile_images(data[ids,rt])[ar,rw]
    x=torch.cat((selected,rand[:,None]),1)
    return dict(windows=x,masks=selected_masks,labels=labels[ids],ids=ids,t=t,
                chosen=chosen,rw=rw,rt=rt,full_variants=v,full_masks=m,metadata=metadata,seed=seed,family=family)


@torch.no_grad()
def eval_loss(model,batch,*,invariant=False):
    model.eval();totals={};ctx={};counts=counts_for(batch["masks"],batch["labels"])
    ctxcount=context_invariance_count(batch["masks"]) if invariant else 0
    for i in range(0,len(batch["ids"]),MICRO):
        x=batch["windows"][i:i+MICRO];n=len(x)
        fields=model(x.flatten(0,1))
        for k,y in fields.items():
            s,_=loss_sums(y.reshape(n,6,2,4,4),batch["masks"][i:i+n],batch["labels"][i:i+n])
            if k not in totals:totals[k]={l:0. for l in s}
            for l in s:totals[k][l]+=float(s[l])
            if invariant:
                cs,_=context_invariance_sum(y.reshape(n,6,2,4,4),batch["masks"][i:i+n])
                ctx[k]=ctx.get(k,0.)+float(cs)
    result={k:dict(total=reduce(v,counts)[0],**reduce(v,counts)[1],counts=counts) for k,v in totals.items()}
    if invariant:
        for k,r in result.items():
            r["context_invariance"]=ctx[k]/ctxcount if ctxcount else 0.
            r["context_valid_sources"]=ctxcount
            r["total"]+=r["context_invariance"]
    return result


@torch.no_grad()
def dense_maps(model,data,*,contrast=True):
    """data [B,2,H,W], tile all windows; returns whole native grid."""
    model.eval();tiles=tile_images(data);b,n=tiles.shape[:2]
    flat=tiles.flatten(0,1);result={}
    for i in range(0,len(flat),INFER_CHUNK):
        x=flat[i:i+INFER_CHUNK];r=model(x)
        if contrast:
            raw=_legacy.raw_features(x.float())
            z=F.avg_pool2d(raw[:,[0,4,8]].mean(1,keepdim=True),2,2)
            r["contrast"]=torch.cat((-z,z),1)
        for k,v in r.items():result.setdefault(k,[]).append(v.cpu())
    return {k:stitch(torch.cat(v).reshape(b,n,2,4,4),rows=data.shape[-2]//64,cols=data.shape[-1]//64)
            for k,v in result.items()}


def source_metrics(fields,batch,ids,groups):
    result={}
    pm=batch["full_masks"].cpu()
    for k,z in fields.items():
        rows={}
        for s,name in enumerate(SIGNS):
            records=[]
            for j,i in enumerate(batch["ids"].cpu().tolist()):
                # Fields B,5,2,H16,W16.
                base,pos,other,nu=z[j,0,s],z[j,1+s,s],z[j,2-s,s],z[j,3+s,s]
                mask=pm[j,s];inner=mask>=.5
                ni=pm[j,2+s]>=.5;oi=pm[j,1-s]>=.5
                delta=pos-base
                evalcells=inner|(mask==0)
                ok=bool(inner.any() and (~inner&evalcells).any())
                p=delta.max();unique=bool((delta==p).sum()==1 and p>0)
                has=bool(unique and inner.flatten()[delta.argmax()])
                # Native per-cell AP, no pixels/real-material labels.
                ap=float(average_precision_score(inner[evalcells].numpy(),delta[evalcells].numpy())) if ok else None
                common=inner&ni;opp=inner&oi
                # quantify local propagation outside known changed support within tiles
                mag=delta.abs();frac=float(mag[mask>0].sum()/mag.sum().clamp_min(1e-30))
                records.append(dict(id=ids[i],group=groups[i],peak_hit=has,cell_ap=ap,
                   prevalence=float(inner[evalcells].float().mean()) if ok else None,
                   paired=float(delta[inner].mean()) if inner.any() else None,
                   shape=float((pos-nu)[common].mean()) if common.any() else None,
                   opposite=float((pos-other)[opp].mean()) if opp.any() else None,
                   strict_support=int(inner.sum()),common_support=int(common.sum()),
                   opposite_support=int(opp.sum()),change_mass_in_support=frac))
            rows[name]=records
        result[k]=rows
    return result


def summarize(records):
    groups={}
    for r in records:groups.setdefault(r["group"],[]).append(r)
    def avg(g,k):
        v=[r[k] for r in g]
        return sum(v)/len(v) if all(x is not None for x in v) else None
    grouped=[{k:avg(v,k) for k in ("peak_hit","cell_ap","prevalence","paired","shape","opposite","change_mass_in_support")} for v in groups.values()]
    def mean(k):return sum(r[k] for r in grouped if r[k] is not None)/len(grouped)
    a=dict(groups=len(grouped),sources=len(records),peak=mean("peak_hit"),ap=mean("cell_ap"),prevalence=mean("prevalence"),
           support_mass=mean("change_mass_in_support"))
    for k in ("paired","shape","opposite"):
        a[k+"_positive_units"]=sum(r[k] is not None and r[k]>0 for r in grouped)
        a[k+"_valid_units"]=sum(r[k] is not None for r in grouped)
    a["ap_valid_units"]=sum(r["cell_ap"] is not None for r in grouped)
    return a

def overlay(im,value,scale):
    color=nonnegative_evidence_colors(value.float().clamp_min(0),scale=scale)
    color=F.interpolate(color.permute(2,0,1)[None].float(),size=im.shape[:2],mode="nearest")[0].permute(1,2,0)
    return Image.fromarray((.65*color+.35*im).round().byte().numpy())

def render(out,c,real,cal,primary,idx):
    g=out/"figures";g.mkdir()
    html=["<!doctype html><meta charset='utf-8'><h1>Dual-polarity local score audit — not liquid masks</h1><p>Dark and bright appearance logits, native16px, fixed sigmoid. Excess above joint heldout clean threshold at 4 logit units. Original global classifier unchanged.</p>"]
    for i in idx:
        name=c["ids"][i];folder=g/name;folder.mkdir()
        for t in range(6):
            im=c["pixels"][i,0,2*t+1,:,32:224,:].permute(1,2,0)
            z=real[primary][i,t];threshold=cal[primary]["calibration_max"]
            canvas=Image.new("RGB",(5*256,260),"white");d=ImageDraw.Draw(canvas)
            d.text((4,3),f"{name} | tubelet {t+1} frame {int(c['frame_indices'][i,2*t+1])} | {primary}",fill="black")
            d.text((4,23),"Direct local dual proxy scores: no physical polarity label or actual spill masks",fill="black")
            fields=[(z[0].sigmoid(),1.,"Dark score"),(z[1].sigmoid(),1.,"Bright score"),
                    (z.max(0).values.sigmoid(),1.,"Joint score"),((z.max(0).values-threshold).clamp_min(0),4.,"Heldout-clean threshold excess")]
            canvas.paste(Image.fromarray(im.numpy()),(0,68));d.text((4,48),"Original",fill="black")
            for j,(f,s,title) in enumerate(fields,1):
                canvas.paste(overlay(im,f,s),(j*256,68));d.text((j*256+4,48),title,fill="black")
            canvas.save(folder/f"tubelet_{t+1}.png")
        html.append(f'<h2>{name}</h2><p>'+ " ".join(f'<a href="{name}/tubelet_{t}.png">{t}</a>' for t in range(1,7))+f'</p><img loading="lazy" style="max-width:100%" src="{name}/tubelet_4.png">')
    (g/"index.html").write_text("\n".join(html))

def curves(out,hist):
    p=out/"loss_curves";p.mkdir()
    keys=list(hist[0]["fit"])
    for k in keys:
        canvas=Image.new("RGB",(1050,540),"white");d=ImageDraw.Draw(canvas)
        series=[(sp,[(r["update"],r[sp][k]["total"]) for r in hist]) for sp in ("fit","selection")]
        panel(d,(20,20,1020,520),series,k+" dual local total | fixed generated bank")
        canvas.save(p/f"{k}_total.png")

def save_checkpoint(path,model,opt,mode):
    # Save only heads for frozen modes, exact trained state including all
    # frozen context weights for adapted arms; canonical original unchanged.
    if mode in ("frozen","dense21","invariant"):
        state={k:v.cpu() for k,v in model.state_dict().items() if not k.startswith("encoder.")}
    else:state={k:v.cpu() for k,v in model.state_dict().items()}
    record=dict(mode=mode,state=state,optimizer=opt.state_dict(),updates=UPDATES)
    # Large optimizer tensors are saved to allocated node-local scratch first,
    # then copied as an immutable artifact to shared scratch. No lossy cast.
    tmpdir=os.environ.get("SLURM_TMPDIR")
    if tmpdir:
        local=Path(tmpdir)/(path.parent.name+"-checkpoint.pt")
        if local.exists() or path.exists():raise FileExistsError("Checkpoint path already exists")
        torch.save(record,local)
        partial=path.with_suffix(".pt.partial")
        with local.open("rb") as src,partial.open("xb") as dst:
            shutil.copyfileobj(src,dst,length=16*1024*1024)
        if digest(local)!=digest(partial):raise RuntimeError("Checkpoint transfer mismatch")
        partial.rename(path)
        local.unlink()
    else:torch.save(record,path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("frozen","last4","full","full_deep","dense21","invariant"),required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--wall-limit",type=int,default=1800)
    p.add_argument("--preflight",action="store_true")
    a=p.parse_args();start=time.monotonic()
    if a.output.exists():raise FileExistsError(a.output)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or "H100" not in torch.cuda.get_device_name(0) or not os.environ.get("SLURM_JOB_ID"):raise RuntimeError("Real single H100 allocation required")
    torch.set_num_threads(4);device=torch.device("cuda:0")
    c,split,global_train,sel=prepare_grouped_data(EXP/"prepared/prepared.pt",Path("/home/olemou/videos/manifest.jsonl"))
    if json.loads(json.dumps(split))!=json.loads((GROUP/"split.json").read_text()):raise RuntimeError("Repaired split differs")
    fit,cal,sel=local_split(c,global_train,sel)
    groups=[r["group"] for r in split["sources"]]
    if digest(Path(c["metadata"]["encoder_dir"])/"model.safetensors")!=c["metadata"]["encoder_sha256"]:raise RuntimeError("Teacher changed")
    data=torch.stack([c["pixels"][i,0,:,:,32:224,:].float().mean(1)/255 for i in range(80)]).reshape(80,6,2,192,256).to(device)
    labels=c["labels"].to(device);fit=fit.to(device);cal=cal.to(device);sel=sel.to(device)
    fixed={name:batch_generate(data,ix,labels,SEED+offset,fam) for name,ix,offset,fam in (("fit",fit,60000,"train"),("selection",sel,70000,"heldout"))}
    # Deterministic global source supports over all updates, before model fit.
    if a.preflight:
        mins={}
        for update in range(1,UPDATES+1):
            b=batch_generate(data,fit,labels,SEED+update*104729+40000,"train")
            co=counts_for(b["masks"],b["labels"])
            for k,v in co.items():mins[k]=min(v,mins.get(k,1000))
            if not all(co.values()):raise RuntimeError("Zero valid source for term")
        print("preflight",json.dumps(mins));return
    torch.manual_seed(SEED);model=WindowModel(c["metadata"]["encoder_dir"],a.mode,seed=SEED).to(device)
    heads=model.head_parameters();enc=model.encoder_parameters()
    opt=torch.optim.AdamW([{"params":heads,"lr":1e-3}]+([{"params":enc,"lr":1e-5}] if enc else []),weight_decay=0,eps=1e-12,fused=True)
    a.output.mkdir(parents=True,exist_ok=False)
    storage=SCRATCH/"checkpoints"/a.output.name;storage.mkdir(parents=True,exist_ok=False)
    snapshot=a.output/"source_snapshot";snapshot.mkdir()
    sources=[HERE/f for f in ("train.py","model.py","loss.py","dual_renderer.py","protocol.md","deep_protocol.md","test_window_model.py","test_dual_renderer.py","invariance.py","test_invariance.py","invariance_protocol.md")]+[ROOT/"experiments/spill_local_counterfactual/renderer.py",ROOT/"experiments/spill_local_counterfactual/model.py",ROOT/"src/vision_model/models/encoder.py"]
    code={}
    for f in sources:
        rel=f.relative_to(ROOT);dest=snapshot/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,dest);code[str(rel)]=digest(f)
    reference=GROUP/"relative_prefix/checkpoint.pt"
    settings=dict(mode=a.mode,seed=SEED,updates=UPDATES,window=64,patch=16,source_ids=c["ids"],
        fit_ids=[c["ids"][i] for i in fit.tolist()],calibration_ids=[c["ids"][i] for i in cal.tolist()],
        selection_ids=[c["ids"][i] for i in sel.tolist()],global_source_ids=[c["ids"][i] for i in global_train.tolist()],
        fit_count=len(fit),cal_count=len(cal),split_sha256=digest(GROUP/"split.json"),prepared_sha256=split["prepared_sha256"],
        encoder_model_sha256=c["metadata"]["encoder_sha256"],global_checkpoint_sha256=digest(reference),
        global_checkpoint=str(reference),global_loss_unchanged=True,polarity_truth="rendered synthetic signs; no verified real hot/cold labels",
        official21_sha=V21_SHA if a.mode=="dense21" else None,official21_commit=V21_COMMIT if a.mode=="dense21" else None,
        trainable_encoder_parameters=sum(x.numel() for x in enc),trainable_head_parameters=sum(x.numel() for x in heads),
        trainable_encoder_names=[n for n,v in model.encoder.named_parameters() if v.requires_grad],
        host=socket.gethostname(),job=os.environ["SLURM_JOB_ID"],step=os.environ.get("SLURM_STEP_ID"),gpu=torch.cuda.get_device_name(0),
        code_sha256=code,command=sys.argv,manual_annotations=0,mil=False,decoder=False,
        checkpoint_directory=str(storage),raw_checkpoint_identity=c["metadata"]["encoder_dir"],seed_policy="same every arm",deep_objective="mean of block05,11,17,final dual losses" if a.mode=="full_deep" else None,context_invariance_weight=1. if a.mode=="invariant" else 0.)
    write(a.output/"settings.json",settings)
    # Sample exact first/last element snapshots for each parameter tensor, plus
    # all trainable weight deltas measured against initial immutable checkpoint.
    init={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
    hist=[];expo=torch.zeros(80,dtype=torch.long)
    for u in range(UPDATES+1):
        if time.monotonic()-start>a.wall_limit:raise TimeoutError("Bounded local study wall budget")
        if u:
            model.train()
            b=batch_generate(data,fit,labels,SEED+u*104729+40000,"train")
            counts=counts_for(b["masks"],b["labels"])
            if not all(counts.values()):raise RuntimeError("Invalid global loss counts")
            opt.zero_grad(set_to_none=True);sums_per={};ctx_per={}
            ctxcount=context_invariance_count(b["masks"]) if a.mode=="invariant" else 0
            for i in range(0,len(fit),MICRO):
                x=b["windows"][i:i+MICRO];n=len(x)
                r=model(x.flatten(0,1));chunk_loss=0.
                for name,z in r.items():
                    sums,_=loss_sums(z.reshape(n,6,2,4,4),b["masks"][i:i+n],b["labels"][i:i+n])
                    l,_=reduce(sums,counts)
                    if a.mode=="invariant":
                        cs,_=context_invariance_sum(z.reshape(n,6,2,4,4),b["masks"][i:i+n])
                        ctx_per[name]=ctx_per.get(name,0.)+float(cs.detach())
                        if ctxcount:l=l+cs/ctxcount
                    chunk_loss=chunk_loss+l
                    if name not in sums_per:sums_per[name]={k:0. for k in sums}
                    for k,v in sums.items():sums_per[name][k]+=float(v.detach())
                if a.mode=="full_deep":chunk_loss=chunk_loss/len(r)
                chunk_loss.backward()
            # Gradient clipping per independent head in frozen mode; shared
            # adapter head+trainable encoder jointly in trainable arms.
            if a.mode in ("frozen","invariant"):
                for h in list(model.heads.values())+[model.rawdc.head]:
                    torch.nn.utils.clip_grad_norm_(h.parameters(),5,error_if_nonfinite=True)
            else:torch.nn.utils.clip_grad_norm_([*heads,*enc],5,error_if_nonfinite=True)
            if u in (1,UPDATES):
                grad={n:float(v.grad.float().norm()) if v.grad is not None else None for n,v in model.named_parameters() if v.requires_grad}
                write(a.output/f"gradient_update{u}.json",grad)
            opt.step();expo[fit.cpu()]+=1
            row=dict(update=u,counts=counts,train_batch={k:dict(total=reduce(v,counts)[0],**reduce(v,counts)[1]) for k,v in sums_per.items()})
            if a.mode=="invariant":
                for k,x in row["train_batch"].items():
                    x["context_invariance"]=ctx_per[k]/ctxcount if ctxcount else 0.
                    x["context_valid_sources"]=ctxcount
                    x["total"]+=x["context_invariance"]
            with (a.output/"recipes.jsonl").open("a") as f:
                m=b["metadata"]
                f.write(json.dumps(jsonable(dict(update=u,seed=b["seed"],ids=b["ids"],tubelets=b["t"],windows=b["chosen"],random_tubelets=b["rt"],random_windows=b["rw"],recipe=m["recipe"] if "recipe" in m else m)))+"\n")
        else:row=dict(update=0)
        if u%20==0:
            row.update({name:eval_loss(model,b,invariant=a.mode=="invariant") for name,b in fixed.items()})
            hist.append(row);write(a.output/"history.json",hist)
            print(json.dumps(dict(mode=a.mode,update=u,seconds=time.monotonic()-start,
                    local_selection={k:v["total"] for k,v in row["selection"].items()})),flush=True)
        elif u:
            hist.append(row);write(a.output/"history.json",hist)
    if not expo[fit.cpu()].eq(UPDATES).all() or expo[cal.cpu()].any() or expo[sel.cpu()].any():raise RuntimeError("Invalid local exposures")
    dnorm={}
    for name,param in model.named_parameters():
        if name in init:
            diff=param.detach()-init.pop(name);dnorm[name]=dict(max=float(diff.abs().max()),norm=float(diff.float().norm()))
    write(a.output/"parameter_deltas.json",dnorm)
    save_checkpoint(storage/"checkpoint.pt",model,opt,a.mode)
    checkpoint_sha=digest(storage/"checkpoint.pt")
    write(a.output/"checkpoint_reference.json",dict(path=str(storage/"checkpoint.pt"),sha256=checkpoint_sha,updates=UPDATES,source_exposures=expo))
    # Test all three fixed heldout geometry variants, full image native maps.
    syn={}
    for j in range(3):
        b=fixed["selection"] if j==0 else batch_generate(data,sel,labels,SEED+70000+j*1009,"heldout")
        v=b["full_variants"];raw=dense_maps(model,v.flatten(0,1))
        fields={k:z.reshape(len(sel),5,2,12,16) for k,z in raw.items()}
        rows=source_metrics(fields,b,c["ids"],groups)
        syn[str(j)]={k:{s:dict(summary=summarize(rs),rows=rs) for s,rs in heads.items()} for k,heads in rows.items()}
        torch.save(dict(fields=fields,masks=b["full_masks"].cpu(),variants=v.cpu(),ids=b["ids"].cpu(),tubelets=b["t"].cpu()),a.output/f"synthetic_variant{j}.pt")
    write(a.output/"synthetic_results.json",syn)
    real={}
    for i in range(0,80,4):
        maps=dense_maps(model,data[i:i+4].flatten(0,1))
        for k,z in maps.items():real.setdefault(k,[]).append(z.reshape(-1,6,2,12,16))
    real={k:torch.cat(v) for k,v in real.items()}
    torch.save(real,a.output/"real_native_scores.pt")
    info={}
    clean_fit=fit.cpu()[c["labels"][fit.cpu()]==0];s=sel.cpu();truth=c["labels"][s]
    for k,z in real.items():
        mx=z.flatten(1).max(1).values
        threshold=float(mx[cal.cpu()].max());train_q95=float(torch.quantile(mx[clean_fit],.95))
        a1=mx[s]>threshold;a0=mx[s]>train_q95
        info[k]=dict(calibration_max=threshold,fit_q95=train_q95,calibration_maxima=mx[cal.cpu()].tolist(),fit_clean_maxima=mx[clean_fit].tolist(),
                     source_maxima=mx.tolist(),sign_source_maxima=z.amax((1,3,4)).tolist(),
                     selection_clean_alerts=int(a1[truth==0].sum()),selection_spill_alerts=int(a1[truth==1].sum()),
                     fit_threshold_clean_alerts=int(a0[truth==0].sum()),fit_threshold_spill_alerts=int(a0[truth==1].sum()),
                     selection_auc=float(roc_auc_score(truth.numpy(),mx[s].numpy())))
    write(a.output/"calibration.json",info)
    # Exact finite locality: distant tile vs modified tile, same original real input.
    probe=data[sel[:1],2];modified=probe.clone();modified[:,:,:64,:64]=1-modified[:,:,:64,:64]
    old=dense_maps(model,probe);new=dense_maps(model,modified);repeat=dense_maps(model,probe.clone())
    controls={k:dict(repeat_error=float((z-repeat[k]).abs().max()),
             all_other_windows_max_error=float((z-new[k]).abs()[...,4:,:].max()),
             right_windows_max_error=float((z-new[k]).abs()[...,:4,4:].max()),
             modified_tile_max_change=float((z-new[k]).abs()[...,:4,:4].max())) for k,z in old.items()}
    write(a.output/"locality_controls.json",controls)
    gates={}
    for k in real:
        if k=="contrast":continue
        criteria={}
        for sign in SIGNS:
            parts=[v[k][sign]["summary"] for v in syn.values()]
            baseline=[v["contrast"][sign]["summary"] for v in syn.values()]
            strict=all(all(p[t+"_positive_units"]>=12 and p[t+"_valid_units"]==14 for t in ("paired","shape","opposite"))
                       and p["ap_valid_units"]==14 and p["ap"]>=2*p["prevalence"] and p["ap"]>q["ap"] for p,q in zip(parts,baseline))
            criteria[sign]=dict(macro_ap=sum(p["ap"] for p in parts)/3,macro_peak=sum(p["peak"] for p in parts)/3,
                            shape_positive_units=[p["shape_positive_units"] for p in parts],
                            sign_positive_units=[p["opposite_positive_units"] for p in parts],
                            pass_proxy=strict and sum(p["peak"] for p in parts)/3>=.70)
        gates[k]=dict(**criteria,both_signs_pass=all(x["pass_proxy"] for x in criteria.values()) and info[k]["selection_clean_alerts"]<=2 and controls[k]["all_other_windows_max_error"]<=1e-5 and controls[k]["right_windows_max_error"]<=1e-5)
    write(a.output/"results.json",dict(checkpoint_sha256=checkpoint_sha,mode=a.mode,optimizer_updates=UPDATES,gates=gates,calibration=info,
                                     global_checkpoint_sha256=settings["global_checkpoint_sha256"],locality_controls=controls,
                                     elapsed_seconds=time.monotonic()-start,real_liquid_localization_validated=False,hot_cold_physical_labels_verified=False))
    # only fixed-evaluation rows for comparable curves.
    curves(a.output,[r for r in hist if "fit" in r])
    # Always final layer as comparison primary, no selected best real map.
    render(a.output,c,real,info,"dense21_final" if a.mode=="dense21" else "final",range(80))
    print(json.dumps(dict(stage="complete",mode=a.mode,gates=gates)),flush=True)

if __name__=="__main__":main()
