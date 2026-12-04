#!/usr/bin/env python3
"""Train original causal trajectory and disjoint annotation-free local controls.

One real allocated H100, opt-in folder, 100 fixed updates, no real region label.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,shutil,socket,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts"),str(Path(__file__).parent)]
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from PIL import Image,ImageDraw
from model import LocalFeatures,LocalReadout,RAW_CHANNELS,MAX_RADIUS,loss_sums,counts_for_masks,reduce_sums,contrast_baseline
from renderer import render_counterfactual
from prepare_experiment81 import digest
from train_grouped_trajectory import prepare_grouped_data,recognition_results
from train_trajectory import select_training_views
from train_experiment81 import digest_tensor_state
from report_experiment81 import panel,font,tsne
from vision_model.models.encoder import load_pretrained_encoder
from vision_model.training.relative_clock import trajectory_model_for_clock
from vision_model.training.trajectory import trajectory_loss
from vision_model.interpretability.map_geometry import nonnegative_evidence_colors

EXP=ROOT/"reports/experiments/experiment_81_execution_20261106"
GROUP=ROOT/"reports/experiments/spill_event_grouped_80_20261204"
SEED=239
UPDATES=100
ARMS=("raw","raw_patch")
CHUNK=12


def jsonable(x):
    if torch.is_tensor(x):return x.detach().cpu().tolist()
    if isinstance(x,dict):return {k:jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [jsonable(v) for v in x]
    return x


def write(path,data):
    path.write_text(json.dumps(jsonable(data),indent=2,allow_nan=False)+"\n")


def generate(data,indices,labels,seed,family,device,*,polarity_mode="both"):
    gen=torch.Generator(device=data.device).manual_seed(seed)
    tube=torch.randint(0,6,(len(indices),),generator=gen,device=device)
    base=data[indices,tube].contiguous()
    pos,pm,nu,nm,meta=render_counterfactual(base,gen,family=family,polarity_mode=polarity_mode)
    # No cold region labels. Support is based on actual generated differential.
    if base.shape!=pos.shape or pos.shape!=nu.shape or pm.shape!=nm.shape:
        raise RuntimeError("Renderer shape mismatch")
    if any(not x.isfinite().all() for x in (base,pos,nu,pm,nm)):
        raise RuntimeError("Nonfinite generated proxy")
    if any(not (x>=0).all() or not (x<=1).all() for x in (base,pos,nu,pm,nm)):
        raise RuntimeError("Out-of-range proxy")
    def support(x):
        changed=(x!=base).any(1,keepdim=True)
        return F.avg_pool2d(changed.float(),8,8)[:,0]
    # Renderer zeros small tails before returning; independently verify actual nonzero changes.
    for supplied,actual in ((pm,support(pos)),(nm,support(nu))):
        if not torch.equal(supplied.float(),actual.float()):
            raise RuntimeError("Renderer actual-change support mismatch")
    return dict(base=base,pos=pos,nu=nu,pm=pm,nm=nm,labels=labels[indices],
                indices=indices,tubelets=tube,metadata=meta,seed=seed,family=family)


@torch.no_grad()
def feature_bank(extractor,batch):
    """Exact same generated pairs for both local arms."""
    arms={key:[] for key in ARMS};baselines=[]
    for start in range(0,len(batch["base"]),CHUNK):
        n=min(CHUNK,len(batch["base"])-start)
        x=torch.cat([batch[k][start:start+n] for k in ("base","pos","nu")])
        raw,ext=extractor(x)
        for name,value in zip(ARMS,(raw,ext)):
            arms[name].append(torch.stack(value.split(n),1))
        baselines.append(torch.stack(contrast_baseline(raw).split(n),1))
    return {k:torch.cat(v) for k,v in arms.items()},torch.cat(baselines)


def evaluate_local(model,features,batch,*,anchor_positive=False,hard_clean=False):
    sums={key:0. for key in ("rank","specificity","clean_base","clean_nuisance")}
    if anchor_positive:sums["proxy_anchor"]=0.
    if hard_clean:sums["clean_hard"]=0.
    counts={key:0 for key in sums}
    fields=[]
    with torch.no_grad():
        for i in range(0,len(features),CHUNK):
            a=features[i:i+CHUNK]
            n=len(a)
            output=model(a.flatten(0,1)).reshape(n,3,*a.shape[-2:])
            f,c=loss_sums(*output.unbind(1),batch["pm"][i:i+n],batch["nm"][i:i+n],batch["labels"][i:i+n],anchor_positive=anchor_positive,hard_clean=hard_clean)
            for k in f:sums[k]+=float(f[k]);counts[k]+=c[k]
            fields.append(output.cpu())
    total,terms=reduce_sums(sums,counts)
    return dict(total=total,**terms,counts=counts),torch.cat(fields)


def eval_global(model,teacher,c,labels,train,sel):
    model.eval()
    out={};z=torch.empty(80,2,128)
    with torch.no_grad():
        for key,idx in (("train",train),("selection",sel)):
            _,parts,r=trajectory_loss(model,teacher[idx,:2],c["valid"][idx.cpu()].to(teacher.device),
                         c["timestamps"][idx.cpu()].to(teacher.device),labels[idx],epoch=20,curriculum_epochs=20)
            out[key]={k:float(v) for k,v in parts.items()}
            z[idx.cpu()]=r["embedding"].reshape(len(idx),2,-1).cpu()
    scores,proto=recognition_results(z[:,0],labels.cpu(),train.cpu(),sel.cpu(),
                                      c["groups"])
    for k in out:out[k].update(scores[k])
    return out,z,proto


def metrics(fields,batch,ids,groups,labels):
    out=[]
    pm=batch["pm"].cpu();nm=batch["nm"].cpu()
    for j,i in enumerate(batch["indices"].cpu().tolist()):
        a,b,n=fields[j].unbind(0)
        delta=b-a;nd=n-a
        inner=pm[j]>=.5;common=inner&(nm[j]>=.5)
        eval_cells=inner|(pm[j]==0)
        flat=delta.flatten()
        has_peak=(flat==flat.max()).sum()==1 and flat.max()>0
        # No ties, no peak on merely large negative gradients.
        hit=bool(has_peak and inner.flatten()[int(flat.argmax())])
        valid=bool(inner.any() and (~inner&eval_cells).any())
        ap=(float(average_precision_score(inner[eval_cells].numpy(),
             delta[eval_cells].numpy())) if valid else None)
        mean=float(delta[inner].mean()) if inner.any() else None
        spec=float((b-n)[common].mean()) if common.any() else None
        nuisance_effect=float(nd[nm[j]>=.5].mean()) if (nm[j]>=.5).any() else None
        out.append(dict(id=ids[i],source_index=i,group=groups[i],label=int(labels[i]),
            paired_mean_increase=mean,common_support_specificity=spec,peak_hit=hit,
            proxy_inside_mean_logit=float(b[inner].mean()) if inner.any() else None,
            base_inside_mean_logit=float(a[inner].mean()) if inner.any() else None,
            proxy_inside_positive_logit_fraction=float((b[inner]>0).float().mean()) if inner.any() else None,
            proxy_sign=int(batch["metadata"]["actual_polarity"][j]),nuisance_sign=int(batch["metadata"]["actual_nuisance_polarity"][j]),opposite_nuisance=bool(batch["metadata"]["opposite_polarity_nuisance"][j]),evolves=bool(batch["metadata"]["evolves"][j]),support_iou=float(batch["metadata"]["support_iou"][j]),
            actual_l1_proxy=batch["metadata"]["positive"]["l1_changed_per_frame"][j].cpu().tolist(),actual_l1_nuisance=batch["metadata"]["nuisance"]["l1_changed_per_frame"][j].cpu().tolist(),
            cell_ap=ap,prevalence=float(inner[eval_cells].float().mean()) if valid else None,
            support=int(inner.sum()),common=int(common.sum()),nuisance_effect=nuisance_effect,
            proxy_change_mean_l1=float((batch["pos"][j]-batch["base"][j]).abs().mean()),
            nuisance_change_mean_l1=float((batch["nu"][j]-batch["base"][j]).abs().mean()),
            peak_yx=[int(flat.argmax())//delta.shape[-1],int(flat.argmax())%delta.shape[-1]] if has_peak else None,delta_max=float(flat.max())))
    return out


def event_summary(rows):
    groups={}
    for r in rows:groups.setdefault(r["group"],[]).append(r)
    def avg(row,key):
        vals=[x[key] for x in row]
        return sum(vals)/len(vals) if all(v is not None for v in vals) else None
    by=[{k:avg(v,k) for k in ("paired_mean_increase","common_support_specificity","peak_hit","cell_ap","prevalence")}
        for v in groups.values()]
    def mean(k):
        a=[x[k] for x in by]
        return sum(x for x in a if x is not None)/len(a),sum(x is not None for x in a)
    return dict(events_or_clean_singletons=len(by),sources=len(rows),
        positive_units=sum(x["paired_mean_increase"] is not None and x["paired_mean_increase"]>0 for x in by),
        specificity_units=sum(x["common_support_specificity"] is not None and x["common_support_specificity"]>0 for x in by),
        strict_peak_rate=mean("peak_hit")[0],macro_cell_ap=mean("cell_ap")[0],
        macro_prevalence=mean("prevalence")[0],cell_ap_valid_units=mean("cell_ap")[1],
        positive_valid_units=mean("paired_mean_increase")[1],specificity_valid_units=mean("common_support_specificity")[1])


def image_overlay(im,score,scale=1.):
    color=nonnegative_evidence_colors(score.float().clamp_min(0),scale=scale)
    color=F.interpolate(color.permute(2,0,1)[None].float(),size=im.shape[:2],mode="nearest")[0].permute(1,2,0)
    return Image.fromarray((.6*color+.4*im).round().clamp(0,255).byte().numpy())


def render_real(out,c,real,calib,ids,train,models_or_device=None):
    g=out/"real_maps";g.mkdir()
    html=["<!doctype html><meta charset='utf-8'><h1>Local counterfactual proxy scores — NOT liquid masks</h1><p>All 80 recordings, real original 12 frames. Scores independent of global trajectory decision. q95 source-max on training clean only; blue below threshold is not verified dry.</p>"]
    for i,name in enumerate(ids):
        folder=g/name;folder.mkdir()
        for t in range(6):
            im=c["pixels"][i,0,2*t+1,:,32:224,:].permute(1,2,0)
            canvas=Image.new("RGB",(6*256,64+212*2),"white")
            d=ImageDraw.Draw(canvas)
            d.text((5,4),f"{name} | {'train' if i in train else 'selection'} | source frame {int(c['frame_indices'][i,2*t+1])} | local generated-cue prior, not trajectory attention",fill="black")
            d.text((5,24),"Raw/patch scores: uncalibrated sigmoid (fixed [0,1]); contrast baseline: fixed training scale. Each arm: training-clean q95 source-max excess at fixed 4 logit units.",fill="black")
            d.text((5,44),"Blue=low displayed score, red=high. Real spill region truth unavailable. No frame-wise normalization, ROI, or decoder.",fill="black")
            for row,(policy,title) in enumerate((("raw","raw local"),("raw_patch","raw + frozen patch projection"))):
                base_y=64+row*212
                canvas.paste(Image.fromarray(im.numpy()),(0,base_y+20))
                d.text((4,base_y),f"{title} | original",fill="black")
                a=real[policy][i,t].sigmoid()
                b=real["contrast"][i,t]
                q=calib[policy]["threshold"]
                excess=(real[policy][i,t]-q).clamp_min(0)
                maps=[(a,1.,"Raw proxy score"),(excess,4.,"Clean-threshold excess"),
                      (b,calib["contrast"]["display_scale"],"Fixed contrast baseline")]
                for col,(field,scale,caption) in enumerate(maps,1):
                    canvas.paste(image_overlay(im,field,scale),(col*256,base_y+20))
                    d.text((col*256+4,base_y),caption,fill="black")
                # Native score alone (without overlay) honestly shows support.
                colors=nonnegative_evidence_colors(a,scale=1.)
                heat=Image.fromarray(colors.numpy()).resize((256,192),Image.Resampling.NEAREST)
                canvas.paste(heat,(4*256,base_y+20));d.text((4*256+3,base_y),"Native score",fill="black")
                colors=nonnegative_evidence_colors(excess,scale=4.)
                canvas.paste(Image.fromarray(colors.numpy()).resize((256,192),Image.Resampling.NEAREST),(5*256,base_y+20))
                d.text((5*256+3,base_y),"Native excess",fill="black")
            canvas.save(folder/f"tubelet_{t+1}.png")
        html.append(f'<h2>{name}</h2><p>'+ " ".join(f'<a href="{name}/tubelet_{t}.png">Tubelet {t}</a>' for t in range(1,7)) +f'</p><img loading="lazy" style="max-width:100%" src="{name}/tubelet_4.png">')
    (g/"index.html").write_text("\n".join(html))


def render_synthetic(out,batch,fields,ids,variant):
    folder=out/"synthetic_review"/f"variant_{variant}"
    folder.mkdir(parents=True)
    for j,i in enumerate(batch["indices"].cpu().tolist()):
        base,pos,nu=[batch[k][j,1].cpu().mul(255).round().clamp(0,255).byte()[...,None].expand(-1,-1,3) for k in ("base","pos","nu")]
        canvas=Image.new("RGB",(5*256,3*212+48),"white");d=ImageDraw.Draw(canvas)
        d.text((4,4),f"{ids[i]} | heldout generated cue (NOT liquid) | variant {variant}",fill="black")
        d.text((4,23),"Generated synthetic support only, matched base/nuisance. Raw logits displayed through fixed sigmoid; paired change uses fixed scale 2.",fill="black")
        for row,(im,caption) in enumerate(((base,"Base"),(pos,"Generated proxy"),(nu,"Generated nuisance"))):
            y=48+row*212
            d.text((3,y),caption,fill="black");canvas.paste(Image.fromarray(im.numpy()),(0,y+20))
            mask=batch["pm"][j].cpu() if row==1 else batch["nm"][j].cpu() if row==2 else torch.zeros(24,32)
            support=Image.fromarray((mask*255).byte().numpy()).convert("RGB").resize((256,192),Image.Resampling.NEAREST)
            canvas.paste(support,(256,y+20));d.text((259,y),"Actual changed support",fill="black")
            for col,arm in enumerate(ARMS,2):
                canvas.paste(image_overlay(im,fields[arm][j,row].sigmoid()),(col*256,y+20))
                d.text((col*256+3,y),arm,fill="black")
            delta=(fields["raw_patch"][j,row]-fields["raw_patch"][j,0]).clamp_min(0)
            canvas.paste(image_overlay(im,delta,2.),(4*256,y+20));d.text((4*256+3,y),"Patch arm positive paired change",fill="black")
        canvas.save(folder/f"{ids[i]}.png")


def make_curves(out,history,rep):
    target=out/"tsne_curves";target.mkdir()
    tsne(target/"global_tsne.png",rep,title="Original four-loss global trajectory; local heads disjoint")
    for key,title,weight in (("total_loss","Four-loss global total",1),("semantic_loss","Episode ViCo",1),
        ("alignment_loss","Weighted alignment",.1),("prediction_loss","Future prediction",1),("retention_loss","Weighted retention",.1)):
        canvas=Image.new("RGB",(1050,550),"white");draw=ImageDraw.Draw(canvas)
        series=[(sp,[(r["update"],r["global"][sp][key]*weight) for r in history]) for sp in ("train","selection")]
        panel(draw,(20,20,1020,530),series,title);canvas.save(target/f"global_{key}.png")
    keys=["total","rank","specificity","clean_base","clean_nuisance"]
    if "proxy_anchor" in history[-1]["local_eval"]["raw"]["train"]:keys.append("proxy_anchor")
    if "clean_hard" in history[-1]["local_eval"]["raw"]["train"]:keys.append("clean_hard")
    for key in keys:
        canvas=Image.new("RGB",(1050,550),"white");d=ImageDraw.Draw(canvas)
        series=[(arm+" "+sp,[(r["update"],r["local_eval"][arm][sp][key]) for r in history if "local_eval" in r])
                for arm in ARMS for sp in ("train","selection")]
        panel(d,(20,20,1020,530),series,f"Local proxy {key} | fixed synthetic eval, every 10 updates")
        canvas.save(target/f"local_{key}.png")
    canvas=Image.new("RGB",(1050,550),"white");d=ImageDraw.Draw(canvas)
    series=[(a+" "+sp,[(r["update"],r["global"][sp]["total_loss"]+r["local_eval"][a][sp]["total"])
           for r in history if "local_eval" in r]) for a in ARMS for sp in ("train","selection")]
    panel(d,(20,20,1020,530),series,"Arithmetic global + local total (disjoint paths)")
    canvas.save(target/"combined_total.png")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--wall-limit",type=int,default=2700)
    p.add_argument("--anchor-positive",action="store_true")
    p.add_argument("--polarity-mode",choices=("both","cold"),default="both")
    p.add_argument("--hard-clean",action="store_true")
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if a.polarity_mode=="cold" and not a.anchor_positive:raise ValueError("Cold test requires positive score anchor")
    if a.hard_clean and not (a.polarity_mode=="cold" and a.anchor_positive):raise ValueError("Hard-clean ablation uses anchored cold arm")
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or "H100" not in torch.cuda.get_device_name(0) or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Actual allocated single H100 required")
    if not 1<=a.wall_limit<=2700:raise ValueError("Bounded pilot ceiling 45 GPU-min")
    torch.set_num_threads(4);device=torch.device("cuda");start=time.monotonic()
    c,split,train,sel=prepare_grouped_data(EXP/"prepared/prepared.pt",Path("/home/olemou/videos/manifest.jsonl"))
    original=json.loads((GROUP/"split.json").read_text())
    if json.loads(json.dumps(split))!=original:raise RuntimeError("Repaired split differs from prior control")
    c["groups"]=[q["group"] for q in split["sources"]]
    if digest(Path(c["metadata"]["encoder_dir"])/"model.safetensors")!=c["metadata"]["encoder_sha256"]:
        raise RuntimeError("Original teacher checkpoint changed")
    # Cache only original identity-view content; identical sampled 12 frames.
    # Thermal MP4s are converted to RGB; luminance average is explicit for this
    # new local proxy path. Canonical global raw/preprocessing remains untouched.
    content=torch.stack([c["pixels"][i,0,:, :,32:224,:].float().mean(1) for i in range(80)])/255
    data=content.reshape(80,6,2,192,256).to(device)
    labels=c["labels"].to(device);train=train.to(device);sel=sel.to(device)
    teacher=c["teacher"].to(device);times=c["timestamps"].to(device);valid=c["valid"].to(device)
    pretrained=load_pretrained_encoder(c["metadata"]["encoder_dir"],local_files_only=True).encoder
    extractor=LocalFeatures(pretrained.patch_embed.proj.weight.detach(),c["normalization"]["std"]).to(device).eval()
    del pretrained
    a.output.mkdir(parents=True,exist_ok=False)
    snap=a.output/"source_snapshot";snap.mkdir()
    hashes={}
    for fn in ("protocol.md","anchor_protocol.md","cold_protocol.md","hard_clean_protocol.md","train.py","model.py","renderer.py","test_model.py","test_renderer.py"):
        f=Path(__file__).parent/fn;shutil.copyfile(f,snap/fn);hashes[fn]=digest(f)
    dependencies=("scripts/train_grouped_trajectory.py","scripts/train_trajectory.py","scripts/train_experiment81.py",
                  "scripts/prepare_experiment81.py","scripts/diagnose_spill_representation.py","scripts/report_experiment81.py",
                  "src/vision_model/training/trajectory.py","src/vision_model/training/relative_clock.py",
                  "src/vision_model/training/vico.py","src/vision_model/models/encoder.py",
                  "src/vision_model/interpretability/map_geometry.py")
    for rel in dependencies:
        f=ROOT/rel;dest=snap/"dependencies"/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,dest);hashes[rel]=digest(f)
    encoder_files={f.name:digest(f) for f in Path(c["metadata"]["encoder_dir"]).glob("*.json")}
    write(a.output/"settings.json",dict(seed=SEED,updates=UPDATES,grouped_split_sha256=digest(GROUP/"split.json"),
          prepared_sha256=split["prepared_sha256"],teacher_encoder_sha256=c["metadata"]["encoder_sha256"],
          sources=split["sources"],gpu=torch.cuda.get_device_name(0),host=socket.gethostname(),
          job=os.environ.get("SLURM_JOB_ID"),step=os.environ.get("SLURM_STEP_ID"),torch_version=torch.__version__,
          code_hashes=hashes,command=sys.argv,git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),git_status=subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True),encoder_json_hashes=encoder_files,local_loss="rank + specificity + clean"+(" + generated-positive anchor" if a.anchor_positive else "")+(" + clean hard-negative" if a.hard_clean else ""),anchor_positive=a.anchor_positive,polarity_mode=a.polarity_mode,hard_clean=a.hard_clean,global_loss="ViCo+.1align+predict+.1keep",
          local_scope="disjoint scoring of generated prior; NOT spill detector or global attribution",
          manual_spatial_annotations=0,mil=False,decoder=False,clock_policy="relative_prefix",
          local_max_chebyshev_radius_bound_px=MAX_RADIUS,wall_limit=a.wall_limit,
          training_generator_seed_formula="239 + update*104729 + 40000",
          eval_seeds={"train":SEED+60000,"selection":[SEED+70000+j*1009 for j in range(3)]},
          local_data="content grayscale, 80x6x2x192x256; no letterbox; two causal observed frames",
          local_render_scale="fixed sigmoid[0,1]; excess above train-clean source-max q95 fixed 4 logit units"))
    torch.manual_seed(SEED)
    global_model=trajectory_model_for_clock(1024,"relative_prefix").to(device)
    prior=torch.load(GROUP/"relative_prefix/checkpoint.pt",map_location="cpu",weights_only=False)
    if digest_tensor_state(global_model.state_dict())!=prior["settings"]["initial_trajectory_sha256"]:
        raise RuntimeError("Original global initialization mismatch")
    def ad(m):return torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=0.,eps=1e-12)
    gopt=ad(global_model)
    heads={}
    for arm,ch in zip(ARMS,(RAW_CHANNELS,RAW_CHANNELS+extractor.kernel.shape[0])):
        torch.manual_seed(SEED+1);heads[arm]=LocalReadout(ch).to(device)
    opts={k:ad(m) for k,m in heads.items()}
    # Fixed banks only for eval, heldout generator and selection groups not used for fit.
    fixed={sp:generate(data,ix,labels,SEED+offset,family,device,polarity_mode=a.polarity_mode)
           for sp,ix,offset,family in (("train",train,60000,"train"),("selection",sel,70000,"heldout"))}
    fixed_features={sp:feature_bank(extractor,b)[0] for sp,b in fixed.items()}
    write(a.output/"eval_proxy_recipes.json",{sp:{k:v for k,v in b.items() if k not in ("base","pos","nu","pm","nm")} for sp,b in fixed.items()})
    hist=[];exposures=torch.zeros(80,dtype=torch.long)
    for update in range(UPDATES+1):
        if time.monotonic()-start>=a.wall_limit:raise TimeoutError("Pilot compute budget exhausted")
        row=dict(update=update)
        if update:
            global_model.train()
            if update==21:gopt=ad(global_model)
            selected,_=select_training_views(c["teacher"],seed=SEED,epoch=update)
            gopt.zero_grad(set_to_none=True)
            total,_,_=trajectory_loss(global_model,selected[train.cpu()].to(device),valid[train],times[train],labels[train],
                                      epoch=update,curriculum_epochs=20)
            total.backward();torch.nn.utils.clip_grad_norm_(global_model.parameters(),5,error_if_nonfinite=True);gopt.step()
            b=generate(data,train,labels,SEED+update*104729+40000,"train",device,polarity_mode=a.polarity_mode)
            counts=counts_for_masks(b["pm"],b["nm"],b["labels"],anchor_positive=a.anchor_positive,hard_clean=a.hard_clean)
            if not all(counts.values()):raise RuntimeError("No positive source support")
            for opt in opts.values():opt.zero_grad(set_to_none=True)
            total_sums={a:{k:0. for k in counts} for a in ARMS}
            actual={k:0 for k in counts}
            for i in range(0,len(train),CHUNK):
                n=min(CHUNK,len(train)-i)
                with torch.no_grad():features=extractor(torch.cat([b[k][i:i+n] for k in ("base","pos","nu")]))
                for j,(arm,model) in enumerate(heads.items()):
                    model.train();field=model(features[j]).reshape(3,n,*features[j].shape[-2:])
                    sums,chunk_count=loss_sums(*field.unbind(0),b["pm"][i:i+n],b["nm"][i:i+n],b["labels"][i:i+n],anchor_positive=a.anchor_positive,hard_clean=a.hard_clean)
                    loss,_=reduce_sums(sums,counts)
                    loss.backward()
                    for k in sums:total_sums[arm][k]+=float(sums[k].detach())
                    if j==0:
                        for k in counts:actual[k]+=chunk_count[k]
            if actual!=counts:raise RuntimeError("Chunk source counts differ")
            for k,m in heads.items():
                torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opts[k].step()
            row["local_batch"]={}
            for arm in ARMS:
                value,terms=reduce_sums(total_sums[arm],counts)
                row["local_batch"][arm]=dict(total=value,**terms,counts=counts)
            exposures[train.cpu()]+=1
            with (a.output/"training_proxy_recipes.jsonl").open("a") as f:
                f.write(json.dumps(jsonable(dict(update=update,seed=b["seed"],indices=b["indices"],tubelets=b["tubelets"],metadata=b["metadata"])))+"\n")
        row["global"],z,proto=eval_global(global_model,teacher,c,labels,train,sel)
        if update%10==0:
            row["local_eval"]={}
            for arm,m in heads.items():
                m.eval()
                row["local_eval"][arm]={sp:evaluate_local(m,fixed_features[sp][arm],fixed[sp],anchor_positive=a.anchor_positive,hard_clean=a.hard_clean)[0] for sp in fixed}
            print(json.dumps(dict(update=update,global_selection=row["global"]["selection"]["total_loss"],
                       accuracy=row["global"]["selection"]["accuracy"],local=row["local_eval"])),flush=True)
        hist.append(row)
        if update%10==0 or update==UPDATES:write(a.output/"history.json",hist)
    if not exposures[train.cpu()].eq(UPDATES).all() or exposures[sel.cpu()].any():raise RuntimeError("Unexpected training exposure")
    delta=max(float((v.cpu()-prior["trajectory"][k]).abs().max()) for k,v in global_model.state_dict().items())
    print(json.dumps(dict(stage="global_checkpoint_comparison",max_parameter_difference=delta)),flush=True)
    ck=dict(trajectory={k:v.cpu() for k,v in global_model.state_dict().items()},
            local_heads={a:{k:v.cpu() for k,v in m.state_dict().items()} for a,m in heads.items()},
            projection_kernel=extractor.kernel.cpu(),global_optimizer=gopt.state_dict(),
            local_optimizers={a:o.state_dict() for a,o in opts.items()},source_exposures=exposures,
            split_sha256=digest(GROUP/"split.json"),optimizer_updates=UPDATES,global_vs_prior_max_difference=delta,
            settings_sha256=digest(a.output/"settings.json"),history_sha256=digest(a.output/"history.json"))
    torch.save(ck,a.output/"checkpoint.pt")
    reps=dict(ids=c["ids"],labels=c["labels"],train_indices=train.cpu(),selection_indices=sel.cpu(),
              embeddings=z,prototypes=proto,split_sha256=ck["split_sha256"])
    torch.save(reps,a.output/"representations.pt")
    # Final independent synthetic tests. No selection of training arm or seed.
    results={}
    for variant in range(3):
        b=fixed["selection"] if variant==0 else generate(data,sel,labels,SEED+70000+variant*1009,"heldout",device,polarity_mode=a.polarity_mode)
        feats,baseline=feature_bank(extractor,b)
        fields={"contrast":baseline.cpu()}
        for arm,m in heads.items():fields[arm]=evaluate_local(m,feats[arm],b,anchor_positive=a.anchor_positive,hard_clean=a.hard_clean)[1]
        rs={arm:metrics(f,b,c["ids"],c["groups"],c["labels"]) for arm,f in fields.items()}
        results[str(variant)]={arm:dict(summary=event_summary(rows),sources=rows) for arm,rows in rs.items()}
        torch.save(dict(fields=fields,base=b["base"].cpu(),positive=b["pos"].cpu(),nuisance=b["nu"].cpu(),
                positive_support=b["pm"].cpu(),nuisance_support=b["nm"].cpu(),indices=b["indices"].cpu(),
                tubelets=b["tubelets"].cpu(),metadata=jsonable(b["metadata"])),a.output/f"synthetic_variant_{variant}.pt")
        render_synthetic(a.output,b,fields,c["ids"],variant)
    write(a.output/"synthetic_results.json",results)
    # All real source maps. Calibration is entirely original training clean.
    real={k:[] for k in (*ARMS,"contrast")}
    for i in range(0,80,4):
        pairs=data[i:i+4].flatten(0,1)
        with torch.no_grad():
            raw,ext=extractor(pairs)
            for arm,features in zip(ARMS,(raw,ext)):
                real[arm].append(heads[arm](features).cpu().reshape(-1,6,24,32))
            real["contrast"].append(contrast_baseline(raw).cpu().reshape(-1,6,24,32))
    real={k:torch.cat(v) for k,v in real.items()}
    train_clean=train.cpu()[c["labels"][train.cpu()]==0];sel_clean=sel.cpu()[c["labels"][sel.cpu()]==0]
    calib={}
    for arm,field in real.items():
        maxima=field.flatten(1).max(1).values
        threshold=float(torch.quantile(maxima[train_clean],.95))
        scale=max(float(torch.quantile(field[train_clean].flatten(),.995)),1e-6) if arm=="contrast" else 1.
        calib[arm]=dict(threshold=threshold,display_scale=scale,train_clean_maxima=maxima[train_clean].tolist(),
                selection_clean_maxima=maxima[sel_clean].tolist(),selection_clean_alerts=int((maxima[sel_clean]>threshold).sum()),
                all_source_maxima=maxima.tolist(),selection_cold_alerts=int((maxima[sel.cpu()[c["labels"][sel.cpu()]==1]]>threshold).sum()))
    torch.save(real,a.output/"real_native_scores.pt");write(a.output/"calibration.json",calib)
    # Distant context and exact no-op, real held-out source (deterministic first).
    original=data[sel[:1],2].clone();changed=original.clone();changed[:,:,:24,:24]=1-changed[:,:,:24,:24]
    controls={}
    # Actual generated pair restored exactly at all changed pixels.
    paired=fixed["selection"];base=paired["base"][:1]
    posed=paired["pos"][:1];restored=torch.where(posed!=base,base,posed)
    if not torch.equal(restored,base):raise RuntimeError("Synthetic restoration failed")
    with torch.no_grad():
        fx=extractor(original);fy=extractor(changed);fz=extractor(original.clone())
        fa=extractor(original*.7+.1)
        fb=extractor(base);fr=extractor(restored)
        for arm,m,u,v,w,gain,bf,rf in zip(ARMS,heads.values(),fx,fy,fz,fa,fb,fr):
            p,q,r=m(u),m(v),m(w)
            distant=(p-q).abs()[:,12:,14:]
            controls[arm]=dict(noop_max_diff=float((p-r).abs().max()),
                           distant_max_diff=float(distant.max()),changed_max_diff=float((p-q).abs().max()),
                           local_chebyshev_bound_px=MAX_RADIUS,pass_distant=bool(distant.max()<=1e-5),
                           exact_restoration_input=True,restoration_score_max_diff=float((m(bf)-m(rf)).abs().max()),
                           global_affine_max_logit_change=float((m(gain)-p).abs().max()),
                           global_affine_mean_logit_change=float((m(gain)-p).abs().mean()))
    write(a.output/"locality_controls.json",controls)
    # Proxy gates deliberately require all 14 event/singleton units available.
    gates={}
    for arm in ARMS:
        cond=[]
        for v in results.values():
            s=v[arm]["summary"];base=v["contrast"]["summary"]
            cond.append(dict(events=int(s["events_or_clean_singletons"]),
                     positive=s["positive_units"]>=12 and s["positive_valid_units"]==14,
                     specificity=s["specificity_units"]>=12 and s["specificity_valid_units"]==14,
                     ap=s["cell_ap_valid_units"]==14 and s["macro_cell_ap"]>=2*s["macro_prevalence"] and s["macro_cell_ap"]>base["macro_cell_ap"],
                     peak_rate=s["strict_peak_rate"]))
        gates[arm]=dict(variants=cond,strict_peak_rate_mean=sum(x["peak_rate"] for x in cond)/3,
                clean_alerts=calib[arm]["selection_clean_alerts"],locality_pass=controls[arm]["pass_distant"])
        gates[arm]["proxy_gate_passed"]=controls[arm]["noop_max_diff"]<=1e-6 and controls[arm]["restoration_score_max_diff"]<=1e-6 and controls[arm]["changed_max_diff"]>0 and all(x["positive"] and x["specificity"] and x["ap"] for x in cond) and gates[arm]["strict_peak_rate_mean"]>=.7 and gates[arm]["clean_alerts"]<=2 and controls[arm]["pass_distant"]
    write(a.output/"results.json",dict(checkpoint_sha256=digest(a.output/"checkpoint.pt"),
        final_global=hist[-1]["global"],final_local=hist[-1]["local_eval"],global_vs_prior_max_difference=delta,
        gates=gates,calibration=calib,locality_controls=controls,seconds=time.monotonic()-start,
        anchor_positive=a.anchor_positive,polarity_mode=a.polarity_mode,hard_clean=a.hard_clean,local_proxy_only=True,real_liquid_localization_validated=False,manual_annotations=0,optimizer_updates=UPDATES))
    make_curves(a.output,hist,reps)
    render_real(a.output,c,real,calib,c["ids"],set(train.cpu().tolist()))
    print(json.dumps(dict(stage="complete",gates=gates)),flush=True)

if __name__=="__main__":main()
