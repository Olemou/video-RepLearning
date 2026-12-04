#!/usr/bin/env python3
"""Frozen local heads on the 52 cold-event-excluded/additional-clean files.

Historical corpus exposure and unknown clean scene grouping prevent an
untouched independent test. No real spatial annotations or target fitting.
"""
import argparse,json,os,re,sys,socket
from pathlib import Path
import torch
from PIL import Image,ImageDraw
from train import ROOT,EXP,GROUP,ARMS,RAW_CHANNELS,digest,write,image_overlay
from model import LocalFeatures,LocalReadout
from vision_model.data.video_dataset import VideoManifestDataset
from vision_model.data.sampling import TemporalSamplingConfig
from vision_model.data.transforms import OfficialVJEPA2Transform
from vision_model.models.encoder import load_pretrained_encoder

BASE=ROOT/"reports/experiments"
RUNS={"unanchored":BASE/"spill_local_counterfactual_20261204",
      "anchored":BASE/"spill_local_counterfactual_anchored_20261204",
      "cold_directed":BASE/"spill_local_counterfactual_cold_20261204",
      "hard_clean":BASE/"spill_local_counterfactual_hard_clean_20261204"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--only-model",choices=tuple(RUNS),nargs="+",default=["unanchored","anchored","cold_directed"])
    a=p.parse_args();runs={k:RUNS[k] for k in a.only_model}
    if a.output.exists():raise FileExistsError(a.output)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or not os.environ.get("SLURM_JOB_ID"):raise RuntimeError("Allocated GPU required")
    torch.set_num_threads(4);dev=torch.device("cuda:0")
    c=torch.load(EXP/"prepared/prepared.pt",map_location="cpu",weights_only=False,mmap=True)
    prov=json.loads((BASE/"spill_event_provenance_20261204/results.json").read_text())
    pool=json.loads((BASE/"spill_context_locality_20261106/source_excluded/results.json").read_text())
    by_id={r["video_id"]:r for r in pool["sources"]}
    ids=prov["excluded_only_query_ids"]
    if len(ids)!=52 or len(set(ids))!=52 or set(ids)&set(c["ids"]):raise RuntimeError("Incorrect source exclusion")
    if set(c["source_sha256"])&{by_id[x]["sha256"] for x in ids}:raise RuntimeError("Byte leakage")
    if len({by_id[x]["sha256"] for x in ids})!=52:raise RuntimeError("Duplicate queries")
    def anchor(x):return int(re.search(r"(\d+)$",x).group())//2*2
    excluded_cold={anchor(x) for x in ids if by_id[x]["label"]}
    observed_cold={anchor(x) for x,y in zip(c["ids"],c["labels"]) if int(y)==1}
    if excluded_cold&observed_cold or len(excluded_cold)!=7:raise RuntimeError("Event leakage")
    meta=c["metadata"]
    if digest(Path(meta["encoder_dir"])/"model.safetensors")!=meta["encoder_sha256"]:raise RuntimeError("Weight drift")
    tr=OfficialVJEPA2Transform(meta["encoder_dir"],preserve_field_of_view=True)
    dataset=VideoManifestDataset("/home/olemou/videos/manifest.jsonl",dataset_root="/home/olemou/videos",
                  sampling=TemporalSamplingConfig(**meta["sampling"]),transform=None)
    lookup={r.video_id:i for i,r in enumerate(dataset.records)}
    mean=torch.tensor(c["normalization"]["mean"]).view(1,3,1,1)
    std=torch.tensor(c["normalization"]["std"]).view(1,3,1,1)
    def get(name):
        item=dataset[lookup[name]]
        record=dataset.records[lookup[name]]
        if abs(item["source_fps"]-record.fps)>1e-3 or tuple(item["video"].shape[-2:])!=(record.height,record.width):
            raise RuntimeError(f"Decoded header changed {name}")
        pixels=((tr(item["video"])*std+mean)*255).round().clamp(0,255).byte()
        valid=item["temporal_valid_mask"].reshape(6,2).all(1)
        return pixels,item["frame_indices"],valid
    # Two fixed original cache replays verify exactly the new path.
    checks=[]
    for i in (int(c["train_indices"][0]),int(c["selection_indices"][-1])):
        px,idx,valid=get(c["ids"][i])
        err=int((px.int()-c["pixels"][i,0].int()).abs().max())
        if err or not torch.equal(idx,c["frame_indices"][i]) or not torch.equal(valid,c["valid"][i]):
            raise RuntimeError(f"Prepared source replay failed {c['ids'][i]}: {err}")
        checks.append(dict(id=c["ids"][i],max_pixel_difference=err,frame_indices_equal=True))
    pre=load_pretrained_encoder(meta["encoder_dir"],local_files_only=True).encoder
    ext=LocalFeatures(pre.patch_embed.proj.weight.detach(),c["normalization"]["std"]).eval().to(dev);del pre
    models={};cal={};hashes={}
    for name,run in runs.items():
        state=torch.load(run/"checkpoint.pt",map_location="cpu",weights_only=False)
        settings=json.loads((run/"settings.json").read_text())
        expected=json.loads((run/"results.json").read_text())["checkpoint_sha256"]
        if digest(run/"checkpoint.pt")!=expected or state["split_sha256"]!=digest(GROUP/"split.json") or settings["teacher_encoder_sha256"]!=meta["encoder_sha256"]:
            raise RuntimeError("Run provenance mismatch")
        if not torch.equal(state["projection_kernel"],ext.kernel.cpu()):raise RuntimeError("Frozen gray projection mismatch")
        models[name]={}
        for arm,ch in zip(ARMS,(RAW_CHANNELS,RAW_CHANNELS+ext.kernel.shape[0])):
            m=LocalReadout(ch);m.load_state_dict(state["local_heads"][arm],strict=True)
            models[name][arm]=m.to(dev).eval().requires_grad_(False)
        cal[name]=json.loads((run/"calibration.json").read_text())
        hashes[name]=expected
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"source_snapshot").mkdir()
    (a.output/"source_snapshot"/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    gallery=a.output/"figures";gallery.mkdir()
    rows=[]
    for name in ids:
        row=by_id[name]
        path=Path("/home/olemou/videos")/row["video_path"]
        if digest(path)!=row["sha256"]:raise RuntimeError(f"Source hash changed {name}")
        pixels,idx,valid=get(name)
        valid_ids=valid.nonzero().flatten()
        record=dict(id=name,label=row["label"],source_sha256=row["sha256"],event=anchor(name) if row["label"] else None,
                    valid_tubelets=int(valid.sum()),frame_indices=idx.tolist(),models={})
        if not len(valid_ids):
            record["status"]="abstain_no_valid_tubelet";rows.append(record);continue
        cropped=pixels[:,:,32:224,:]
        pairs=(cropped.float().mean(1).reshape(6,2,192,256)/255)[valid].to(dev)
        with torch.no_grad():
            feat=ext(pairs);fields={}
            for k,m in models.items():
                fields[k]={}
                record["models"][k]={}
                for arm,z in zip(ARMS,feat):
                    score=m[arm](z).cpu();fields[k][arm]=score
                    limit=cal[k][arm]["threshold"]
                    record["models"][k][arm]=dict(max_logit=float(score.max()),threshold=limit,alert=bool(score.max()>limit),
                          fraction_above_threshold=float((score>limit).float().mean()))
        # Save all native tubelet fields, one predeclared middle-observed panel.
        folder=gallery/name;folder.mkdir()
        torch.save(dict(fields=fields,valid_tubelet_ids=valid_ids,frame_indices=idx),folder/"native.pt")
        for j,t in enumerate(valid_ids.tolist()):
            im=cropped[2*t+1].permute(1,2,0)
            canvas=Image.new("RGB",(5*256,64+len(runs)*212),"white");d=ImageDraw.Draw(canvas)
            d.text((4,4),f"{name} | additional file, original80 cold events excluded | frame {int(idx[2*t+1])}",fill="black")
            d.text((4,24),"Synthetic appearance proxy only. Fixed raw sigmoid [0,1]; excess above original train-clean source-max threshold in 4 logit units.",fill="black")
            d.text((4,44),"No true spill mask or independent scene test. No refitted threshold.",fill="black")
            for r,k in enumerate(runs):
                y=64+r*212
                d.text((3,y),k,fill="black");canvas.paste(Image.fromarray(im.numpy()),(0,y+20))
                for m,arm in enumerate(ARMS):
                    a1=fields[k][arm][j]
                    for col,s,scale,cap in ((2*m+1,a1.sigmoid(),1.,arm+" score"),(2*m+2,(a1-cal[k][arm]["threshold"]).clamp_min(0),4.,arm+" excess")):
                        d.text((col*256+3,y),cap,fill="black");canvas.paste(image_overlay(im,s,scale),(col*256,y+20))
            canvas.save(folder/f"tubelet_{t+1}.png")
        record["status"]="measured";rows.append(record)
        print(json.dumps(record),flush=True)
    summary={}
    for k in runs:
        summary[k]={}
        for arm in ARMS:
            clean=[r["models"][k][arm] for r in rows if r["label"]==0 and r["status"]=="measured"]
            cold=[r for r in rows if r["label"]==1 and r["status"]=="measured"]
            group={event:[r["models"][k][arm]["alert"] for r in cold if r["event"]==event] for event in excluded_cold}
            summary[k][arm]=dict(measured_clean=len(clean),clean_alerts=sum(r["alert"] for r in clean),
                measured_cold=len(cold),cold_alerts=sum(r["models"][k][arm]["alert"] for r in cold),
                cold_events_both_alert=sum(len(v)==2 and all(v) for v in group.values()),
                cold_events_any_alert=sum(any(v) for v in group.values()))
    write(a.output/"results.json",dict(sources=rows,summary=summary,checkpoint_sha256=hashes,
         replay_checks=checks,code_sha256=digest(Path(__file__)),source_provenance_sha256=digest(BASE/"spill_event_provenance_20261204/results.json"),
         original_split_sha256=digest(GROUP/"split.json"),job=os.environ["SLURM_JOB_ID"],step=os.environ.get("SLURM_STEP_ID"),
         host=socket.gethostname(),gpu=torch.cuda.get_device_name(0),source_exposure="historical; not independent scene test",
         no_new_training=True,localization_validated=False))
    html=["<!doctype html><meta charset='utf-8'><h1>Additional 52 real source local scores</h1><p>Original80 IDs/hashes and known cold events excluded. Thresholds fit on original train only. No annotation or independent scene claim.</p>"]
    for r in rows:
        if r["status"]!="measured":continue
        name=r["id"];folder=gallery/name;paths=sorted(folder.glob("tubelet_*.png"))
        html.append(f'<h2>{name}</h2><p>'+ " ".join(f'<a href="{name}/{p.name}">{p.stem}</a>' for p in paths)+f'</p><img loading="lazy" style="max-width:100%" src="{name}/{paths[len(paths)//2].name}">')
    (gallery/"index.html").write_text("\n".join(html))
if __name__=="__main__":main()
