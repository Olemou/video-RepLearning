#!/usr/bin/env python3
"""Opt-in real-data spatial diagnostics of the repaired event split.

Production SDPA VJPs reuse the exact 10-view preparation batches. Conditional
attention maps use the separate two-view explicit-forward replay and disclose
its discrepancy. Maps are not local spill probabilities or masks.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import socket
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from audit_known_cause_spatial import BASE, CONTENT, load_inputs, digest
from prepare_experiment81 import normalize_bank
from vision_model.training.relative_clock import trajectory_model_for_clock
from vision_model.interpretability.prefix_input_gradients import prefix_input_gradient
from vision_model.interpretability.online_trajectory import explain_prefix_group
from vision_model.interpretability.attention_competition import explain_attention_competition
from vision_model.interpretability.map_geometry import nonnegative_evidence_colors

POLICIES = ("absolute", "relative_prefix")
KNOWN = {"cold_folderImage56", "cold_folderImage10", "cold_folderImage13"}
METHODS = ("input_VJP", "final_Agrad", "all_positive_grad", "logit_positive", "raw_rollout")


def margin_function(model, reps, index, device):
    """Same full split x two-view adapter batch as stored evaluation."""
    group = reps["train_indices"] if index in reps["train_indices"] else reps["selection_indices"]
    position = int((group == index).nonzero().item())
    base = reps["features"][group].to(device)
    valid = reps["valid"][group].to(device)
    times = reps["timestamps"][group].to(device)
    proto = reps["prototypes"].to(device)
    n, views, t, d = base.shape
    def score(features):
        if features.shape != (1, 2, t, d):
            raise ValueError("Expected exact identity and mirror feature rows")
        batch = base.clone()
        batch[position] = features[0]
        z = model(batch.reshape(n*views,t,d),
                  valid[:,None].expand(n,views,t).reshape(-1,t),
                  times[:,None].expand(n,views,t).reshape(-1,t),
                  detach_teacher=False)["embedding"]
        z = F.normalize(z[position*views].float(),dim=-1)
        margins = z @ proto.T
        return (margins[1]-margins[0]).reshape(1)
    return score


def input_grid(gradient):
    """Spatial mean absolute normalized-input derivative, each real tubelet."""
    g = gradient[0,0].reshape(6,2,3,256,256).abs().mean((1,2))
    return F.avg_pool2d(g[:,None],16)[:,0]


def map_geometry(field):
    content = field[:,CONTENT[0],CONTENT[1]]
    total = content.sum()
    flat = content.flatten()
    peak = flat.max()
    hits = (content == peak).nonzero()
    return dict(content_mass=float(total), padding_mass=float(field.sum()-total),
                native_content_max=float(peak),
                unique_peak_content_tyx=hits[0].tolist() if len(hits)==1 and peak>0 else None,
                top10pct_mass=float(flat.topk(max(1,flat.numel()//10)).values.sum()/total) if total>0 else None)


def render(path, image, maps, scales, title, scores):
    w,h=256,192
    canvas=Image.new("RGB",(w*(len(METHODS)+1),2*(h+26)+64),"white")
    d=ImageDraw.Draw(canvas)
    d.text((5,3),title,fill="black")
    d.text((5,23),"Blue=low sensitivity; red=high. Conditional attention is not production pixel attribution; rollout is class-agnostic.",fill="black")
    d.text((5,43),"Identity view, last sampled frame of each tubelet displayed. Native grid, common training-only scales; no spatial labels.",fill="black")
    # The time-indexed galleries separately cover all six real tubelets.
    for row, policy in enumerate(POLICIES):
        top=64+row*(h+26)
        d.text((4,top),f"{policy}: margin {scores[policy]:+.5f}",fill="black")
        canvas.paste(Image.fromarray(image.numpy()),(0,top+26))
        for j,key in enumerate(METHODS,1):
            m=maps[policy][key]
            if m.shape != (16,16):
                raise ValueError("Native 16x16 field required")
            color=nonnegative_evidence_colors(m[CONTENT],scale=scales[key])
            color=F.interpolate(color.permute(2,0,1)[None].float(),size=(h,w),mode="nearest")[0].permute(1,2,0)
            overlay=(.65*color+.35*image).round().clamp(0,255).byte()
            d.text((j*w+4,top),key,fill="black")
            canvas.paste(Image.fromarray(overlay.numpy()),(j*w,top+26))
    canvas.save(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Use actual single allocated GPU")
    torch.set_num_threads(4)
    device=torch.device("cuda")
    c,enc,wrapper=load_inputs()
    split=json.loads((a.root/"split.json").read_text())
    if split["prepared_sha256"]!=digest(BASE/"prepared/prepared.pt"):
        raise ValueError("Prepared bank differs from training")
    split_sha=digest(a.root/"split.json")
    arms={}
    for policy in POLICIES:
        arm=a.root/policy
        ck=torch.load(arm/"checkpoint.pt",map_location="cpu",weights_only=False)
        r=torch.load(arm/"representations.pt",map_location="cpu",weights_only=False)
        if ck["split_sha256"]!=split_sha or r["split_sha256"]!=split_sha or ck["settings"]["clock_policy"]!=policy or r["clock_policy"]!=policy:
            raise ValueError("Split/clock metadata mismatch")
        if r["ids"]!=c["ids"] or r["source_sha256"]!=c["source_sha256"] or not torch.equal(r["features"],c["teacher"][:,:2]):
            raise ValueError("Reference bank mismatch")
        if ck["encoder"] is not None or ck["optimizer_updates"]!=100:
            raise ValueError("Expected frozen grouped 100-update checkpoint")
        proto=r["prototypes"]
        z=F.normalize(r["embeddings"][:,0].float(),dim=-1)
        train=r["train_indices"]
        pp=torch.stack([F.normalize(z[train][r["labels"][train]==label].mean(0),dim=0) for label in (0,1)])
        if not torch.allclose(proto,pp,atol=1e-6,rtol=0):
            raise ValueError("Stored train-only prototype mismatch")
        model=trajectory_model_for_clock(1024,policy).to(device)
        model.load_state_dict(ck["trajectory"],strict=True)
        model.eval().requires_grad_(False)
        arms[policy]=(model,r,digest(arm/"checkpoint.pt"))
    r=arms[POLICIES[0]][1]
    if not all(torch.equal(r[k],arms[POLICIES[1]][1][k]) for k in ("train_indices","selection_indices","labels")):
        raise ValueError("Matched arms do not share split")
    train=r["train_indices"].tolist()
    calibration=[i for label in (0,1) for i in sorted((j for j in train if int(r["labels"][j])==label),key=lambda j:r["ids"][j])[:2]]
    queries=[i for i,name in enumerate(r["ids"]) if name in KNOWN and i not in calibration]
    queries+= [i for i in r["selection_indices"].tolist() if i not in queries]
    indices=list(dict.fromkeys(calibration+queries))
    a.output.mkdir(parents=True,exist_ok=False)
    metadata=dict(scope="all 16 grouped selection sources plus available historic failures and four deterministic training calibration sources",
        calibration_ids=[r["ids"][i] for i in calibration],query_ids=[r["ids"][i] for i in queries],
        checkpoint_sha256={k:x[2] for k,x in arms.items()},split_sha256=split_sha,
        prepared_sha256=split["prepared_sha256"],encoder_sha256=c["metadata"]["encoder_sha256"],
        method_sha256=digest(Path(__file__)),job=os.environ.get("SLURM_JOB_ID"),step=os.environ.get("SLURM_STEP_ID"),
        host=socket.gethostname(),gpu=torch.cuda.get_device_name(0),
        production_target="Normalized identity z cosine margin to fixed training-only prototypes",
        production="Exact all-ten-view prepared prefix replay, same trajectory split-wide evaluation; one VJP per query",
        conditional_attention="Two-view explicit BF16 forward; separate discrepancy and own-replay error recorded; not official LeGrad",
        numerical_note="Repeat/reverse audit on fixed train calibration only; prior BF16 nondeterminism not resolved",
        independent_scene_test=False,localization_validated=False,manual_annotations=0)
    (a.output/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    payloads=[];scales=None
    for i in indices:
        pixels=normalize_bank(c["pixels"][i],c["normalization"]).float()[None]
        valid=c["valid"][i:i+1]
        saved=c["teacher"][i:i+1]
        row=dict(id=r["ids"][i],index=i,label=int(c["labels"][i]),split="train" if i in train else "selection",
                 calibration=i in calibration,frame_indices=c["frame_indices"][i].tolist(),timestamps=c["timestamps"][i].tolist(),arms={})
        fields={}
        for policy,(model,rp,_) in arms.items():
            score=margin_function(model,rp,i,device)
            scorer=lambda f:score(f[:,:2])[0]
            with torch.no_grad():
                check=float(score(saved[:,:2].to(device))[0])
                z=F.normalize(rp["embeddings"][i,0].float(),dim=-1)
                saved_margin=float(z @ (rp["prototypes"][1]-rp["prototypes"][0]))
            ante=prefix_input_gradient(wrapper,pixels,valid,scorer,device)
            err=float((ante["features"]-saved).abs().max())
            if err>1e-6 or abs(check-saved_margin)>1e-5 or abs(check-ante["score"])>1e-5:
                raise RuntimeError(f"Production replay failed: {row['id']} {policy}: {err}")
            g=ante["gradient"]
            numeric={}
            if i in calibration:
                repeat=prefix_input_gradient(wrapper,pixels,valid,scorer,device)["gradient"]
                reverse=prefix_input_gradient(wrapper,pixels,valid,lambda f:-scorer(f),device)["gradient"]
                norm=g.double().norm().clamp_min(1e-30)
                nr=float((g-repeat).double().norm()/norm);nv=float((g+reverse).double().norm()/norm)
                numeric=dict(repeat_relative=nr,reverse_relative=nv,exploratory_1pct=(nr<=.01 and nv<=.01 and nv<=max(2*nr,1e-6)))
                del repeat,reverse
            explicit=explain_prefix_group(enc,pixels[:,:2],score,device)
            competition=explain_attention_competition(enc,pixels[:,:2],explicit["explicit_features"],score,device)
            maps=dict(input_VJP=input_grid(g),final_Agrad=explicit["final_attention_gradient"][0],
                      all_positive_grad=explicit["multilayer_positive"][0],
                      logit_positive=competition["logit_positive"][0].mean(0),
                      raw_rollout=explicit["rollout"][0])
            fields[policy]=maps
            row["arms"][policy]=dict(production_margin=ante["score"],saved_margin=saved_margin,
                production_feature_replay_error=err,production_vjp_self_replay_error=ante["replay_max_error"],
                explicit_feature_error=float((explicit["explicit_features"]-saved[:,:2]).abs().max()),
                explicit_margin=float(explicit["explicit_scores"][0]),
                explicit_self_replay_error=explicit["replay_max_feature_error"],
                competition_self_replay_error=competition["explicit_replay_max_error"],numeric_control=numeric,
                native_geometry={key:map_geometry(value) for key,value in maps.items()})
            # All-layer native gradient fields, no favorable block selection.
            torch.save(dict(maps=maps,layer_positive_probability_gradient=explicit["positive_gradients"][0],
                        layer_signed_probability_gradient=explicit["signed_gradients"][0],
                        layer_positive_logit_gradient=competition["logit_positive"][0],
                        layer_signed_logit_gradient=competition["logit_signed"][0],
                        diagnostics=row["arms"][policy]),a.output/f'{row["id"]}_{policy}.pt')
            del ante,g,explicit,competition
        payloads.append(dict(row=row,maps=fields))
        print(json.dumps(row),flush=True)
        (a.output/"progress.json").write_text(json.dumps([p["row"] for p in payloads],indent=2)+"\n")
        if len(payloads)==len(calibration):
            scales={k:max(float(torch.quantile(torch.cat([p["maps"][policy][k][:,CONTENT[0],CONTENT[1]].flatten()
                                    for p in payloads for policy in POLICIES]),.995)),1e-30) for k in METHODS}
            (a.output/"scales.json").write_text(json.dumps(scales,indent=2)+"\n")
        if scales is not None:
            for p in payloads if i==calibration[-1] else payloads[-1:]:
                j=p["row"]["index"]; name=p["row"]["id"]
                gallery=a.output/name;gallery.mkdir(exist_ok=False)
                for t in range(6):
                    image=c["pixels"][j,0,2*t+1,:,32:224,:].permute(1,2,0)
                    render(gallery/f"tubelet_{t+1}.png",image,
                           {pol:{k:v[t] for k,v in p["maps"][pol].items()} for pol in POLICIES},scales,
                           f"{name} | {p['row']['split']} | tubelet {t+1}; source frame {p['row']['frame_indices'][2*t+1]}",
                           {pol:p["row"]["arms"][pol]["production_margin"] for pol in POLICIES})
    (a.output/"results.json").write_text(json.dumps(dict(metadata=metadata,scales=scales,sources=[p["row"] for p in payloads]),indent=2)+"\n")

if __name__=="__main__":
    main()
