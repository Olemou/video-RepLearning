#!/usr/bin/env python3
"""Second explanation protocol after measured BF16 gradient repeat noise.
Uses the immutable original fit and records exploratory numerical status.
"""
from audit_known_cause_spatial import *
import audit_known_cause_spatial as known_cause_source

def explain(args):
    out=args.output/"explanations_v2"
    out.mkdir(parents=True,exist_ok=False)
    fit_dir=args.output/"fit"
    c,enc,wrapper=load_inputs()
    fit_meta=json.loads((fit_dir/"results.json").read_text())
    if (fit_meta["prepared_sha256"]!=digest(BASE/"prepared/prepared.pt")
        or fit_meta["code_sha256"]!=digest(Path(known_cause_source.__file__))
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
            repeated=prefix_input_gradient(wrapper,px,v,lambda f:scores(f)[0],device)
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
            norm=ante["gradient"].double().norm().clamp_min(1e-30)
            repeat_relative=float((ante["gradient"]-repeated["gradient"]).double().norm()/norm)
            reverse_relative=float((ante["gradient"]+neg["gradient"]).double().norm()/norm)
            numerical_pass=(reverse_relative<=.01 and repeat_relative<=.01 and
                            reverse_relative<=max(2*repeat_relative,1e-6))
            # This is a new exploratory repeat-noise criterion after the original failed
            # absolute check. Never silently relabel the old failed check as a pass.
            averaged_gradient=(ante["gradient"]+repeated["gradient"])*.5
            normalized_difference=(px-clean).abs()
            if not normalized_difference.any():raise RuntimeError("Marker disappeared after normalization")
            if normalized_difference[0,0,...,~pixmask].any():
                raise RuntimeError("Normalization spread cue outside support")
            a=explain_prefix_group(enc,px,scores,device)
            b=explain_attention_competition(enc,px,a["explicit_features"],scores,device)
            fields=dict(input_VJP=spatial_map(averaged_gradient),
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
                signed_reversal_error=reversal_error,repeat_gradient_relative=repeat_relative,
                reversed_gradient_relative=reverse_relative,numerical_repeat_criterion_pass=numerical_pass,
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
        step=os.environ.get("SLURM_STEP_ID"),not_real_liquid=True,classification_gate_passed=False,
        original_absolute_reversal_gate_failed=True,
        gradient_note="Two production BF16 repeated VJPs averaged, scoped exploratory 1% norm criterion; not exact deterministic gradients",
        method_source_sha256=digest(Path(__file__)),fit_method_sha256=fit_meta["code_sha256"]),indent=2)+"\n")
    print(json.dumps(dict(stage="explain_complete",summary=summary)),flush=True)



if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if not torch.cuda.is_available() or not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count()!=1:
        raise RuntimeError("Real single-GPU Slurm diagnostic required")
    torch.set_num_threads(4)
    explain(args)
