#!/usr/bin/env python3
"""Numerical sanity check for BF16 production VJP, no training."""
from pathlib import Path
import json
import os
import time
import torch
from audit_known_cause_spatial import (load_inputs, episode_pixels, embeddings,
    group_specs, encode_one, SEED, AMP)
from vision_model.training.trajectory import TrajectoryModel
from vision_model.interpretability.prefix_input_gradients import prefix_input_gradient

def comparison(a,b):
    d=a-b
    return dict(max_abs=float(d.abs().max()),norm=float(d.norm()),
                relative_norm=float(d.norm()/a.norm().clamp_min(1e-30)),
                cosine=float(torch.nn.functional.cosine_similarity(a.flatten(),b.flatten(),dim=0)),
                reference_max=float(a.abs().max()),reference_norm=float(a.norm()))

def main():
    root=Path("reports/experiments/spill_known_cause_20261204")
    out=root/"reversal_diagnostic"
    out.mkdir(exist_ok=False)
    c,enc,wrapper=load_inputs()
    r=[r for r in group_specs(c) if r["split"]=="train"][0]
    _,px=episode_pixels(c,r,AMP)
    i=r["index"]
    v=c["valid"][i:i+1]; times=c["timestamps"][i:i+1].cuda()
    data=torch.load(root/"fit"/f"seed_{SEED}.pt",map_location="cpu",weights_only=False)
    model=TrajectoryModel(1024).cuda().eval().requires_grad_(False)
    model.load_state_dict(data["model"],strict=True)
    direction=(data["prototypes"][1]-data["prototypes"][0]).cuda()
    def score(f):
        return (embeddings(model,f,v.cuda(),times,grad=True)[:,0]@direction)[0]
    feature=encode_one(wrapper,px,v,torch.device("cuda"))
    leaf=feature.detach().requires_grad_()
    s=score(leaf)
    g1,=torch.autograd.grad(s,leaf,retain_graph=True)
    g2,=torch.autograd.grad(-s,leaf)
    result=dict(id=r["id"],cotangent_reversal=comparison(g1,-g2),modes={})
    for deterministic in (False,True):
        torch.use_deterministic_algorithms(deterministic)
        try:
            first=prefix_input_gradient(wrapper,px,v,score,torch.device("cuda"))
            second=prefix_input_gradient(wrapper,px,v,score,torch.device("cuda"))
            reverse=prefix_input_gradient(wrapper,px,v,lambda f:-score(f),torch.device("cuda"))
            result["modes"][str(deterministic)]=dict(
                score=first["score"],reverse_score=reverse["score"],
                replay_max_error=max(first["replay_max_error"],second["replay_max_error"],reverse["replay_max_error"]),
                feature_difference_vs_original=float((first["features"]-feature.cpu()).abs().max()),
                repeated=comparison(first["gradient"],second["gradient"]),
                reversed=comparison(first["gradient"],-reverse["gradient"]))
            torch.save(dict(first=first["gradient"],second=second["gradient"],reverse=reverse["gradient"]),out/f"gradients_{deterministic}.pt")
        except Exception as e:
            result["modes"][str(deterministic)]=dict(error=repr(e))
        print(json.dumps(result),flush=True)
    result.update(job=os.environ.get("SLURM_JOB_ID"),step=os.environ.get("SLURM_STEP_ID"),
        torch_version=torch.__version__)
    (out/"results.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":
    torch.set_num_threads(4)
    main()
