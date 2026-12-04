#!/usr/bin/env python3
"""Read-only gradient budget of the unchanged real four-loss objective."""
import argparse
import json
import os
from pathlib import Path
import torch
from vision_model.training.relative_clock import trajectory_model_for_clock
from vision_model.training.trajectory import trajectory_loss
from train_experiment81 import digest_tensor_state
from prepare_experiment81 import digest

WEIGHTS={"semantic_loss":1.0,"alignment_loss":.1,"prediction_loss":1.0,"retention_loss":.1}

def flat_gradient(value,inputs,retain_graph=True):
    grads=torch.autograd.grad(value,inputs,retain_graph=retain_graph,allow_unused=True)
    return [torch.zeros_like(p) if g is None else g.detach() for g,p in zip(grads,inputs)]

def norm_all(gs):
    return float(torch.sqrt(sum(g.double().square().sum() for g in gs)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(); torch.set_num_threads(4)
    if a.output.exists():raise FileExistsError(a.output)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Actual single H100 allocation required")
    device=torch.device("cuda");results=[]
    for policy in ("absolute","relative_prefix"):
        base=a.root/policy
        ck=torch.load(base/"checkpoint.pt",map_location="cpu",weights_only=False)
        rep=torch.load(base/"representations.pt",map_location="cpu",weights_only=False)
        if ck["split_sha256"]!=rep["split_sha256"] or ck["settings"]["clock_policy"]!=policy:
            raise ValueError("Checkpoint/representation provenance mismatch")
        for stage in ("initial","final"):
            torch.manual_seed(ck["settings"]["seed"])
            model=trajectory_model_for_clock(1024,policy).to(device).eval()
            if stage=="initial":
                if digest_tensor_state(model.state_dict())!=ck["settings"]["initial_trajectory_sha256"]:
                    raise RuntimeError("Initial model reconstruction mismatch")
            else:model.load_state_dict(ck["trajectory"],strict=True)
            params=list(model.named_parameters())
            for role,ids in (("train",rep["train_indices"]),("selection",rep["selection_indices"])):
                teacher=rep["features"][ids].to(device)
                student=teacher.clone().requires_grad_()
                loss,details,out=trajectory_loss(model,teacher,rep["valid"][ids].to(device),
                    rep["timestamps"][ids].to(device),rep["labels"][ids].to(device),
                    student_features=student,epoch=20,curriculum_epochs=20)
                # Same numerical forward as stored fixed evaluation; only a
                # diagnostic feature leaf is enabled. No encoder or update.
                hist=ck["history"][0 if stage=="initial" else -1][role]
                if any(abs(float(details[k].detach())-hist[k])>1e-6 for k in ["total_loss",*WEIGHTS]):
                    raise RuntimeError("Saved fixed-evaluation loss mismatch")
                inputs=[student,*[v for _,v in params]]
                grades={k:flat_gradient(w*details[k],inputs) for k,w in WEIGHTS.items()}
                total=flat_gradient(loss,inputs)
                sums=[sum(v[i] for v in grades.values()) for i in range(len(inputs))]
                error=norm_all([u-v for u,v in zip(total,sums)])/max(norm_all(total),1e-30)
                if error>1e-5:raise RuntimeError("Gradient sum decomposition failed")
                row=dict(policy=policy,stage=stage,split=role,source_count=len(ids),loss=float(loss.detach()),
                    total_feature_cotangent_norm=norm_all(total[:1]),total_parameter_norm=norm_all(total[1:]),
                    weighted_gradient_sum_relative_error=error,
                    terms={k:dict(weight=WEIGHTS[k],raw_loss=float(details[k].detach()),
                            feature_cotangent_norm=norm_all(g[:1]),parameter_gradient_norm=norm_all(g[1:]),
                            parameter_group_norms={prefix:norm_all([q for (name,_),q in zip(params,g[1:]) if name.split(".")[0]==prefix])
                                for prefix in sorted({name.split(".")[0] for name,_ in params})})
                           for k,g in grades.items()})
                results.append(row);print(json.dumps(row),flush=True)
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"results.json").write_text(json.dumps(dict(scope="fixed evaluation weighted-term gradient budget; no training, no end-to-end encoder gradient",
        results=results,job=os.environ["SLURM_JOB_ID"],step=os.environ.get("SLURM_STEP_ID"),
        gpu=torch.cuda.get_device_name(0),code_sha256=digest(Path(__file__)),
        checkpoint_sha256={p:digest(a.root/p/"checkpoint.pt") for p in ("absolute","relative_prefix")},
        frozen_teacher=True,actual_optimizer_updates=0,localization_validated=False),indent=2)+"\n")
if __name__=="__main__":main()
