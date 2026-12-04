#!/usr/bin/env python3
"""Precision-specific gradient sanity test: different functions, same weights.
Not a replacement for the production BF16 score or a material localization test.
"""
import argparse,json,os,shutil,socket
from pathlib import Path
import torch
import torch.nn.functional as F
from audit import load_case
from train import write,tile_images,tile_masks,digest,SIGNS
from model import normalized_rgb
from vision_model.training.online_trajectory import explicit_prefix_forward


def target(m,x,s,w,dtype,explicit=False):
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=dtype=="bf16"):
        if explicit:
            _,a,z=explicit_prefix_forward(m.encoder,normalized_rgb(x))
        else:z=m.encoder(normalized_rgb(x));a=None
    return (m.heads["final"](z)[0,s]*w).sum(),z,a

def main():
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--output",type=Path,required=True);args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if not torch.cuda.is_available() or not os.environ.get("SLURM_JOB_ID"):raise RuntimeError("GPU allocation required")
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    dev=torch.device("cuda:0");m,s,ref=load_case(args.run,dev)
    args.output.mkdir();shutil.copyfile(__file__,args.output/"source.py")
    c=torch.load(args.run/"synthetic_variant0.pt",map_location="cpu",weights_only=True)
    names=[s["source_ids"][i] for i in c["ids"].tolist()]
    select=[j for prefix in ("clean","cold") for j in [i for i,n in enumerate(names) if n.startswith(prefix)][:2]]
    v=tile_images(c["variants"][select].flatten(0,1).to(dev)).reshape(len(select),5,12,2,64,64)
    masks=tile_masks(c["masks"][select].to(dev)).permute(0,2,1,3,4)
    records=[]
    for j,i in enumerate(select):
        for k in (0,1):
            chosen=int(masks[j,k].sum((-2,-1)).argmax());inner=masks[j,k,chosen]>=.5
            if not inner.any():continue
            x=v[j:j+1,1+k,chosen].detach();w=inner.float()/inner.sum();prec={};gr={}
            for dtype in ("bf16","fp32"):
                y=x.clone().requires_grad_();a,z,_=target(m,y,k,w,dtype)
                g,=torch.autograd.grad(a,y);gr[dtype]=g
                q=x.clone().requires_grad_();b,e,att=target(m,q,k,w,dtype,True)
                eg,=torch.autograd.grad(b,q)
                epsilons=(.5/255, .1/255,.01/255,.001/255)
                differences=[]
                direction=g.sign()
                with torch.no_grad():
                    for eps in epsilons:
                        plus=(x+eps*direction).clamp(0,1);minus=(x-eps*direction).clamp(0,1)
                        v1,_,_=target(m,plus,k,w,dtype);v0,_,_=target(m,minus,k,w,dtype)
                        fd=float(v1-v0);linear=float((g*(plus-minus)).sum())
                        differences.append(dict(eps=eps,actual=fd,linear=linear,relative_error=abs(fd-linear)/max(abs(linear),1e-30)))
                prec[dtype]=dict(score=float(a.detach()),explicit_score=float(b.detach()),max_token_error=float((z-e).detach().abs().max()),
                            input_grad_cos=float(F.cosine_similarity(g.flatten(),eg.flatten(),dim=0)),finite_difference=differences)
            records.append(dict(id=names[i],sign=SIGNS[k],tile=chosen,precision=prec,cross_precision_input_grad_cos=float(F.cosine_similarity(gr["bf16"].flatten(),gr["fp32"].flatten(),dim=0))))
    write(args.output/"results.json",dict(rows=records,checkpoint_sha256=ref["sha256"],code_sha256=digest(Path(__file__)),
          job=os.environ["SLURM_JOB_ID"],step=os.environ.get("SLURM_STEP_ID"),host=socket.gethostname(),gpu=torch.cuda.get_device_name(0),
          scope="fixed 4 selection bases, both rendered signs, separate numerical functions, TF32 disabled; not a localization acceptance test"))
if __name__=="__main__":main()
