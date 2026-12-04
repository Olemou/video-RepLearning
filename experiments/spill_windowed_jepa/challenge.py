#!/usr/bin/env python3
"""Small rendered-cue resolution and contrast-induction nuisance diagnostics.

No training, no user ROI, no real polarity or spill-region labels.
"""
import argparse,json,os,sys
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image,ImageDraw
from audit import load_case
from train import ROOT,EXP,BASE,SEED,write,dense_maps,overlay,SIGNS,digest

def changed_mask(base,after):
    return F.avg_pool2d((base!=after).any(1,keepdim=True).float(),16,16)[:,0]

def resize(x,shape):
    return (F.interpolate(x.float(),size=shape,mode="bilinear",align_corners=False,antialias=True)*255).round().clamp(0,255)/255

def circle_fields(b,h,w,seed,device,radius):
    g=torch.Generator(device=device).manual_seed(seed)
    # Sample independently of class or any real location. Inner margin
    # prevents clipping of the synthetic cue at image edge.
    c=torch.rand(b,2,generator=g,device=device)
    cx=radius+4+c[:,0]*(w-2*(radius+4))
    cy=radius+4+c[:,1]*(h-2*(radius+4))
    yy,xx=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing="ij")
    d=((xx[None]-cx[:,None,None])**2+(yy[None]-cy[:,None,None])**2).sqrt()/radius
    z=(1-d).clamp(0,1)
    # Soft compact smooth shape, no pasted hard RGB boundary.
    return (z.square()*(3-2*z))[:,None],cx,cy

def apply(base,delta,sign):
    headroom=torch.where(torch.tensor(sign,device=base.device)>0,1-base,base)*.98
    d=torch.minimum(delta,headroom)
    return base+sign*torch.where(d>=1/255,d,0.)

def metric(z0,z1,b,a):
    m=changed_mask(b,a).cpu()
    d=z1-z0;out=[]
    for j in range(len(m)):
        mask=m[j];delta=d[j]
        native=mask>0
        if not native.any():
            out.append(dict(support_cells=0,strict_inner_cells=0,any_overlap_hit=None,paired_support_mean=None,mass_in_actual_cells=None));continue
        peak=delta.max();hit=bool(peak>0 and (delta==peak).sum()==1 and native.flatten()[delta.argmax()])
        pos=delta.clamp_min(0)
        out.append(dict(support_cells=int(native.sum()),strict_inner_cells=int((mask>=.5).sum()),any_overlap_hit=hit,
                paired_support_mean=float((delta*mask).sum()/mask.sum()),
                mass_in_actual_cells=float(pos[native].sum()/pos.sum().clamp_min(1e-30)),
                actual_change_l1=float((a[j]-b[j]).abs().mean())))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not torch.cuda.is_available() or not os.environ.get("SLURM_JOB_ID"):raise RuntimeError("Allocated GPU required")
    torch.set_num_threads(4);dev=torch.device("cuda:0")
    model,settings,ref=load_case(a.run,dev)
    c=torch.load(EXP/"prepared/prepared.pt",map_location="cpu",weights_only=False,mmap=True)
    idx=[c["ids"].index(i) for i in settings["selection_ids"]]
    # same source frame indices and the same high-resolution cue before
    # deriving low-res by the exact deterministic resize/quantization.
    base=torch.stack([F.interpolate(c["rgb"][i][6:8].float(),size=(384,512),mode="bilinear",align_corners=False,antialias=True).round().clamp(0,255).mean(1)/255 for i in idx]).to(dev)
    low=resize(base,(192,256))
    clean_high=dense_maps(model,base);clean_low=dense_maps(model,low)
    a.output.mkdir(parents=True,exist_ok=False)
    data={}
    for radius in (4,8,16,32):
        cue,cx,cy=circle_fields(len(idx),384,512,SEED+4000+radius,dev,radius)
        data[str(radius)]={}
        fields2={}
        for s,sgn in enumerate((-1,1)):
            pos=apply(base,.16*cue,sgn);pos_low=resize(pos,(192,256))
            big=dense_maps(model,pos);small=dense_maps(model,pos_low)
            r={}
            for k in clean_high:
                bh=metric(clean_high[k][:,s],big[k][:,s],base,pos)
                bl=metric(clean_low[k][:,s],small[k][:,s],low,pos_low)
                r[k]=dict(high=bh,low=bl,high_overlap_hits=sum(x["any_overlap_hit"] is True for x in bh),
                           low_overlap_hits=sum(x["any_overlap_hit"] is True for x in bl),
                           high_supported=sum(x["support_cells"]>0 for x in bh),low_supported=sum(x["support_cells"]>0 for x in bl))
            data[str(radius)][SIGNS[s]]=r
            fields2[SIGNS[s]]=dict(high=big,low=small)
        torch.save(dict(cx=cx.cpu(),cy=cy.cpu(),fields=fields2),a.output/f"radius{radius}.pt")
    # Independent contrast-induction nuisance: two smooth lobes with the
    # opposite sign surrounding a geometrically unchanged central gap.
    # This falsifies assuming locally extreme contrast => same-sign liquid.
    g=torch.Generator(device=dev).manual_seed(81239)
    centers=torch.rand(len(idx),2,device=dev,generator=g)
    cx=45+centers[:,0]*(256-90);cy=40+centers[:,1]*(192-80)
    yy,xx=torch.meshgrid(torch.arange(192,device=dev),torch.arange(256,device=dev),indexing="ij")
    dx=xx[None]-cx[:,None,None];dy=yy[None]-cy[:,None,None]
    r1=torch.sqrt(((dx-21)/14)**2+(dy/25)**2)
    r2=torch.sqrt(((dx+21)/14)**2+(dy/25)**2)
    z=(1-torch.minimum(r1,r2)).clamp(0,1)
    lobe=z*z*(3-2*z)
    gap=(dx.abs()<=6)&(dy.abs()<=15)
    if (lobe[gap]!=0).any():raise RuntimeError("Gap not unchanged")
    gm=F.avg_pool2d(gap.float()[:,None],16,16)[:,0].cpu()
    nuisance={}
    for s,sgn in enumerate((-1,1)):
        # Test dark head against bright surrounding lobes and vice versa.
        mod=apply(low,.16*lobe[:,None],-sgn)
        if not torch.equal(mod.permute(0,2,3,1)[gap],low.permute(0,2,3,1)[gap]):
            raise RuntimeError("Changed central gap")
        scores=dense_maps(model,mod)
        n={}
        for k in scores:
            delta=scores[k][:,s]-clean_low[k][:,s]
            val=(delta*gm).flatten(1).sum(1)/gm.flatten(1).sum(1).clamp_min(1e-30)
            n[k]=dict(gap_mean_delta=val.tolist(),increased_count=int((val>0).sum()),source_count=len(idx))
        nuisance[SIGNS[s]]=n
    write(a.output/"results.json",dict(checkpoint_sha256=ref["sha256"],code_sha256=digest(Path(__file__)),source_ids=[c["ids"][i] for i in idx],
        small_cue_resolution=data,opposite_lobes_unchanged_gap=nuisance,
        scope="generated compact signed spot; same high-res cue resized and quantized; any native cell overlap not real localization",manual_annotations=0,real_liquid_localization_validated=False))
if __name__=="__main__":main()
