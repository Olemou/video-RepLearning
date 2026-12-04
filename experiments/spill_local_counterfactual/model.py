"""Local finite-context descriptors from grayscale observed tubelets.

The raw path and independent frozen projection have no global image or
batch statistics. This is a local proxy score, not decoder or attention.
"""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

RADII=(4,12,24)
STRIDE=8
RAW_CHANNELS=12
# conservative support bound: local box radius24 + cell width8 + two 3x3 grid
# conv layers (16 pixels); projection bound smaller. 48px Chebyshev distance from cell center.
MAX_RADIUS=48


def box(x,r):
    return F.avg_pool2d(F.pad(F.avg_pool2d(F.pad(x,(r,r,0,0),mode="reflect"),
                    (1,2*r+1),stride=1),(0,0,r,r),mode="reflect"),
                    (2*r+1,1),stride=1)


def raw_features(x):
    if x.ndim!=4 or x.shape[1]!=2 or min(x.shape[-2:])<=24 or any(s%STRIDE for s in x.shape[-2:]):
        raise ValueError("Observed [B,2,H,W] grayscale pairs on 8px grid required")
    result=[]
    for r in RADII:
        moments=box(torch.cat((x,x.square()),1),r)
        mean,second=moments.chunk(2,1)
        std=(second-mean.square()).clamp_min((2/255)**2).sqrt()
        z=((x-mean)/std).clamp(-6,6)
        result.extend([z.mean(1,keepdim=True),z.abs().mean(1,keepdim=True),
                       z.square().mean(1,keepdim=True),(z[:,1:]-z[:,:1]).abs()])
    return F.avg_pool2d(torch.cat(result,1),STRIDE,STRIDE)


class LocalFeatures(nn.Module):
    """Raw contrast and optional checkpoint-derived local projection.

    Collapse canonical RGB/std normalization for replicated gray, then remove
    DC separately for each of the two input frames. The new independent
    overlap stride8 kernel is NOT the official encoder frontend; no blocks
    or hidden contextual features are used. Per-position channel norm is
    local; the only spatial averaging is bounded raw descriptor windows.
    """
    def __init__(self,project_weight,channel_std):
        super().__init__()
        if project_weight.ndim!=5 or tuple(project_weight.shape[1:])!=(3,2,16,16):
            raise ValueError("Need checkpoint 3x2x16x16 patch kernel")
        w=(project_weight.float()/torch.tensor(channel_std,dtype=torch.float32,device=project_weight.device)[None,:,None,None,None]).sum(1)
        w=w-w.mean((-2,-1),keepdim=True)
        self.register_buffer("kernel",w.contiguous())
    def forward(self,x):
        raw=raw_features(x)
        # Explicit 4px padding aligns kernel centers to the native 8px cells.
        patch=F.conv2d(F.pad(x,(4,4,4,4),mode="reflect"),self.kernel,stride=8)
        patch=F.layer_norm(patch.permute(0,2,3,1),(patch.shape[1],),eps=1e-5).permute(0,3,1,2)
        if patch.shape[-2:]!=raw.shape[-2:]:raise RuntimeError("Native grid mismatch")
        return raw,torch.cat((raw,patch),1)


class LocalReadout(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(channels,32,1),nn.GELU(),
            nn.Conv2d(32,32,3,padding=1,padding_mode="reflect"),nn.GELU(),
            nn.Conv2d(32,32,3,padding=1,padding_mode="reflect"),nn.GELU(),
            nn.Conv2d(32,1,1))
    def forward(self,x):
        return self.net(x).squeeze(1)


def source_means(values,mask):
    if values.shape!=mask.shape:raise ValueError("Shape mismatch")
    count=mask.flatten(1).sum(1)
    v=(values*mask).flatten(1).sum(1)/count.clamp_min(1)
    return v,count>0


def loss_sums(base,positive,nuisance,pm,nm,labels,*,anchor_positive=False,hard_clean=False):
    """Additive sums and valid source counts for exact chunk-independent loss."""
    inner=pm>=.5
    ni=nm>=.5
    rank,rv=source_means(F.softplus(1-(positive-base)),inner)
    specificity,sv=source_means(F.softplus(1-(positive-nuisance)),inner&ni)
    clean=labels==0
    absent=F.softplus(base).mean((-2,-1))
    no_nuis,nv=source_means(F.softplus(nuisance),ni)
    nv=nv&clean
    sums={"rank":rank[rv].sum(),"specificity":specificity[sv].sum(),
          "clean_base":absent[clean].sum(),"clean_nuisance":no_nuis[nv].sum()}
    counts={"rank":int(rv.sum()),"specificity":int(sv.sum()),
            "clean_base":int(clean.sum()),"clean_nuisance":int(nv.sum())}
    if anchor_positive:
        anchor,av=source_means(F.softplus(-positive),inner)
        sums["proxy_anchor"]=anchor[av].sum()
        counts["proxy_anchor"]=int(av.sum())
    if hard_clean:
        weight=base.detach().sigmoid().square()
        hard=(weight*F.softplus(base)).sum((-2,-1))/weight.sum((-2,-1)).clamp_min(1e-12)
        sums["clean_hard"]=hard[clean].sum()
        counts["clean_hard"]=int(clean.sum())
    return sums,counts


def counts_for_masks(pm,nm,labels,*,anchor_positive=False,hard_clean=False):
    i,n=pm>=.5,nm>=.5
    clean=labels==0
    counts={"rank":int(i.flatten(1).any(1).sum()),"specificity":int((i&n).flatten(1).any(1).sum()),
            "clean_base":int(clean.sum()),"clean_nuisance":int((n.flatten(1).any(1)&clean).sum())}
    if anchor_positive:counts["proxy_anchor"]=counts["rank"]
    if hard_clean:counts["clean_hard"]=counts["clean_base"]
    return counts


def reduce_sums(sums,counts):
    if not all(counts.values()):
        raise ValueError(f"Proxy loss support missing: {counts}")
    terms={k:sums[k]/counts[k] for k in sums}
    total=terms["rank"]+terms["specificity"]+.5*(terms["clean_base"]+terms["clean_nuisance"])
    if "proxy_anchor" in terms:total=total+terms["proxy_anchor"]
    if "clean_hard" in terms:total=total+terms["clean_hard"]
    return total,terms


def contrast_baseline(raw):
    """Fixed local contrast magnitude, averaged across scales; not liquid."""
    return raw[:,[1,5,9]].mean(1)
