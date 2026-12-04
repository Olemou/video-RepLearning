"""Source-balanced two-polarity known-generated-region loss, no real cold labels."""
import torch
import torch.nn.functional as F

SIGNS=("dark","bright")
TERM_NAMES=("rank","shape","opposite","anchor","clean_base","clean_random","clean_nuisance","hard")

def _weights(masks):
    d,b,dn,bn=masks.unbind(1)
    return ((d,torch.minimum(d,dn),torch.minimum(d,b),dn),
            (b,torch.minimum(b,bn),torch.minimum(b,d),bn))

def counts_for(masks,labels):
    clean=labels==0;result={}
    for name,(pos,common,opp,nu) in zip(SIGNS,_weights(masks)):
        good=lambda z:z.flatten(1).sum(1)>0
        for k,mask in (("rank",pos),("anchor",pos),("shape",common),("opposite",opp)):
            result[f"{name}_{k}"]=int(good(mask).sum())
        for k in ("clean_base","clean_random","hard"):result[f"{name}_{k}"]=int(clean.sum())
        result[f"{name}_clean_nuisance"]=int((good(nu)&clean).sum())
    return result

def _masked_sum(values,w,allowed=None):
    n=w.flatten(1).sum(1)
    valid=n>0
    if allowed is not None:valid=valid&allowed
    per=(values*w).flatten(1).sum(1)/n.clamp_min(1e-12)
    return per[valid].sum()

def _hard(score):
    w=score.detach().sigmoid().square()
    return (w*F.softplus(score)).flatten(1).sum(1)/w.flatten(1).sum(1).clamp_min(1e-12)

def loss_sums(scores,masks,labels):
    """[B,6variants,2signs,4,4]; variant last=independent clean window."""
    if scores.ndim!=5 or scores.shape[1:3]!=(6,2) or masks.shape!=(len(scores),4,*scores.shape[-2:]):
        raise ValueError("Score/support mismatch")
    clean=labels==0;sums={}
    for s,(name,(p,c,o,n)) in enumerate(zip(SIGNS,_weights(masks))):
        base=scores[:,0,s];pos=scores[:,1+s,s];other=scores[:,2-s,s]
        nu=scores[:,3+s,s];rnd=scores[:,5,s]
        parts=dict(rank=_masked_sum(F.softplus(1-(pos-base)),p),
            shape=_masked_sum(F.softplus(1-(pos-nu)),c),
            opposite=_masked_sum(F.softplus(1-(pos-other)),o),
            anchor=_masked_sum(F.softplus(-pos),p),
            clean_base=F.softplus(base).mean((-2,-1))[clean].sum(),
            clean_random=F.softplus(rnd).mean((-2,-1))[clean].sum(),
            clean_nuisance=_masked_sum(F.softplus(nu),n,clean),
            hard=(.5*(_hard(base)+_hard(rnd)))[clean].sum())
        sums.update({f"{name}_{key}":val for key,val in parts.items()})
    return sums,counts_for(masks,labels)

def reduce(sums,counts):
    if not all(counts.values()):raise ValueError("Global term support absent; do not fake target")
    parts={k:sums[k]/counts[k] for k in sums}
    total=0
    for s in SIGNS:
        total+=.5*(sum(parts[f"{s}_{k}"] for k in ("rank","shape","opposite","anchor","hard"))+
                    sum(parts[f"{s}_{k}"] for k in ("clean_base","clean_random","clean_nuisance"))/3)
    return total,parts
