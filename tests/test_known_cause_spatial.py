import torch
from audit_known_cause_spatial import plant_marker, support_for, map_stats


def test_marker_locality_and_exact_mean():
    g=torch.Generator().manual_seed(4)
    x=torch.randint(0,256,(3,3,256,256),dtype=torch.uint8,generator=g)
    for orientation in (0,1):
        r,c,mask=support_for(123)
        y=plant_marker(x,r,c,48,orientation)
        support=mask.repeat_interleave(16,0).repeat_interleave(16,1)
        assert torch.equal(x[...,~support],y[...,~support])
        assert not torch.equal(x,y)
        assert torch.equal(x.long().sum((-1,-2)),y.long().sum((-1,-2)))
        assert torch.equal(torch.where(support,x,y),x)


def test_patch_metric_only_content_and_no_false_empty_hit():
    _,_,mask=support_for(22)
    uniform=torch.ones(16,16)
    result=map_stats(uniform,mask)
    assert abs(result["concentration"]-16/192)<1e-7
    unique=mask.float(); r,c=mask.nonzero()[0]; unique[r,c]=2
    assert map_stats(unique,mask)["hit"]
    assert not map_stats(mask.float(),mask)["hit"]
    assert not map_stats(torch.zeros_like(uniform),mask)["hit"]
