"""Known intervention support tests; no real liquid annotation or training."""
import torch
import torch.nn.functional as F
import pytest

from experiments.spill_local_counterfactual.renderer import render_counterfactual, PATCH, MIN_CHANGED_PIXELS, MATERIAL_DELTA


def data(n=16, h=96, w=128, dtype=torch.float32):
    return .25 + .5 * torch.rand((n,2,h,w), generator=torch.Generator().manual_seed(13), dtype=dtype)


def render(x, seed=239, family='train'):
    return render_counterfactual(x, torch.Generator(device=x.device).manual_seed(seed), family=family)


@pytest.mark.parametrize('family',['train','heldout'])
def test_shapes_and_exact_changed_support(family):
    x=data(); original=x.clone()
    p,pm,n,nm,m=render(x,family=family)
    assert torch.equal(x,original)
    assert p.shape==n.shape==x.shape
    assert pm.shape==nm.shape==(len(x),x.shape[-2]//8,x.shape[-1]//8)
    for out,mask,stats in ((p,pm,m['positive']),(n,nm,m['nuisance'])):
        assert torch.isfinite(out).all() and out.min()>=0 and out.max()<=1
        changed=(out!=x).any(1)
        expected=F.avg_pool2d(changed[:,None].float(),PATCH,PATCH).squeeze(1)
        torch.testing.assert_close(mask,expected,rtol=0,atol=0)
        assert torch.all((mask>=0)&(mask<=1))
        assert torch.all(changed.sum((-2,-1))>=MIN_CHANGED_PIXELS)
        pixel_support=mask.repeat_interleave(8,-1).repeat_interleave(8,-2)>0
        assert torch.equal(out.masked_select(~pixel_support[:,None]),x.masked_select(~pixel_support[:,None]))
        delta=(out-x).abs(); assert delta[delta>0].min()>=MATERIAL_DELTA-1e-7
        assert not changed[:,0].any() and not changed[:,-1].any()
        assert not changed[:,:,0].any() and not changed[:,:,-1].any()
        assert torch.equal(stats['changed_pixels_union'],changed.sum((-2,-1)))
    assert (m['actual_polarity']<0).any() and (m['actual_polarity']>0).any()
    assert (m['evolves']).any() and (~m['evolves']).any()
    assert (m['common_changed_pixels']>0).all()


def test_determinism_and_global_rng_untouched():
    x=data(4); state=torch.random.get_rng_state().clone()
    g=torch.Generator().manual_seed(4)
    a=render_counterfactual(x,g); b=render_counterfactual(x,g)
    assert torch.equal(state,torch.random.get_rng_state())
    replay=torch.Generator(); replay.set_state(b[4]['generator_state_before'])
    c=render_counterfactual(x,replay)
    for j in range(4): torch.testing.assert_close(b[j],c[j],rtol=0,atol=0)
    assert not torch.equal(a[0],b[0])
    replay.set_state(a[4]['generator_state_before'])
    d=render_counterfactual(x,replay)
    for j in range(4): torch.testing.assert_close(a[j],d[j],rtol=0,atol=0)


def test_heldout_mechanism_and_nuisance_geometry_differ():
    x=torch.full((24,2,96,128),.5)
    a=render(x,seed=51,family='train'); b=render(x,seed=51,family='heldout')
    assert torch.equal(a[4]['recipe'],b[4]['recipe'])
    assert torch.equal(a[4]['center_xy'],b[4]['center_xy'])
    assert a[4]['family']!='heldout' and b[4]['family']=='heldout'
    assert not torch.equal(a[0],b[0]) and not torch.equal(a[1],b[1])
    assert not torch.equal(a[0],a[2]) and not torch.equal(a[1],a[3])
    assert len(a[4]['nuisance_kind'].unique())==3
    # Geometry/field mass differ, so exact contrast amplitude is deliberately
    # not forced. Actual support-local L1 and RMS should remain comparable.
    assert (a[4]['changed_pixel_l1_mismatch'].abs()<.06).all()
    assert (a[4]['changed_pixel_rms_mismatch'].abs()<.06).all()
    assert (a[4]['support_iou']>.20).all()


def test_static_and_evolving_two_frame_pairs_on_constant_base():
    x=torch.full((24,2,96,96),.5)
    p,pm,n,nm,m=render(x,seed=901)
    static=~m['evolves']
    assert static.any() and (~static).any()
    assert torch.equal(p[static,0],p[static,1])
    assert torch.equal(n[static,0],n[static,1])
    assert (p[~static,0]!=p[~static,1]).flatten(1).any(1).all()
    assert (m['positive']['actual_onset_l1'][static]==0).all()
    assert (m['positive']['actual_onset_rms'][~static]>0).all()


def test_saturation_fallback_and_signed_support():
    x=torch.zeros(24,2,64,64); x[12:]=1
    p,pm,n,nm,m=render(x,seed=10)
    assert (m['actual_polarity'][:12]==1).all()
    assert (m['actual_polarity'][12:]==-1).all()
    assert m['polarity_fallback'].any()
    for out in (p,n):
        assert out.min()>=0 and out.max()<=1
        assert ((out-x)*m['actual_polarity'][:,None,None,None]>=0).all()
        assert (out!=x).any(1).sum((-2,-1)).min()>=MIN_CHANGED_PIXELS


@pytest.mark.parametrize('shape',[(1,1,64,64),(1,2,63,64),(1,2,32,64)])
def test_reject_bad_input_shape(shape):
    with pytest.raises(ValueError):render(torch.zeros(shape))


def test_reject_bad_range_family_and_dtype():
    x=torch.zeros(2,2,64,64)
    for bad in (x+1.1,x-.1,x*float('nan'),x.long()):
        with pytest.raises(ValueError):render(bad)
    with pytest.raises(ValueError):render(x,family='not-a-family')


def test_forced_cold_signed_proxy_and_opposite_nuisances():
    x=torch.full((32,2,96,128),.5)
    p,pm,n,nm,m=render_counterfactual(x,torch.Generator().manual_seed(4),polarity_mode='cold')
    assert (m["actual_polarity"]==-1).all()
    assert (p<=x).all()
    opposite=m["opposite_polarity_nuisance"]
    assert opposite.any() and (~opposite).any()
    assert (n[opposite]>=x[opposite]).all()
    assert (n[~opposite]<=x[~opposite]).all()
    torch.testing.assert_close(p[opposite]-x[opposite], -(n[opposite]-x[opposite]),atol=1e-7,rtol=0)
    assert torch.equal(pm[opposite],nm[opposite])
