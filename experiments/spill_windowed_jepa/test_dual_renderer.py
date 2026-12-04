"""Synthetic-only intervention contract tests; no classifier or real masks."""
import pytest
import torch
import torch.nn.functional as F

from experiments.spill_windowed_jepa.dual_renderer import (
    render_dual, PATCH, MATERIAL_DELTA, MASK_ORDER, VARIANT_ORDER,
    RENDERER_SOURCE_SHA256,
)


def batch(n=12,h=96,w=128,dtype=torch.float32):
    return .25+.5*torch.rand((n,2,h,w),generator=torch.Generator().manual_seed(13),dtype=dtype)


def render(x,seed=239,family='train'):
    return render_dual(x,torch.Generator(device=x.device).manual_seed(seed),family)


@pytest.mark.parametrize('family',['train','heldout'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_exact_native_geometry_and_polarity(family,dtype):
    x=batch(dtype=dtype); original=x.clone()
    variants,masks,meta=render(x,family=family)
    assert torch.equal(x,original) and torch.equal(variants[:,0],original)
    assert variants.shape==(len(x),5,2,*x.shape[-2:]) and variants.dtype==dtype
    assert masks.shape==(len(x),4,x.shape[-2]//16,x.shape[-1]//16)
    assert meta['variant_order']==VARIANT_ORDER and meta['mask_order']==MASK_ORDER
    assert meta['renderer_source_sha256']==RENDERER_SOURCE_SHA256
    assert not meta['sign_fallback']
    assert variants.min()>=0 and variants.max()<=1
    delta=variants[:,1:]-x[:,None]
    signs=torch.tensor([-1,1,-1,1],dtype=dtype)[None,:,None,None,None]
    assert (delta*signs>=0).all()
    assert delta[delta!=0].abs().min()>=MATERIAL_DELTA-1e-7
    actual=(delta!=0).any(2)
    expected=F.avg_pool2d(actual.to(dtype),PATCH,PATCH)
    torch.testing.assert_close(masks,expected,rtol=0,atol=0)
    assert torch.equal(meta['changed_pixels_union'],actual.sum((-2,-1)))
    assert torch.equal(meta['inner_patch_count'],(masks>=.5).sum((-2,-1)))
    assert not actual[...,0,:].any() and not actual[...,-1,:].any()
    assert not actual[...,:,0].any() and not actual[...,:,-1].any()
    assert meta['support_valid'].all()


def test_matched_geometry_and_time_on_constant_midrange():
    x=torch.full((20,2,96,128),.5)
    v,m,a=render(x,seed=81)
    # With equal headroom, sign alone changes; same nuisance in both signs.
    torch.testing.assert_close(v[:,1]+v[:,2],2*x,rtol=0,atol=1e-7)
    torch.testing.assert_close(v[:,3]+v[:,4],2*x,rtol=0,atol=1e-7)
    torch.testing.assert_close(m[:,0],m[:,1],rtol=0,atol=0)
    torch.testing.assert_close(m[:,2],m[:,3],rtol=0,atol=0)
    assert not torch.equal(m[:,0],m[:,2])
    assert a['comparisons']['dark__bright']['support_iou'].eq(1).all()
    assert a['comparisons']['dark_nuisance__bright_nuisance']['support_iou'].eq(1).all()
    assert a['nuisance_kind'].unique().numel()==3
    assert a['headroom_limited_fraction'].eq(0).all()
    static=~a['evolves']
    assert static.any() and (~static).any()
    assert torch.equal(v[static,:,0],v[static,:,1])
    assert (v[~static,1,0]!=v[~static,1,1]).flatten(1).any(1).all()
    assert (v[~static,2,0]!=v[~static,2,1]).flatten(1).any(1).all()


def test_no_sign_flip_saturation_support_is_exposed():
    x=torch.zeros((4,2,96,96)); x[2:]=1
    v,m,a=render(x)
    # For fully saturated images, only feasible sign is actually changed.
    assert torch.equal(v[:2,1],x[:2]) and torch.equal(v[:2,3],x[:2])
    assert torch.equal(v[2:,2],x[2:]) and torch.equal(v[2:,4],x[2:])
    expected=torch.tensor([[False,True,False,True]]*2+[[True,False,True,False]]*2)
    assert torch.equal(a['support_valid'],expected)
    assert m[~expected].eq(0).all() and a['changed_pixels_union'][~expected].eq(0).all()
    assert a['headroom_limited_fraction'][~expected].eq(1).all()
    assert len(a['arms'])==4 and not a['sign_fallback']


def test_rng_replay_and_heldout_geometry():
    x=batch(n=3); g=torch.Generator().manual_seed(7); global_state=torch.random.get_rng_state().clone()
    a=render_dual(x,g); b=render_dual(x,g)
    assert torch.equal(global_state,torch.random.get_rng_state())
    replay=torch.Generator(); replay.set_state(b[2]['generator_state_before'])
    c=render_dual(x,replay)
    for i in (0,1):torch.testing.assert_close(b[i],c[i],rtol=0,atol=0)
    assert not torch.equal(a[0],b[0])
    replay.set_state(a[2]['generator_state_before'])
    held=render_dual(x,replay,'heldout')
    assert torch.equal(a[2]['recipe'],held[2]['recipe'])
    assert torch.equal(a[2]['center_xy'],held[2]['center_xy'])
    assert a[2]['family']=='train' and held[2]['family']=='heldout'
    assert not torch.equal(a[1][:,:2],held[1][:,:2])


@pytest.mark.parametrize('shape',[(1,1,64,64),(1,2,80,63),(1,2,32,64),(0,2,64,64)])
def test_bad_geometry_rejected(shape):
    with pytest.raises(ValueError):render(torch.zeros(shape))


def test_bad_input_dtype_range_family():
    x=torch.zeros((1,2,64,64))
    for bad in (x.astype(torch.int32) if hasattr(x,'astype') else x.int(),x+1.1,x-.1,x*float('nan')):
        with pytest.raises(ValueError):render(bad)
    with pytest.raises(ValueError):render(x,family='unknown')
