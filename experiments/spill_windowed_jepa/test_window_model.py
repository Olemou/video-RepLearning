import torch
from model import tile_images,stitch,LocalHead,normalized_rgb,WINDOW
from loss import counts_for,loss_sums,reduce
def test_tile_roundtrip_and_native_index():
    x=torch.arange(2*3*192*256).reshape(2,3,192,256)
    t=tile_images(x)
    assert t.shape==(2,12,3,64,64)
    assert torch.equal(stitch(t),x)
    assert torch.equal(t[1,5],x[1,:,64:128,64:128])
def test_two_sign_independent_token_head():
    torch.manual_seed(1)
    head=LocalHead(8);x=torch.randn(3,16,8)
    z=x.clone();z[0,4]+=torch.randn(8)
    a=head(x);b=head(z)
    m=(a-b).abs().sum(1)>0
    assert int(m.sum())==1 and m[0,1,0]
def test_view_normalization():
    x=torch.ones(1,2,64,64)*.5
    rgb=normalized_rgb(x)
    assert rgb.shape==(1,3,2,64,64)
    torch.testing.assert_close(rgb[0,:,0,0,0],torch.tensor([(.5-.485)/.229,(.5-.456)/.224,(.5-.406)/.225]))
def test_clean_terms_never_apply_to_cold_and_both_signs():
    pred=torch.randn(4,6,2,4,4,requires_grad=True)
    mask=torch.rand(4,4,4,4);labels=torch.tensor([0,1,0,1])
    x,c=loss_sums(pred,mask,labels)
    assert c==counts_for(mask,labels)
    g,=torch.autograd.grad(x["dark_clean_base"]+x["bright_clean_nuisance"]+x["dark_hard"],pred,retain_graph=True)
    assert not g[labels==1].any()
    total,_=reduce(x,c);total.backward()
    assert pred.grad[labels==1,:,0].abs().sum()>0 and pred.grad[labels==1,:,1].abs().sum()>0
def test_fractional_support_and_chunk_count():
    p=torch.randn(6,6,2,4,4);m=torch.rand(6,4,4,4);l=torch.tensor([0,1,1,1,0,0])
    a,c=loss_sums(p,m,l)
    b,d=loss_sums(p[:2],m[:2],l[:2]);e,f=loss_sums(p[2:],m[2:],l[2:])
    for k in a:
        torch.testing.assert_close(a[k],b[k]+e[k],atol=1e-6,rtol=0);assert c[k]==d[k]+f[k]
