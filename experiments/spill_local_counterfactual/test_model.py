import torch
from model import LocalFeatures, LocalReadout,RAW_CHANNELS,loss_sums,counts_for_masks,reduce_sums,MAX_RADIUS

def test_shape_and_strict_distant_context():
    torch.manual_seed(4)
    f=LocalFeatures(torch.randn(32,3,2,16,16),(.229,.224,.225))
    x=torch.rand(1,2,192,256)
    y=x.clone();y[:,:,:24,:24]=1-y[:,:,:24,:24]
    for a,b,ch in zip(f(x),f(y),(RAW_CHANNELS,RAW_CHANNELS+32)):
        assert a.shape==b.shape==(1,ch,24,32)
        m=LocalReadout(ch)
        u,v=m(a),m(b)
        torch.testing.assert_close(u[:,12:,14:],v[:,12:,14:],atol=1e-6,rtol=0)
        assert (u-v).abs().max()>0
    assert MAX_RADIUS>=48

def test_grayscale_projection_has_zero_frame_dc_and_no_trainable_weights():
    f=LocalFeatures(torch.randn(8,3,2,16,16),(.229,.224,.225))
    assert not list(f.parameters())
    torch.testing.assert_close(f.kernel.mean((-1,-2)),torch.zeros(8,2),atol=1e-6,rtol=0)

def test_cold_base_has_no_absence_gradient_and_source_counts():
    base=torch.randn(4,3,4,requires_grad=True)
    pos=torch.randn(4,3,4,requires_grad=True);nu=torch.randn(4,3,4,requires_grad=True)
    pm=torch.zeros(4,3,4);pm[:,1,1]=1
    nm=pm.clone()
    labels=torch.tensor([0,0,1,1])
    sums,counts=loss_sums(base,pos,nu,pm,nm,labels)
    assert counts==counts_for_masks(pm,nm,labels)==dict(rank=4,specificity=4,clean_base=2,clean_nuisance=2)
    grad,=torch.autograd.grad(sums["clean_base"],base,retain_graph=True)
    assert grad[2:].count_nonzero()==0 and grad[:2].count_nonzero()>0
    grad,=torch.autograd.grad(sums["clean_nuisance"],nu,retain_graph=True)
    assert grad[2:].count_nonzero()==0
    total,_=reduce_sums(sums,counts);total.backward()
    assert pos.grad.count_nonzero()==4
    assert base.grad[2:,:,0].count_nonzero()==0

def test_chunk_source_normalization_is_exact():
    torch.manual_seed(8)
    b,p,n=[torch.randn(6,3,4) for _ in range(3)]
    pm=torch.rand(6,3,4);nm=torch.rand(6,3,4);y=torch.tensor([0,1,0,1,1,0])
    full,c=loss_sums(b,p,n,pm,nm,y)
    pieces=[loss_sums(b[i:j],p[i:j],n[i:j],pm[i:j],nm[i:j],y[i:j]) for i,j in [(0,2),(2,5),(5,6)]]
    for k in full:
        torch.testing.assert_close(full[k],sum(x[0][k] for x in pieces),atol=1e-6,rtol=0)
        assert c[k]==sum(x[1][k] for x in pieces)


def test_positive_anchor_resolves_unidentified_score_offset():
    # Same actual generated cells, no absolute real-cold labels.
    a=torch.zeros(2,3,3)
    b=a+1.5;n=a+.2
    pm=torch.ones_like(a);labels=torch.tensor([0,1])
    old,c=loss_sums(a,b,n,pm,pm,labels)
    shifted,_=loss_sums(a-10,b-10,n-10,pm,pm,labels)
    total,_=reduce_sums(old,c);new,_=reduce_sums(shifted,c)
    assert new<total
    torch.testing.assert_close(old["rank"],shifted["rank"],atol=1e-6,rtol=0)
    torch.testing.assert_close(old["specificity"],shifted["specificity"],atol=1e-6,rtol=0)
    s,c=loss_sums(a,b,n,pm,pm,labels,anchor_positive=True)
    t,d=loss_sums(a-10,b-10,n-10,pm,pm,labels,anchor_positive=True)
    assert c==d==counts_for_masks(pm,pm,labels,anchor_positive=True)
    assert reduce_sums(t,d)[0]>reduce_sums(s,c)[0]


def test_hard_clean_reweights_known_clean_cells_only():
    b=torch.tensor([[[3.,-4.],[-4.,-4.]],[[3.,-4.],[-4.,-4.]]],requires_grad=True)
    p=b.detach()+1;n=b.detach()
    mask=torch.ones_like(b);labels=torch.tensor([0,1])
    sums,c=loss_sums(b,p,n,mask,mask,labels,anchor_positive=True,hard_clean=True)
    assert c["clean_hard"]==1 and c==counts_for_masks(mask,mask,labels,anchor_positive=True,hard_clean=True)
    g,=torch.autograd.grad(sums["clean_hard"],b)
    assert g[0,0,0]>100*g[0,0,1]
    assert g[1].count_nonzero()==0
