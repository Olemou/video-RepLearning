"""Exact synthetic unchanged-cell context consistency tests."""
import pytest
import torch
import torch.nn.functional as F

from experiments.spill_windowed_jepa.invariance import context_invariance_sum, context_invariance_count


def test_exact_zero_occupancy_both_heads_and_four_variants():
    # Only four individually selected cells are untouched. Fractional
    # occupancies, even a single changed pixel, are excluded exactly.
    masks = torch.full((1,4,4,4), .25)
    for i in range(4): masks[0,i,i,0] = 0
    scores = torch.full((1,6,2,4,4), 100.)
    scores[:,0] = 1.
    for i in range(4):
        scores[0,i+1,0,i,0] = 1.+.2*(i+1)
        scores[0,i+1,1,i,0] = 1.-.4*(i+1)
    scores[:,5] = -10000.
    result,count = context_invariance_sum(scores,masks)
    diffs=torch.tensor([.2,.4,.4,.8,.6,1.2,.8,1.6])
    expected = F.smooth_l1_loss(diffs,torch.zeros_like(diffs))
    torch.testing.assert_close(result,expected,atol=1e-7,rtol=1e-6)
    assert count == context_invariance_count(masks) == 1


def test_base_and_both_heads_receive_gradient_only_from_unchanged_cells():
    masks = torch.ones((1,4,4,4))
    masks[0,:,0,0] = 0 # all four variants constrain base cell 0,0
    masks[0,0,1,2] = 0 # only dark variant constrains additional cell
    masks[0,1,2,1] = 1/256 # one changed native pixel: no invariance here
    scores = torch.full((1,6,2,4,4),2.)
    scores[:,0] = 0.
    scores.requires_grad_()
    loss,count = context_invariance_sum(scores,masks)
    loss.backward()
    assert count == 1
    grad = scores.grad
    assert grad[:,1:5,:,0,0].gt(0).all()
    assert grad[:,0,:,0,0].lt(0).all() # base is not detached
    assert grad[:,1,:,1,2].gt(0).all() and grad[:,0,:,1,2].lt(0).all()
    assert not grad[:,2:5,:,1,2].any()
    changed = masks != 0
    assert not grad[:,1:5].masked_select(changed[:,:,None]).any()
    assert not grad[:,5].any() # independent random control ignored
    assert not grad[:,0,:,3,3].any() # all variants changed at this coordinate
    # With all differences positive, equal/opposite base and variant sums.
    torch.testing.assert_close(grad[:,0],-grad[:,1:5].sum(1))


def test_chunk_counts_and_source_balanced_global_reduction():
    g = torch.Generator().manual_seed(239)
    scores = torch.randn((6,6,2,4,4),generator=g,dtype=torch.float64,requires_grad=True)
    masks = torch.ones((6,4,4,4),dtype=torch.float64)
    masks[0] = 0              #64 valid variant cells
    masks[1,:,0,0] = 0       #4 valid cells
    masks[2,0,3,3] = 0       #1 valid cell
    #source3 has no valid target
    masks[4,1:] = 0          #48 valid cells
    masks[5,1,2,3] = 0       #1 valid cell
    value,count = context_invariance_sum(scores,masks)
    assert count==context_invariance_count(masks)==5
    pieces=[context_invariance_sum(scores[start:end],masks[start:end])
            for start,end in ((0,2),(2,4),(4,6))]
    chunk_total=sum(s for s,c in pieces); chunk_count=sum(c for s,c in pieces)
    torch.testing.assert_close(value,chunk_total,atol=1e-12,rtol=1e-12)
    assert chunk_count==count
    singles=[context_invariance_sum(scores[i:i+1],masks[i:i+1])[0] for i in range(6)]
    torch.testing.assert_close(value,sum(singles),atol=1e-12,rtol=1e-12)
    grad_full,=torch.autograd.grad(value/count,scores,retain_graph=True)
    grad_chunk,=torch.autograd.grad(chunk_total/chunk_count,scores)
    torch.testing.assert_close(grad_full,grad_chunk,atol=1e-12,rtol=1e-12)


@pytest.mark.parametrize('batch_size',[0,2])
def test_abstain_when_no_unchanged_support(batch_size):
    scores=torch.randn(batch_size,6,2,4,4,requires_grad=True)
    masks=torch.ones(batch_size,4,4,4)
    value,count=context_invariance_sum(scores,masks)
    assert count == context_invariance_count(masks) == 0
    assert value.item()==0. and value.requires_grad
    value.backward()
    assert scores.grad is not None and not scores.grad.any()


def test_equal_same_window_logits_have_zero_loss_no_random_dependency():
    base=torch.randn(2,1,2,4,4)
    unchanged=base.expand(-1,5,-1,-1,-1)
    scores=torch.cat((unchanged,torch.full_like(base,float('nan'))),1).requires_grad_()
    masks=torch.zeros(2,4,4,4)
    value,n=context_invariance_sum(scores,masks)
    assert n==2 and value.item()==0.
    value.backward()
    assert scores.grad.abs().sum()==0.


def test_invalid_inputs_rejected():
    scores=torch.zeros(1,6,2,4,4)
    masks=torch.zeros(1,4,4,4)
    for bad in (masks+.01-1,masks+1.01,masks+float('nan'),masks[:,:,1:]):
        with pytest.raises(ValueError):context_invariance_count(bad)
        with pytest.raises(ValueError):context_invariance_sum(scores,bad)
    with pytest.raises(ValueError):context_invariance_sum(scores[:,:5],masks)
    with pytest.raises(ValueError):context_invariance_sum(scores.long(),masks)
