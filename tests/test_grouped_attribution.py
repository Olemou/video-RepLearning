import torch
import torch.nn.functional as F
from attribute_grouped_trajectory import input_grid, map_geometry, margin_function
from audit_known_cause_local_probe import descriptors


def test_input_grid_uses_real_tubelets_and_identity_only():
    g=torch.zeros(1,2,12,3,256,256)
    g[0,1]=3
    g[0,0,4:6,:,32:48,16:32]=-4
    x=input_grid(g)
    assert x.shape==(6,16,16)
    assert x[2,2,1]==4 and x.count_nonzero()==1
    stats=map_geometry(x)
    assert stats["unique_peak_content_tyx"]==[2,0,1]
    assert stats["content_mass"]==4 and stats["padding_mass"]==0


def test_group_margin_preserves_view_and_query_gradient():
    class Model(torch.nn.Module):
        def forward(self, x, valid, times, detach_teacher):
            assert not detach_teacher
            return {"embedding":F.normalize((x * valid[...,None]).sum(1),dim=-1)}
    # Index 2 is selection, at position 1, not the first row of the full batch.
    rep=dict(train_indices=torch.tensor([1]),selection_indices=torch.tensor([0,2]),
             features=torch.randn(3,2,2,2),valid=torch.ones(3,2,dtype=torch.bool),
             timestamps=torch.zeros(3,2),prototypes=torch.eye(2))
    x=rep["features"][2:3].clone().requires_grad_()
    actual=margin_function(Model(),rep,2,torch.device("cpu"))(x)
    v=F.normalize(x[0,0].sum(0),dim=-1)
    torch.testing.assert_close(actual, (v[1]-v[0]).reshape(1))
    g,=torch.autograd.grad(actual.sum(),x)
    assert g[0,0].abs().sum()>0 and g[0,1].count_nonzero()==0


def test_descriptor_uses_only_local_neighbors_at_native_input():
    x=torch.zeros(1,1,16,16,8)
    y=x.clone();y[0,0,8,8,1]=2
    delta=(descriptors(y)-descriptors(x)).abs().sum(-1)>0
    assert delta.sum()==9 and delta[0,0,7:10,7:10].all()
