import torch
from types import SimpleNamespace
from src.models.temporal_team_language import scaled_groups, TemporalTeamProjector, assemble_description
from src.training.alignment_temporal_team import new_order


def test_balanced_once_per_epoch_same_arm_order():
    rows=[{'module':m} for m in ('G1','G2','G3') for _ in range(1000)]
    a=new_order(rows,1);b=new_order(rows,2)
    assert a==new_order(rows,1) and a!=b
    assert sorted(a)==list(range(3000))
    for start in range(0,3000,6):
        assert sorted(rows[i]['module'] for i in a[start:start+6])==['G1','G1','G2','G2','G3','G3']


def test_scaling_preserves_ball_and_cache_and_projection_shape():
    x=torch.randn(2,9,96);old=x.clone();y=scaled_groups(x)
    assert torch.equal(x,old)
    assert torch.equal(y[:,2::3],x[:,2::3])
    assert torch.allclose(y[:,0::3]*5,x[:,0::3])
    assert torch.allclose(y[:,1::3]*5,x[:,1::3])
    model=TemporalTeamProjector(2048,input_dim=96,hidden_dim=512)
    assert model(y).shape==(2,9,2048)


def test_prefix_masks_targets_and_all_nine_vectors_have_gradient():
    emb=torch.nn.Embedding(50,8);emb.requires_grad_(False)
    model=SimpleNamespace(config=SimpleNamespace(hidden_size=8),get_input_embeddings=lambda:emb)
    vectors=torch.randn(1,9,8,requires_grad=True)
    plan={'segments':[[1,2]]*10,'target':[3,4,5]}
    batch=assemble_description(model,vectors,plan)
    assert len(batch['object_vector_positions'])==9
    assert (batch['labels'][:,:batch['prefix_length']]==-100).all()
    assert batch['labels'][0,-3:].tolist()==[3,4,5]
    prefix=batch['inputs_embeds'][:,:batch['prefix_length']].clone()
    other=assemble_description(model,vectors,{**plan,'target':[7,8]})
    assert torch.equal(prefix,other['inputs_embeds'][:,:other['prefix_length']])
    batch['inputs_embeds'].sum().backward()
    assert (vectors.grad.norm(dim=-1)>0).all()
