import torch
from types import SimpleNamespace
from src.data.temporal_team import UNION, WINDOWS, temporal_windows, pool_context
from src.models.temporal_team_language import scaled_groups,TemporalTeamProjector
from src.models.activity_finetuning import load_trainable_encoder
from src.training.activity_v2_finetuning import configure
from src.training.activity_no_alignment import training_scaling


def test_windows_and_pooling_preserve_observed_order_and_gradients():
    x=torch.tensor(UNION,dtype=torch.float32).view(1,17,1,1).expand(1,17,11,2).clone().requires_grad_(True)
    windows=temporal_windows(x)
    assert windows.shape==(1,3,10,11,2)
    assert windows[0,:,:,0,0].tolist()==[list(w) for w in WINDOWS]
    context=windows.mean(2).repeat(1,1,1,48)
    groups=scaled_groups(pool_context(context).reshape(1,9,96))
    assert torch.equal(groups[:,0::3],groups[:,1::3])
    assert torch.equal(groups[:,0::3],groups[:,2::3])
    groups.sum().backward()
    assert torch.isfinite(x.grad).all() and (x.grad.norm(dim=-1)>0).all()


def test_four_trainability_combinations_and_encoder_gradient():
    torch.set_num_threads(2)
    encoder=load_trainable_encoder('outputs/checkpoints/encoders/movement-epoch-277-v1/encoder.pt')
    projector=TemporalTeamProjector(8,input_dim=96,hidden_dim=16)
    head=torch.nn.Linear(8,2)
    for names in (['head'],['projector','head'],['encoder','head'],['encoder','projector','head']):
        for model in (encoder,projector,head):model.zero_grad(set_to_none=True)
        active=configure(encoder,projector,head,names)
        x=torch.randn(2,17,11,2);w=temporal_windows(x)
        context=encoder(w.reshape(6,10,11,2))['context'].reshape(2,3,11,96)
        logits=head(projector(scaled_groups(pool_context(context).reshape(2,9,96))).mean(1))
        torch.nn.functional.cross_entropy(logits,torch.tensor([0,1])).backward()
        for name,model in [('encoder',encoder),('projector',projector),('head',head)]:
            if name in names:assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in model.parameters())
            else:assert all(p.grad is None and not p.requires_grad for p in model.parameters())


def test_training_scaling_fixed_independent_of_validation():
    train=torch.randn(565,2048);a,b=training_scaling(train)
    assert torch.allclose(a,train.mean(0),atol=1e-6)
    assert torch.allclose(b,train.std(0,unbiased=False),atol=1e-6)
