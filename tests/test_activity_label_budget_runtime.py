import torch
from torch import nn
from src.training.activity_label_budget import head_penalty
from src.models.activity_label_budget import NetsTemporalClassifier


def test_weighted_microbatch_loss_matches_full_batch_for_unequal_class_tail():
    torch.manual_seed(4)
    model=nn.Linear(7,2)
    x=torch.randn(7,7);y=torch.tensor([0,0,0,0,0,1,1]);weights=torch.tensor([.7,1.75]);den=weights[y].sum()
    full=nn.functional.cross_entropy(model(x),y,weight=weights,reduction='sum')/den+head_penalty(model,.01)
    full.backward();reference={n:p.grad.clone() for n,p in model.named_parameters()};model.zero_grad(set_to_none=True)
    for start in range(0,7,4):
        (nn.functional.cross_entropy(model(x[start:start+4]),y[start:start+4],weight=weights,reduction='sum')/den).backward()
    head_penalty(model,.01).backward()
    for n,p in model.named_parameters():torch.testing.assert_close(p.grad,reference[n],atol=1e-6,rtol=1e-6)


def test_head_regularization_covers_both_nets_weight_layers_and_no_bias():
    head=NetsTemporalClassifier();penalty=head_penalty(head,.01);penalty.backward()
    for layer in head.modules():
        if isinstance(layer,nn.Linear):
            torch.testing.assert_close(layer.weight.grad,.01*layer.weight)
            assert layer.bias.grad is None
