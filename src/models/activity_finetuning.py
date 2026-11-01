"""Explicit trainable encoder copies; original frozen loader remains unchanged."""
import torch
from torch import nn
from src.models.movement import MovementModel


class TrainableMovementEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.lstm=model.lstm
        self.role_projection=model.role_projection
        self.transformer=model.transformer
        self.register_buffer('role_one_hot',model.role_one_hot.detach().clone())

    def forward(self, positions):
        # Deliberately no no_grad decorator or frozen .train override.
        return MovementModel.encode(self,positions)


def load_trainable_encoder(path,device='cpu'):
    bundle=torch.load(path,map_location='cpu',weights_only=True)
    if bundle['format']!='frozen_movement_encoder_v1':raise ValueError('Expected original frozen encoder bundle')
    with torch.random.fork_rng(devices=[]):
        model=MovementModel(horizon=bundle['metadata']['config']['horizon'],**bundle['metadata']['config']['model'])
    encoder=TrainableMovementEncoder(model)
    encoder.load_state_dict(bundle['encoder_state'],strict=True)
    encoder.requires_grad_(True)
    return encoder.to(device)


def improved(candidate,best):
    if best is None:return True
    return (candidate['balanced_accuracy']>best['balanced_accuracy'] or
        (candidate['balanced_accuracy']==best['balanced_accuracy'] and candidate['weighted_cross_entropy']<best['weighted_cross_entropy']))
