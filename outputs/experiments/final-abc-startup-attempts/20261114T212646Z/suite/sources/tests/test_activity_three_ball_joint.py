"""Check chronological readout selection, upstream gradient flow and policy parity."""
import json,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
from src.models.activity_three_ball import three_ball_features
from src.models.temporal_team_language import scaled_groups
from src.data.temporal_team import temporal_windows,pool_context


class FakeEncoder(nn.Module):
    def forward(self,x):return {'context':x.mean(1).mean(-1,keepdim=True).expand(-1,11,96)}


class FakeQwen(nn.Module):
    def forward(self,inputs_embeds,**kwargs):return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(1))


class ThreeBallJointChecks(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(59)

    def test_three_outputs_are_chronological_and_gradients_reach_inputs_projector(self):
        x=torch.randn(2,17,11,2,requires_grad=True);enc=FakeEncoder();projector=nn.Linear(96,2048);llm=SimpleNamespace(model=FakeQwen())
        def prefix(tokenizer,llm,projected,names,interface):
            self.assertEqual([names[i] for i in [2,5,8]],['Earlier Ball','Middle Ball','Later Ball'])
            return {'inputs_embeds':projected},list(range(9))
        with patch('src.models.activity_three_ball.named_prefix',side_effect=prefix):actual=three_ball_features(enc,projector,llm,None,x,{})
        w=temporal_windows(x);ctx=enc(w.reshape(6,10,11,2))['context'].reshape(2,3,11,96)
        projected=projector(scaled_groups(pool_context(ctx).reshape(2,9,96)))
        expected=projected.cumsum(1)[:,[2,5,8]].flatten(1)
        self.assertEqual(actual.shape,(2,6144));torch.testing.assert_close(actual,expected)
        actual.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all());self.assertTrue((x.grad.abs().sum((0,2,3))>0).all())
        self.assertGreater(float(projector.weight.grad.norm()),0.)

    def test_joint_policy_matches_reference_and_starts_are_original(self):
        root=Path(__file__).resolve().parents[1]
        old=json.loads((root/'configs/activity_nets_language_label_budget.json').read_text());new=json.loads((root/'configs/activity_three_ball_joint_label_budget.json').read_text())
        for key in ['seeds','fractions','batch_size','microbatch','max_epochs','patience','encoder_lr','projector_lr','head_lr','head_l2','clip_each_component','normalization','selection','encoder_path','encoder_sha256','alignment_path','alignment_sha256']:
            self.assertEqual(old[key],new[key],key)
        schedule=json.loads((root/'outputs/classification'/new['study_name']/'schedule.json').read_text())
        self.assertEqual(len(schedule),15);self.assertEqual({s['Training_count'] for s in schedule},{28,58,140,281,565})
        self.assertTrue(all(not s['activity_tuned_start'] for s in schedule))


if __name__=='__main__':unittest.main()
