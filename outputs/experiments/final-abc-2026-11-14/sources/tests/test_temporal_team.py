import copy
import json
from pathlib import Path
import unittest

import torch

from src.data.temporal_team import (UNION, WINDOWS, choose, make_qa,
                                    pool_context, temporal_windows)


class TemporalTeamTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(Path('configs/alignment_v2_temporal_team_preparation.json').read_text())

    def scene(self):
        xy = torch.zeros(17,11,2, dtype=torch.float64)
        xy[:,:,0] = -15
        xy[:,:5,1] = torch.arange(5, dtype=torch.float64)
        xy[:,5:10,1] = torch.arange(5, dtype=torch.float64)+4
        # Ball turns during the observed interval, producing different H10 trends.
        xy[:,10,0] = torch.tensor([-12-0.4*t if t<=24 else -21.6+0.9*(t-24) for t in UNION])
        return {'scene_id': 'synthetic', 'game_id': 'g', 'partition': 'Training', 'observed_xy': xy.tolist()}

    def test_exact_observation_membership(self):
        xy = torch.zeros(17,11,2)
        xy[:,:,0] = torch.tensor(UNION)[:,None]
        windows = temporal_windows(xy)
        self.assertEqual(windows.shape, (3,10,11,2))
        self.assertEqual(windows[:,:,0,0].tolist(), [list(w) for w in WINDOWS])
        self.assertEqual(len(set(UNION)),17)
        with self.assertRaises(ValueError):
            temporal_windows(torch.zeros(10,11,2))

    def test_pooling_preserves_groups_and_time(self):
        context = torch.arange(3*11*96,dtype=torch.float64).reshape(1,3,11,96)
        groups = pool_context(context)
        self.assertTrue(torch.equal(groups[:,:,0],context[:,:,:5].sum(2)))
        self.assertTrue(torch.equal(groups[:,:,1],context[:,:,5:10].sum(2)))
        self.assertTrue(torch.equal(groups[:,:,2],context[:,:,10]))
        perm = [4,0,2,1,3,9,5,8,6,7,10]
        self.assertTrue(torch.equal(groups,pool_context(context[:,:,perm])))
        self.assertFalse(torch.equal(groups,pool_context(context.flip(1))))

    def test_temporal_target_order_and_no_numeric_input(self):
        scene = self.scene(); qa = make_qa(scene,'ball_motion',self.cfg)
        self.assertIsNotNone(qa)
        self.assertEqual([c['window'] for c in qa['claims']],['Earlier','Earlier','Middle','Middle','Later','Later'])
        self.assertGreater(len(set(c['target'] for c in qa['claims'] if c['quantity']=='ball_x')),1)
        reverse = copy.deepcopy(scene); reverse['observed_xy'] = list(reversed(scene['observed_xy']))
        qr = make_qa(reverse,'ball_motion',self.cfg)
        self.assertNotEqual(qa['answer'],qr['answer'])
        self.assertFalse(qa['numeric_facts_in_embedding_input'])
        # A static endpoint change close to the boundary must not get a brittle label.
        xy = torch.tensor(scene['observed_xy'],dtype=torch.float64)
        xy[:,:,0] = -15 + torch.tensor(UNION,dtype=torch.float64)[:,None]*(0.5/27)
        scene['observed_xy'] = xy.tolist()
        self.assertIsNone(make_qa(scene,'offense_x',self.cfg))

    def test_allocation_does_not_reuse_sources(self):
        values = [{'scene_id':str(i),'pattern':str(i%3),'game_id':str(i%2)} for i in range(30)]
        used = set(); a=choose(values,12,used,'a');b=choose(values,12,used,'b')
        self.assertFalse({q['scene_id'] for q in a}&{q['scene_id'] for q in b})
        with self.assertRaises(ValueError):choose(values,12,used,'c')


if __name__=='__main__':unittest.main()
