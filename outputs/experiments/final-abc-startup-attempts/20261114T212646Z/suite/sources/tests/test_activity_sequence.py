import unittest
import torch
from src.evaluation.activity_sequence import subset_indices,no_ball_geometry,player_pool
from src.evaluation.activity_sequence_report import ranking_auc

class SequenceTests(unittest.TestCase):
    def test_auc_rank_direction_and_ties(self):
        y=torch.tensor([0,0,1,1])
        perfect=torch.tensor([[0.,-2.],[0.,-1.],[0.,1.],[0.,2.]])
        self.assertEqual(ranking_auc(perfect,y),1.)
        self.assertEqual(ranking_auc(-perfect,y),0.)
        self.assertEqual(ranking_auc(torch.zeros(4,2),y),.5)
    def test_subsets_nested_stratified_and_reproducible(self):
        rows=[{'game_id':g,'kind':k} for g in ['g1','g2'] for k in ['picks','handoffs'] for _ in range(20)]
        a=subset_indices(rows,.1,42);b=subset_indices(rows,.25,42)
        self.assertEqual(len(a),8);self.assertEqual(len(b),20)
        self.assertTrue(set(a.tolist())<=set(b.tolist()))
        self.assertTrue(torch.equal(a,subset_indices(rows,.1,42)))
        self.assertFalse(torch.equal(a,subset_indices(rows,.1,7)))
        self.assertEqual({(rows[i]['game_id'],rows[i]['kind']) for i in a.tolist()}, {('g1','picks'),('g1','handoffs'),('g2','picks'),('g2','handoffs')})
    def test_no_ball_geometry_excludes_direct_ball_but_keeps_movement(self):
        x=torch.randn(3,10,11,2);a=no_ball_geometry(x);x[:,:,10]+=999
        torch.testing.assert_close(a,no_ball_geometry(x),atol=0,rtol=0)
        x[:,:,0]+=10;self.assertFalse(torch.equal(a,no_ball_geometry(x)))
    def test_same_team_sum_pool_does_not_depend_on_within_team_order(self):
        x=torch.randn(2,10,16);order=[4,3,2,1,0,9,8,7,6,5]
        torch.testing.assert_close(player_pool(x),player_pool(x[:,order]))

if __name__=='__main__':unittest.main()
