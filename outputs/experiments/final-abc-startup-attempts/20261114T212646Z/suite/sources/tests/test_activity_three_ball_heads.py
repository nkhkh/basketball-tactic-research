"""Meaningful boundaries for the new frozen-readout classification driver."""
import copy,unittest
import torch
from torch import nn
from src.training.activity_three_ball_heads import feature_key,update
from src.training.activity_label_budget import head_penalty


class ThreeBallHeadsChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(37)
        self.cfg={'microbatch':4,'head_l2_all_linear_weights':.01,'gradient_clip_head':1.}

    def test_low_label_fits_always_use_original_features(self):
        for pct in [5,10,25,50,100]:
            for seed in [42,7,123]:
                for method in ['nets_style','previous_single','three_ball']:
                    self.assertEqual(feature_key({'scope':'alignment_only','pct':pct,'seed':seed,'method':method}),'original')
        self.assertEqual(feature_key({'scope':'activity_adapted','pct':100,'seed':123,'method':'three_ball'}),'ours_seed123')

    def test_microbatch_optimizer_update_matches_full_weighted_batch(self):
        a=nn.Linear(7,2);b=copy.deepcopy(a);x=torch.randn(7,7);y=torch.tensor([0,0,1,0,1,0,0]);w=7/(2*torch.bincount(y,minlength=2).float())
        oa=torch.optim.Adam(a.parameters(),lr=.001,foreach=False);ob=torch.optim.Adam(b.parameters(),lr=.001,foreach=False)
        update(a,oa,x,y,w,self.cfg)
        ob.zero_grad();loss=nn.functional.cross_entropy(b(x),y,weight=w)+head_penalty(b,.01);loss.backward();torch.nn.utils.clip_grad_norm_(b.parameters(),1.,foreach=False);ob.step()
        for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p,q,atol=1e-7,rtol=1e-6)

    def test_recovery_restores_adam_before_next_update(self):
        a=nn.Linear(7,2);oa=torch.optim.Adam(a.parameters(),lr=.001,foreach=False)
        x=torch.randn(8,7);y=torch.tensor([0,1,0,1,0,0,0,1]);w=8/(2*torch.bincount(y,minlength=2).float())
        update(a,oa,x,y,w,self.cfg);state=copy.deepcopy({'head':a.state_dict(),'opt':oa.state_dict()})
        b=nn.Linear(7,2);b.load_state_dict(state['head']);ob=torch.optim.Adam(b.parameters(),lr=.001,foreach=False);ob.load_state_dict(state['opt'])
        update(a,oa,x.flip(0),y.flip(0),w,self.cfg);update(b,ob,x.flip(0),y.flip(0),w,self.cfg)
        for p,q in zip(a.parameters(),b.parameters()):self.assertTrue(torch.equal(p,q))


if __name__=='__main__':unittest.main()
