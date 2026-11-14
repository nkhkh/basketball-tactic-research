import unittest
import torch
from src.training.activity_no_alignment import fresh_connector,training_scaling
from src.evaluation.activity_alignment_comparison import handoff_auc


class NoAlignmentControlTests(unittest.TestCase):
    def test_auc_known_rankings_and_ties(self):
        labels=torch.tensor([0,0,1,1])
        self.assertEqual(handoff_auc(labels,torch.tensor([0.,1.,2.,3.])),1.)
        self.assertEqual(handoff_auc(labels,torch.tensor([3.,2.,1.,0.])),0.)
        self.assertEqual(handoff_auc(labels,torch.zeros(4)),.5)

    def test_fresh_initialization_is_reproducible_and_preserves_callers_rng(self):
        torch.manual_seed(123);before=torch.get_rng_state().clone()
        a=fresh_connector(16,{'input_dim':96,'hidden_dim':8},42)
        self.assertTrue(torch.equal(torch.get_rng_state(),before))
        b=fresh_connector(16,{'input_dim':96,'hidden_dim':8},42)
        c=fresh_connector(16,{'input_dim':96,'hidden_dim':8},7)
        self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
        self.assertTrue(any(not torch.equal(v,c.state_dict()[k]) for k,v in a.state_dict().items()))

    def test_branch_scaling_uses_own_initial_features_with_safe_constant_dimension(self):
        mean,std=training_scaling(torch.tensor([[1.,100.],[3.,100.]]))
        torch.testing.assert_close(mean,torch.tensor([2.,100.]))
        torch.testing.assert_close(std,torch.tensor([1.,1.]))
        train=torch.tensor([[1.,100.],[3.,100.]])
        torch.testing.assert_close((train-mean)/std,torch.tensor([[-1.,0.],[1.,0.]]))


if __name__=='__main__':
    unittest.main()
