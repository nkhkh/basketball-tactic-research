import unittest
import torch
from torch import nn
from transformers import Qwen3Config,Qwen3ForCausalLM
from test_language_interface import ToyTokenizer
from src.evaluation.activity_diagnostics import pca
from src.evaluation.activity_readouts import named_prefix
from src.models.activity import PLAYER_NAMES,group_prefix,project_players
from src.models.relationship_language import IdentifiedObjectProjector


class InvestigationTests(unittest.TestCase):
    def test_original_prefix_equal_and_task_gradient_reaches_only_copy(self):
        torch.set_num_threads(2);torch.manual_seed(42)
        model=Qwen3ForCausalLM(Qwen3Config(vocab_size=256,hidden_size=16,intermediate_size=32,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8,max_position_embeddings=2048)).eval().requires_grad_(False)
        projector=IdentifiedObjectProjector(16,hidden_dim=12)
        head=nn.Linear(16,2)
        context=torch.randn(2,11,96);projected=project_players(projector,context)
        cfg={'instruction':'Represent the scene.','system':'Named player vectors.'};tokenizer=ToyTokenizer()
        prefix,positions=named_prefix(tokenizer,model,projected,PLAYER_NAMES,cfg)
        old=group_prefix(tokenizer,model,projected,cfg['instruction'],cfg['system'])
        self.assertEqual(positions,old['object_vector_positions'])
        torch.testing.assert_close(prefix['inputs_embeds'],old['inputs_embeds'],atol=0,rtol=0)
        hidden=model.model(**prefix,use_cache=False).last_hidden_state[:,-1]
        loss=nn.functional.cross_entropy(head(hidden),torch.tensor([0,1]));loss.backward()
        self.assertTrue(all(p.grad is not None and p.grad.norm()>0 for p in projector.parameters()))
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.parameters()))
        order=[4,3,2,1,0,9,8,7,6,5]
        reverse,where=named_prefix(tokenizer,model,projected[:,order],[PLAYER_NAMES[i] for i in order],cfg)
        torch.testing.assert_close(reverse['inputs_embeds'][:,where],projected[:,order],atol=0,rtol=0)

    def test_pca_does_not_fit_other_partition(self):
        torch.manual_seed(7);train=torch.randn(30,9)
        a,_=pca(train,torch.zeros(5,9),4);b,_=pca(train,torch.full((5,9),10000.),4)
        torch.testing.assert_close(a,b,atol=0,rtol=0)
        torch.testing.assert_close(a.mean(0),torch.zeros(4),atol=1e-6,rtol=0)

    def test_microbatch_weighted_loss_matches_whole_batch_gradient(self):
        torch.manual_seed(7);logits=torch.randn(8,2,requires_grad=True)
        labels=torch.tensor([0,0,1,0,1,0,0,0]);weights=torch.tensor([.6,2.4])
        full=nn.functional.cross_entropy(logits,labels,weight=weights)
        expected=torch.autograd.grad(full,logits,retain_graph=True)[0]
        accumulated=sum(nn.functional.cross_entropy(logits[i:i+2],labels[i:i+2],weight=weights,reduction='sum')/weights[labels].sum() for i in range(0,8,2))
        actual=torch.autograd.grad(accumulated,logits)[0]
        torch.testing.assert_close(actual,expected,atol=1e-7,rtol=1e-6)


if __name__=='__main__':
    unittest.main()
