import unittest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from test_language_interface import ToyTokenizer
from src.models.relationship_language import IdentifiedObjectProjector
from src.models.ball_language import assemble_ball_prompt
from src.models.single_object_language import collate_prompts
from src.models.alignment_answer_loss import answer_only_nll


class AnswerOnlyLossTests(unittest.TestCase):
    def test_native_loss_and_projector_gradients_match_with_padding(self):
        torch.set_num_threads(2);torch.manual_seed(42)
        model=Qwen3ForCausalLM(Qwen3Config(vocab_size=256,hidden_size=32,intermediate_size=64,
            num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
            max_position_embeddings=2048)).eval().requires_grad_(False)
        p=IdentifiedObjectProjector(32,hidden_dim=16);features=[torch.randn(1,1,96),torch.randn(1,2,96)]
        def batch():return collate_prompts([
            assemble_ball_prompt(ToyTokenizer(),model,p(features[0]),['Ball'],'Direction?','negative'),
            assemble_ball_prompt(ToyTokenizer(),model,p(features[1]),['A2','Ball'],'Distance?','unchanged')])
        b=batch();native=model(**b,use_cache=False).loss;native.backward()
        expected=[x.grad.clone() for x in p.parameters()];p.zero_grad(set_to_none=True)
        b=batch();sums,counts=answer_only_nll(model,b);loss=sums.sum()/counts.sum()
        torch.testing.assert_close(loss,native)
        self.assertTrue(torch.equal(counts,(b['labels']!=-100).sum(1)))
        loss.backward()
        for x,g in zip(p.parameters(),expected):torch.testing.assert_close(x.grad,g,rtol=2e-4,atol=2e-7)
        self.assertTrue(all(x.grad is None for x in model.parameters()))

if __name__=='__main__':unittest.main()
