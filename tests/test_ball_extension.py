import unittest
from pathlib import Path
from collections import Counter
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from test_language_interface import ToyTokenizer
from src.data.alignment_ball_extension import extension_records
from src.models.ball_language import assemble_extension_prompt, assemble_ball_prompt
from src.models.single_object_language import assemble_single_prompt, collate_prompts
from src.models.relationship_language import IdentifiedObjectProjector, assemble_relationship_prompt
from src.training.alignment_single_object import training_order


class BallExtensionTests(unittest.TestCase):
    def model(self):
        torch.set_num_threads(2)
        return Qwen3ForCausalLM(Qwen3Config(vocab_size=256, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
            max_position_embeddings=2048)).eval().requires_grad_(False)

    def test_full_replay_and_all_once_balanced_batches(self):
        root = Path(__file__).resolve().parents[1]
        one, two = extension_records(root,1), extension_records(root,2)
        for part in one:
            self.assertEqual(two[part][:len(one[part])],one[part])
        for stage,d in ((1,one),(2,two)):
            rows=d['Training'];width=8 if stage==1 else 10
            order=training_order(rows,width,torch.Generator().manual_seed(42))
            self.assertEqual(sorted(order),list(range(len(rows))))
            for i in range(0,len(rows),width):
                self.assertEqual(set(Counter(rows[j]['kind'] for j in order[i:i+width]).values()),{2})

    def test_old_builders_are_exact_and_new_names_bind(self):
        llm=self.model();tok=ToyTokenizer();p=IdentifiedObjectProjector(32,hidden_dim=16)
        for row in ({'objects':[0],'question':'Q?'},{'objects':[0,5],'question':'Q?'}):
            z=p(torch.randn(1,len(row['objects']),96))
            actual=assemble_extension_prompt(tok,llm,z,row,'closer')
            expected=(assemble_single_prompt(tok,llm,z,'A1','Q?','closer') if len(row['objects'])==1 else
                assemble_relationship_prompt(tok,llm,z,['A1','D1'],'Q?','closer'))
            for k in ('inputs_embeds','labels','attention_mask'):
                self.assertTrue(torch.equal(actual[k],expected[k]))
        z=p(torch.randn(1,2,96));z.retain_grad()
        b=assemble_ball_prompt(tok,llm,z,['D3','Ball'],'Distance?','closer')
        self.assertTrue(torch.equal(b['inputs_embeds'][:,b['object_vector_positions']],z))
        self.assertTrue((b['labels'][:,:b['prefix_length']]==-100).all())
        llm(**collate_prompts([b]),use_cache=False).loss.backward()
        self.assertTrue((z.grad.norm(dim=-1)>0).all())
        self.assertTrue(all(x.grad is None for x in llm.parameters()))
        with self.assertRaises(ValueError):
            assemble_ball_prompt(tok,llm,z,['Ball','D3'],'Q?','closer')

    def test_microbatch_gradients_match_answer_token_objective(self):
        torch.manual_seed(42)
        llm=self.model();tok=ToyTokenizer();p=IdentifiedObjectProjector(32,hidden_dim=16)
        features=[torch.randn(1,1,96),torch.randn(1,2,96)]
        names=[['Ball'],['A1','Ball']];answers=['negative','unchanged']
        def make(i):return assemble_ball_prompt(tok,llm,p(features[i]),names[i],'Change?',answers[i])
        full=collate_prompts([make(0),make(1)])
        self.assertTrue((full['labels'][full['attention_mask']==0]==-100).all())
        llm(**full,use_cache=False).loss.backward()
        expected=[x.grad.clone() for x in p.parameters()]
        p.zero_grad(set_to_none=True)
        denom=sum(make(i)['answer_tokens'] for i in range(2))
        for i in range(2):
            b=make(i)
            (llm(**collate_prompts([b]),use_cache=False).loss*b['answer_tokens']/denom).backward()
        for x,g in zip(p.parameters(),expected):
            torch.testing.assert_close(x.grad,g,rtol=2e-4,atol=2e-7)

if __name__=='__main__':unittest.main()
