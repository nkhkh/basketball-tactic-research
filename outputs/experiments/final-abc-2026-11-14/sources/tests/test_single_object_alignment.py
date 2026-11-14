import unittest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM

from test_language_interface import ToyTokenizer
from src.models.single_object_language import SingleObjectProjector,assemble_single_prompt,collate_prompts,answer_nll
from src.data.alignment_single_object import single_object_records
from src.training.alignment_single_object import run


class SingleObjectTests(unittest.TestCase):
    def test_one_vector_mask_padding_and_real_gradient(self):
        torch.set_num_threads(2)
        cfg=Qwen3Config(vocab_size=256,hidden_size=32,intermediate_size=64,num_hidden_layers=1,
                       num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=1024)
        llm=Qwen3ForCausalLM(cfg).eval().requires_grad_(False)
        projector=SingleObjectProjector(32,hidden_dim=16)
        projected=projector(torch.randn(2,1,96))
        projected.retain_grad()
        prompts=[assemble_single_prompt(ToyTokenizer(),llm,projected[i:i+1],name,'Net x direction?',answer)
                 for i,(name,answer) in enumerate([('A1','toward'),('D5','unchanged')])]
        for i,b in enumerate(prompts):
            self.assertEqual(len(b['object_vector_positions']),1)
            torch.testing.assert_close(b['inputs_embeds'][:,b['object_vector_positions']],projected[i:i+1])
            self.assertTrue((b['labels'][:,:b['prefix_length']]==-100).all())
        batch=collate_prompts(prompts)
        self.assertTrue((batch['labels'][batch['attention_mask']==0]==-100).all())
        output=llm(**batch,use_cache=False)
        sums,counts=answer_nll(output.logits,batch['labels'])
        torch.testing.assert_close(sums.sum()/counts.sum(),output.loss)
        for i,b in enumerate(prompts):
            individual=llm(inputs_embeds=b['inputs_embeds'],attention_mask=b['attention_mask'],labels=b['labels'],use_cache=False)
            torch.testing.assert_close(sums[i]/counts[i],individual.loss)
        output.loss.backward()
        self.assertTrue((projected.grad.norm(dim=-1)>0).all())
        self.assertTrue(all(p.grad is None for p in llm.parameters()))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in projector.parameters()))
        with self.assertRaises(ValueError):
            projector(torch.zeros(1,11,96))
        with self.assertRaises(ValueError):
            assemble_single_prompt(ToyTokenizer(),llm,projected[:1],'Ball','Q?','toward')

    def test_balanced_players_distinct_histories_and_bijective_swaps(self):
        histories=[]
        for g in ('a','b'):
            for i in range(120):
                xy=[[[float(s),0.] for s in range(11)] for _ in range(10)]
                for s in range(11):
                    xy[-1][s][0]+=[-2.,2.,0.][i%3]
                histories.append({'sample_id':f'{g}:{i}','game_id':g,'partition':'Training','input_xy':xy,'source':{}})
        rows=single_object_records(histories,'Training',2)
        self.assertEqual(len(rows),60)
        self.assertEqual(len({r['sample_id'] for r in rows}),60)
        self.assertEqual(len({r['swap_index'] for r in rows}),60)
        self.assertEqual(len({r['key'] for r in rows}),10)
        for r in rows:
            other=rows[r['swap_index']]
            self.assertEqual(r['key'],other['key'])
            self.assertNotEqual(r['target'],other['target'])
            self.assertLess(r['objects'][0],10)
        with self.assertRaises(ValueError):
            run('/nonexistent',False)


if __name__=='__main__':
    unittest.main()
