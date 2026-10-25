import unittest
from unittest.mock import patch
from collections import Counter
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM

from test_language_interface import ToyTokenizer
from src.models.single_object_language import assemble_single_prompt,collate_prompts,answer_nll
from src.models.relationship_language import IdentifiedObjectProjector,assemble_relationship_prompt
from src.data.alignment_single_object import single_object_records,joint_axis_records
from src.data.alignment_relationship import alignment_v1_records,relationship_specs
from src.data.alignment_balanced import measured_fact
from src.training.alignment_single_object import training_order


class RelationshipAlignmentTests(unittest.TestCase):
    def test_separate_vectors_mixed_padding_and_gradients(self):
        torch.set_num_threads(2)
        llm=Qwen3ForCausalLM(Qwen3Config(vocab_size=256,hidden_size=32,intermediate_size=64,
            num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=1024)).eval().requires_grad_(False)
        projector=IdentifiedObjectProjector(32,hidden_dim=16)
        pair=projector(torch.randn(1,2,96));pair.retain_grad()
        single=projector(torch.randn(1,1,96))
        b1=assemble_single_prompt(ToyTokenizer(),llm,single,'A1','Direction?','toward')
        b2=assemble_relationship_prompt(ToyTokenizer(),llm,pair,['A2','D4'],'Separation change?','closer')
        self.assertEqual(len(b2['object_vector_positions']),2)
        torch.testing.assert_close(b2['inputs_embeds'][:,b2['object_vector_positions']],pair,rtol=0,atol=0)
        self.assertTrue((b2['labels'][:,:b2['prefix_length']]==-100).all())
        batch=collate_prompts([b1,b2])
        out=llm(**batch,use_cache=False)
        sums,counts=answer_nll(out.logits,batch['labels'])
        torch.testing.assert_close(sums.sum()/counts.sum(),out.loss)
        for i,b in enumerate([b1,b2]):
            individual=llm(inputs_embeds=b['inputs_embeds'],attention_mask=b['attention_mask'],labels=b['labels'],use_cache=False)
            torch.testing.assert_close(sums[i]/counts[i],individual.loss)
        out.loss.backward()
        self.assertTrue((pair.grad.norm(dim=-1)>0).all())
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in projector.parameters()))
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in llm.parameters()))
        with self.assertRaises(ValueError):
            assemble_relationship_prompt(ToyTokenizer(),llm,pair,['D4','A2'],'Q?','closer')
        with self.assertRaises(ValueError):
            projector(torch.zeros(1,11,96))

    def test_pair_selection_replay_and_bijection(self):
        specs=relationship_specs()
        self.assertEqual(len(specs),25)
        self.assertEqual(len({tuple(s['objects']) for s in specs}),25)
        histories=[]
        for i in range(600):
            xy=[[[float(s*10),0.] for s in range(11)] for _ in range(10)]
            base=[-2.,2.,0.][i%3];mode=(i//3)%3
            for slot in range(11):
                xy[-1][slot][0]+=base+(0. if mode==0 else (-2. if slot<5 else 2.)*(1 if mode==1 else -1))
                xy[-1][slot][1]+=[-2.,2.,0.][(i//9)%3]
            histories.append({'sample_id':str(i),'game_id':'a','partition':'Training','input_xy':xy,'source':{}})
        x=single_object_records(histories,'Training',2)
        xy=joint_axis_records(histories,'Training',x,2)
        with patch('src.data.alignment_relationship.relationship_specs',return_value=specs[:1]):
            combined=alignment_v1_records(histories,'Training',xy,20)
        self.assertEqual(combined[:120],xy)
        self.assertEqual(len({r['sample_id'] for r in combined}),180)
        self.assertEqual(len({r['swap_index'] for r in combined}),180)
        self.assertEqual(Counter(r['kind'] for r in combined),{'x_direction':60,'y_direction':60,'separation':60})
        for i,r in enumerate(combined):
            self.assertEqual(r['scene_index'],i)
            donor=combined[r['swap_index']]
            self.assertEqual(r['question'],donor['question'])
            self.assertNotEqual(r['target'],donor['target'])
            self.assertEqual(measured_fact(r['input_xy'],r)[0],r['target'])
        order=training_order(combined,6,torch.Generator().manual_seed(42))
        self.assertEqual(sorted(order),list(range(180)))
        for start in range(0,180,6):
            self.assertEqual(Counter(combined[i]['kind'] for i in order[start:start+6]),{'x_direction':2,'y_direction':2,'separation':2})
        with self.assertRaises(ValueError):
            alignment_v1_records(histories,'Testing',xy,20)


if __name__=='__main__':
    unittest.main()
