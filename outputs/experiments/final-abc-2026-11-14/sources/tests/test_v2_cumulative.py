import unittest
from pathlib import Path
import json
from collections import Counter
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from test_language_interface import ToyTokenizer
from src.data.alignment_v2_cumulative import all_v2_records,stage_records
from src.training.alignment_single_object import training_order
from src.models.alignment_generation import generate_prefixes
from src.models.relationship_language import IdentifiedObjectProjector
from src.models.ball_language import assemble_ball_prompt


class Tokenizer(ToyTokenizer):
    pad_token_id=2
    def decode(self,ids,skip_special_tokens=True):return ' '.join(str(int(v)) for v in ids if int(v) not in (0,1,2))


class V2CumulativeTests(unittest.TestCase):
    def test_exact_scope_replay_donors_and_balanced_full_epochs(self):
        root=Path(__file__).resolve().parents[1];all_rows=all_v2_records(root)
        previous=None
        for stage in range(1,6):
            r=stage_records(all_rows,stage)
            if previous:
                for p in r:self.assertEqual(r[p][:len(previous[p])],previous[p])
            width=4 if stage<3 else 2*stage
            order=training_order(r['Training'],width,torch.Generator().manual_seed(42))
            self.assertEqual(sorted(order),list(range(600*stage)))
            for start in range(0,len(order),width):
                self.assertEqual(set(Counter(r['Training'][i]['kind'] for i in order[start:start+width]).values()),{4 if stage==1 else 2})
            previous=r
        refs={3:'outputs/alignment/alignment-v1-relationships-2026-10-25/selection.json',
            4:'outputs/alignment/alignment-v1-ball-old-interface-2026-10-28/stage1/selection.json',
            5:'outputs/alignment/alignment-v1-ball-old-interface-2026-10-28/stage2/selection.json'}
        for stage,path in refs.items():self.assertEqual(stage_records(all_rows,stage),json.loads((root/path).read_text())['records'])

    def test_left_padding_generation_matches_individual(self):
        torch.set_num_threads(2);torch.manual_seed(42)
        model=Qwen3ForCausalLM(Qwen3Config(vocab_size=256,hidden_size=32,intermediate_size=64,num_hidden_layers=1,
            num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=2048,
            bos_token_id=0,eos_token_id=1,pad_token_id=2)).eval().requires_grad_(False)
        projector=IdentifiedObjectProjector(32,hidden_dim=16)
        with torch.no_grad():
            prompts=[assemble_ball_prompt(Tokenizer(),model,projector(torch.randn(1,n,96)),names,question,'unchanged')
                for n,names,question in [(1,['Ball'],'Short?'),(2,['D2','Ball'],'A longer distance question?'),(1,['Ball'],'Direction?')]]
            batch=generate_prefixes(model,Tokenizer(),prompts,max_new_tokens=4)
            single=[generate_prefixes(model,Tokenizer(),[b],max_new_tokens=4)[0] for b in prompts]
        self.assertEqual(batch,single)

if __name__=='__main__':unittest.main()
