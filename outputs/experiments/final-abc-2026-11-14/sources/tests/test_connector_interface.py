import unittest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from test_language_interface import ToyTokenizer
from src.evaluation.connector_interface import parse_final, summarize
from src.models.thinking_alignment import pair_prefix


class Tokenizer:
    eos_token_id=99
    def convert_tokens_to_ids(self,token):
        return 98
    def decode(self,ids,skip_special_tokens=True):
        return ''.join({1:'wrong reasoning',2:' A.',3:' B',4:' because',5:' C'}[i] for i in ids)


class InterfaceTests(unittest.TestCase):
    def test_new_interface_preserves_two_named_vectors(self):
        class RecordingTokenizer(ToyTokenizer):
            def apply_chat_template(self,messages,**kwargs):
                self.messages=messages
                self.thinking=kwargs['enable_thinking']
                return super().apply_chat_template(messages,**kwargs)
        tokenizer=RecordingTokenizer()
        model=Qwen3ForCausalLM(Qwen3Config(vocab_size=256,hidden_size=16,intermediate_size=32,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8)).eval().requires_grad_(False)
        projected=torch.stack([torch.ones(16),torch.full((16,),2.)])[None]
        prefix=pair_prefix(tokenizer,model,projected,['A3','D2'])
        torch.testing.assert_close(prefix['inputs_embeds'][:,prefix['object_vector_positions']],projected,atol=0,rtol=0)
        self.assertTrue(tokenizer.thinking)
        self.assertIn('A3: [[ATTACKER_MOVEMENT]]',tokenizer.messages[-1]['content'])
        self.assertIn('D2: [[DEFENDER_MOVEMENT]]',tokenizer.messages[-1]['content'])
        self.assertTrue((prefix['attention_mask']==1).all())
        with self.assertRaises(ValueError):
            pair_prefix(tokenizer,model,projected,['D2','A3'])

    def test_only_final_is_scored_and_padding_is_excluded(self):
        result=parse_final(Tokenizer(),[1,98,2,99,99])
        self.assertEqual(result['prediction'],'A')
        self.assertFalse(result['hit_token_cap'])
        self.assertEqual(result['generated_tokens'],4)
        self.assertNotIn('reasoning',result['generated'])

    def test_unfinished_thinking_cannot_count_as_answer(self):
        result=parse_final(Tokenizer(),[1,2])
        self.assertIsNone(result['prediction'])
        self.assertEqual(result['generated'],'')
        self.assertTrue(result['hit_token_cap'])

    def test_verbose_or_missing_final_is_unsuccessful(self):
        self.assertIsNone(parse_final(Tokenizer(),[98,3,4,99])['prediction'])
        self.assertIsNone(parse_final(Tokenizer(),[1,99])['prediction'])
        rows=[{**parse_final(Tokenizer(),tokens),'correct':False} for tokens in ([1,99],[1,98,3,4,99])]
        self.assertEqual(summarize(rows)['accuracy'],0)


if __name__=='__main__':
    unittest.main()
