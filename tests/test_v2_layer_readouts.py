import unittest
import torch
from transformers import Qwen3Config,Qwen3Model
from src.evaluation.activity_v2_layer_readouts import readouts,game_folds


class LayerReadoutTests(unittest.TestCase):
    def test_layer_position_and_final_norm_match_explicit_block_outputs(self):
        torch.manual_seed(42)
        config=Qwen3Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=4,
            num_attention_heads=2,num_key_value_heads=1,head_dim=8,attention_dropout=0.)
        model=Qwen3Model(config).eval().requires_grad_(False)
        captures={}
        def capture(index):
            def hook(module,args,output):captures[index]=output[0] if isinstance(output,tuple) else output
            return hook
        hooks=[model.layers[i-1].register_forward_hook(capture(i)) for i in (2,3,4)]
        with torch.no_grad():
            out=model(input_ids=torch.tensor([[3,4,5],[6,7,8]]),output_hidden_states=True,use_cache=False)
            actual=readouts(model,out,[2,3,4])
            for index in (2,3,4):torch.testing.assert_close(actual[f'layer{index}'],model.norm(captures[index][:,-1]))
            self.assertTrue(torch.equal(actual['layer4'],out.last_hidden_state[:,-1]))
        for h in hooks:h.remove()
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in model.parameters()))

    def test_game_folds_never_use_unselected_or_held_game(self):
        rows=[{'game_id':g} for g in ['a','b','a','c','b','d','c','d']]
        ids=torch.tensor([0,2,3,4,7]);folds=game_folds(rows,ids)
        self.assertEqual(sorted(torch.cat([f[2] for f in folds]).tolist()),ids.tolist())
        for game,train,held in folds:
            self.assertEqual(set(train.tolist())|set(held.tolist()),set(ids.tolist()))
            self.assertFalse(set(train.tolist())&set(held.tolist()))
            self.assertTrue(all(rows[i]['game_id']!=game for i in train))
            self.assertTrue(all(rows[i]['game_id']==game for i in held))


if __name__=='__main__':unittest.main()
