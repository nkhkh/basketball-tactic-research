import unittest
import torch
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM
from test_language_interface import ToyTokenizer
from src.models.movement import MovementModel
from src.models.activity_finetuning import TrainableMovementEncoder
from src.models.activity import PLAYER_NAMES, project_players
from src.models.relationship_language import IdentifiedObjectProjector
from src.evaluation.activity_readouts import named_prefix

class FrozenMLPTests(unittest.TestCase):
    def test_encoder_updates_through_frozen_mlp_and_qwen(self):
        torch.set_num_threads(2);torch.manual_seed(42)
        encoder=TrainableMovementEncoder(MovementModel(lstm_hidden=8,model_dim=96,attention_heads=4,transformer_layers=1))
        qwen=Qwen3ForCausalLM(Qwen3Config(vocab_size=256,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
            num_attention_heads=2,num_key_value_heads=1,head_dim=8,max_position_embeddings=2048)).eval().requires_grad_(False)
        projector=IdentifiedObjectProjector(16,hidden_dim=12).eval().requires_grad_(False);head=nn.Linear(16,2)
        original={k:v.clone() for k,v in projector.state_dict().items()}
        before=encoder.lstm.weight_ih_l0.detach().clone()
        context=encoder(torch.randn(2,10,11,2))['context']
        prefix,_=named_prefix(ToyTokenizer(),qwen,project_players(projector,context),PLAYER_NAMES,{'instruction':'Represent.','system':'Named players.'})
        hidden=qwen.model(**prefix,use_cache=False).last_hidden_state[:,-1]
        nn.functional.cross_entropy(head(hidden),torch.tensor([0,1])).backward()
        self.assertGreater(encoder.lstm.weight_ih_l0.grad.norm(),0)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in projector.parameters()))
        torch.optim.SGD(list(encoder.parameters())+list(head.parameters()),lr=.01).step()
        self.assertFalse(torch.equal(before,encoder.lstm.weight_ih_l0))
        for k,v in projector.state_dict().items():self.assertTrue(torch.equal(v,original[k]))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in qwen.parameters()))


if __name__=="__main__":unittest.main()
