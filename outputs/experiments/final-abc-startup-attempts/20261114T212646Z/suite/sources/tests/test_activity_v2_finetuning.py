import unittest
import torch
from torch import nn
from transformers import Qwen3Config,Qwen3ForCausalLM
from test_language_interface import ToyTokenizer
from src.models.movement import MovementModel
from src.models.activity_finetuning import TrainableMovementEncoder
from src.models.relationship_language import IdentifiedObjectProjector
from src.training.activity_v2_finetuning import configure,language_features,cpu_state


class V2FineTuningTests(unittest.TestCase):
    def test_each_requested_freezing_policy_keeps_gradient_path_and_frozen_weights(self):
        torch.set_num_threads(2)
        for names in [['head'],['projector','head'],['encoder','head'],['encoder','projector','head']]:
            with self.subTest(trainable=names):
                torch.manual_seed(42)
                encoder=TrainableMovementEncoder(MovementModel(lstm_hidden=8,model_dim=96,attention_heads=4,transformer_layers=1))
                projector=IdentifiedObjectProjector(16,input_dim=96,hidden_dim=12);head=nn.Linear(16,2)
                llm=Qwen3ForCausalLM(Qwen3Config(vocab_size=256,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                    num_attention_heads=2,num_key_value_heads=1,head_dim=8,max_position_embeddings=2048)).eval().requires_grad_(False)
                models={'encoder':encoder,'projector':projector,'head':head}
                original={name:cpu_state(model) for name,model in models.items()}
                active=configure(encoder,projector,head,names)
                value=language_features(encoder,projector,llm,ToyTokenizer(),torch.randn(2,10,11,2),{'instruction':'Represent.','system':'Named objects.'})
                nn.functional.cross_entropy(head(value),torch.tensor([0,1])).backward()
                for name,model in models.items():
                    if name in names:self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in model.parameters()))
                    else:self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.parameters()))
                self.assertTrue(all(p.grad is None and not p.requires_grad for p in llm.parameters()))
                torch.optim.SGD([p for model in active.values() for p in model.parameters()],lr=.001).step()
                for name,model in models.items():
                    if name not in names:self.assertTrue(all(torch.equal(v,original[name][k]) for k,v in cpu_state(model).items()))


if __name__=='__main__':unittest.main()
