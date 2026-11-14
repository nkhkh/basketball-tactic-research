import tempfile
from pathlib import Path
import unittest
import torch
from torch import nn
from transformers import Qwen3Config,Qwen3ForCausalLM
from test_language_interface import ToyTokenizer
from src.models.movement import MovementModel
from src.models.frozen_encoder import FrozenMovementEncoder
from src.models.activity_finetuning import load_trainable_encoder,TrainableMovementEncoder,improved
from src.models.activity import PLAYER_NAMES,project_players
from src.models.relationship_language import IdentifiedObjectProjector
from src.evaluation.activity_readouts import named_prefix


class FineTuningTests(unittest.TestCase):
    def test_trainable_copy_matches_frozen_then_updates_without_source_mutation(self):
        torch.set_num_threads(2);torch.manual_seed(42)
        cfg={'lstm_hidden':8,'model_dim':96,'attention_heads':4,'transformer_layers':1,'dropout':.1}
        frozen=FrozenMovementEncoder(MovementModel(horizon=10,**cfg))
        initial={k:v.clone() for k,v in frozen.state_dict().items()}
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'encoder.pt'
            torch.save({'format':'frozen_movement_encoder_v1','metadata':{'config':{'horizon':10,'model':cfg}},'encoder_state':initial},path)
            model=load_trainable_encoder(path).eval();x=torch.randn(2,10,11,2)
            # Frozen/trainable execution paths can differ at float32 roundoff.
            with torch.no_grad():torch.testing.assert_close(model(x)['pooled'],frozen(x)['pooled'],atol=3e-6,rtol=1e-5)
            self.assertTrue(all(p.requires_grad for p in model.parameters()))
            model.train();self.assertTrue(model.transformer.training);self.assertFalse(frozen.transformer.training)
            head=nn.Linear(288,2);loss=nn.functional.cross_entropy(head(model(x)['pooled']),torch.tensor([0,1]));loss.backward()
            self.assertGreater(model.lstm.weight_ih_l0.grad.norm(),0)
            self.assertGreater(model.transformer.layers[0].linear1.weight.grad.norm(),0)
            torch.optim.SGD(model.parameters(),lr=.001).step()
            self.assertFalse(torch.equal(model.lstm.weight_ih_l0,initial['lstm.weight_ih_l0']))
            for k,v in frozen.state_dict().items():torch.testing.assert_close(v,initial[k],atol=0,rtol=0)
            self.assertFalse(any(name.startswith('heads') for name,_ in model.named_parameters()))

    def test_joint_gradients_reach_encoder_and_connector_through_frozen_qwen(self):
        torch.set_num_threads(2);torch.manual_seed(42)
        encoder=TrainableMovementEncoder(MovementModel(lstm_hidden=8,model_dim=96,attention_heads=4,transformer_layers=1))
        qwen=Qwen3ForCausalLM(Qwen3Config(vocab_size=256,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
            num_attention_heads=2,num_key_value_heads=1,head_dim=8,max_position_embeddings=2048)).eval().requires_grad_(False)
        projector=IdentifiedObjectProjector(16,hidden_dim=12);head=nn.Linear(16,2)
        context=encoder(torch.randn(2,10,11,2))['context']
        prefix,_=named_prefix(ToyTokenizer(),qwen,project_players(projector,context),PLAYER_NAMES,{'instruction':'Represent.','system':'Named players.'})
        hidden=qwen.model(**prefix,use_cache=False).last_hidden_state[:,-1]
        nn.functional.cross_entropy(head(hidden),torch.tensor([0,1])).backward()
        self.assertGreater(encoder.lstm.weight_ih_l0.grad.norm(),0)
        self.assertTrue(all(p.grad is not None and p.grad.norm()>0 for p in projector.parameters()))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in qwen.parameters()))

    def test_checkpoint_selection_uses_primary_then_tie_loss(self):
        a={'balanced_accuracy':.7,'weighted_cross_entropy':.5}
        self.assertTrue(improved(a,None))
        self.assertTrue(improved({'balanced_accuracy':.71,'weighted_cross_entropy':.8},a))
        self.assertFalse(improved({'balanced_accuracy':.69,'weighted_cross_entropy':.1},a))
        self.assertTrue(improved({'balanced_accuracy':.7,'weighted_cross_entropy':.4},a))

    @unittest.skipUnless(torch.backends.mps.is_available(),'Host GPU test')
    def test_mps_lstm_transformer_backward(self):
        encoder=TrainableMovementEncoder(MovementModel(lstm_hidden=8,model_dim=96,attention_heads=4,transformer_layers=1)).to('mps').train()
        head=nn.Linear(288,2).to('mps')
        loss=nn.functional.cross_entropy(head(encoder(torch.randn(4,10,11,2,device='mps'))['pooled']),torch.tensor([0,1,0,1],device='mps'))
        loss.backward()
        self.assertTrue(torch.isfinite(encoder.lstm.weight_ih_l0.grad).all())
        self.assertGreater(encoder.lstm.weight_ih_l0.grad.norm().item(),0)


if __name__=='__main__':unittest.main()
