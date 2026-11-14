import unittest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM

from test_language_interface import ToyTokenizer
from src.data.activity import select_events
from src.models.activity import group_prefix,project_players,qwen_representation
from src.models.relationship_language import IdentifiedObjectProjector
from src.training.activity import fit_classifier,predict


class ActivityTests(unittest.TestCase):
    def test_selection_excludes_ambiguity_and_uses_one_event_per_possession(self):
        def row(i,kind,poss,partition='Training',combined=False,opposite=False):
            return dict(window_id=i,event_id=str(i),start_frame=i,kind=kind,possession_id=poss,
                game_id='game',partition=partition,combined=combined,other_target_center_in_window=opposite)
        data={'windows':[row(5,'picks','p'),row(2,'handoffs','p'),row(1,'picks','bad',combined=True),
            row(0,'handoffs','bad',opposite=True),row(6,'picks','other'),row(9,'picks','test','Testing'),
            row(10,'handoffs','test2','Testing')]}
        selected,count=select_events(data,'Training')
        self.assertEqual([r['window_id'] for r in selected],[2,6])
        self.assertEqual(count['candidates'],5)
        selected,_=select_events(data,'Testing')
        self.assertEqual({r['window_id'] for r in selected},{9,10})

    def test_group_tokens_and_last_hidden_readout(self):
        torch.set_num_threads(2);torch.manual_seed(17)
        class Recorder(ToyTokenizer):
            def apply_chat_template(self,messages,**kwargs):
                self.messages=messages;self.thinking=kwargs['enable_thinking']
                return super().apply_chat_template(messages,**kwargs)
        tokenizer=Recorder()
        model=Qwen3ForCausalLM(Qwen3Config(vocab_size=256,hidden_size=16,intermediate_size=32,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8,max_position_embeddings=2048)).eval().requires_grad_(False)
        vectors=torch.randn(2,10,16)
        hidden,prefix=qwen_representation(tokenizer,model,vectors,'Represent the activity.','Named vectors.')
        self.assertFalse(tokenizer.thinking)
        self.assertEqual(len(prefix['object_vector_positions']),10)
        torch.testing.assert_close(prefix['inputs_embeds'][:,prefix['object_vector_positions']],vectors,atol=0,rtol=0)
        full=model(inputs_embeds=prefix['inputs_embeds'],attention_mask=prefix['attention_mask'],
            output_hidden_states=True,use_cache=False).hidden_states[-1][:,-1]
        torch.testing.assert_close(hidden,full)
        changed=vectors.clone();changed[:,9]=-changed[:,9]
        other,_=qwen_representation(tokenizer,model,changed,'Represent the activity.','Named vectors.')
        self.assertGreater((other-hidden).abs().max().item(),1e-8)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertNotIn('handoff',prefix['text_prompt'])
        with self.assertRaises(ValueError):
            group_prefix(tokenizer,model,vectors[:,:9],'Represent.','Named.')

    def test_ten_players_reuse_saved_mlp_computation(self):
        projector=IdentifiedObjectProjector(16,hidden_dim=8)
        context=torch.randn(3,11,96)
        actual=project_players(projector,context)
        torch.testing.assert_close(actual,projector.layers(context[:,:10]))

    def test_head_converges_and_standardization_uses_training_only(self):
        x=torch.tensor([[-3.,7.],[-2.,7.],[-1.,7.],[1.,7.],[2.,7.],[3.,7.]])
        y=torch.tensor([0,0,0,1,1,1])
        cfg={'learning_rate':1.,'max_iterations':100,'tolerance_grad':1e-7,
            'tolerance_change':1e-10,'line_search':'strong_wolfe','l2':.01}
        state,history=fit_classifier(x,y,cfg)
        self.assertTrue(torch.equal(predict(state,x).argmax(1),y))
        torch.testing.assert_close(state['mean'],x.double().mean(0))
        self.assertEqual(state['std'][1],1.)
        self.assertLess(history[-1]['max_abs_gradient'],1e-4)
        self.assertLess(history[-1]['training_objective'],history[0]['training_objective'])
        before={k:v.clone() for k,v in state.items()}
        predict(state,torch.full((2,2),10000.))
        for k in state:torch.testing.assert_close(state[k],before[k],atol=0,rtol=0)


if __name__=='__main__':
    unittest.main()
