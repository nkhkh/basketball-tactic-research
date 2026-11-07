"""Behavioral checks for input access, joint gradients, matched starts and recovery."""
import io,json,unittest
from pathlib import Path
import torch
from torch import nn
from src.models.activity_component_ablation import causal_prefix_readout,component_features
from src.models.temporal_team_language import TemporalTeamProjector
from src.training.activity_component_ablation import head_penalty

class FakeEncoder(nn.Module):
    def __init__(self):super().__init__();self.linear=nn.Linear(2,96)
    def forward(self,x):return {'context':self.linear(x.mean(1))}

class ComponentTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(42);torch.set_num_threads(2)
    def test_prefix_access_chronology_and_all9_gradients(self):
        x=torch.randn(2,9,2048,requires_grad=True);y=causal_prefix_readout(x);self.assertEqual(y.shape,(2,6144))
        torch.testing.assert_close(y,torch.cat([x[:,:3].mean(1),x[:,:6].mean(1),x.mean(1)],1))
        z=x.detach().clone();z[:,3:]+=100;torch.testing.assert_close(causal_prefix_readout(z)[:,:2048],y[:,:2048])
        z=x.detach().clone();z[:,6:]+=100;torch.testing.assert_close(causal_prefix_readout(z)[:,:4096],y[:,:4096])
        y.square().mean().backward();self.assertTrue((x.grad.norm(dim=(0,2))>0).all())
    def test_bypass_joint_gradients_no_qwen_access(self):
        encoder=FakeEncoder();projector=TemporalTeamProjector(2048,input_dim=96,hidden_dim=512);head=nn.Linear(6144,2)
        x=torch.randn(4,17,11,2,requires_grad=True)
        f=component_features('aligned_bypass',encoder,projector,None,None,x,{})
        loss=nn.functional.cross_entropy(head(f),torch.tensor([0,1,0,1]));loss.backward()
        for module in [encoder,projector,head]:
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in module.parameters()))
        self.assertTrue((x.grad.abs().sum((0,2,3))>0).all())
    def test_starts_and_inherited_policy(self):
        root=Path(__file__).resolve().parents[1];c=json.loads((root/'configs/activity_component_ablation.json').read_text());old=json.loads((root/'configs/activity_three_ball_joint_label_budget.json').read_text())
        for k in ['batch_size','microbatch','max_epochs','patience','encoder_lr','projector_lr','head_lr','head_l2','clip_each_component','selection','normalization','encoder_path','encoder_sha256','alignment_path','alignment_sha256','seeds','fractions']:self.assertEqual(c[k],old[k],k)
        torch.manual_seed(42);fresh=TemporalTeamProjector(2048,input_dim=96,hidden_dim=512)
        saved=torch.load(root/c['random_projector_path'],map_location='cpu',weights_only=True)['projector_state']
        self.assertTrue(all(torch.equal(v,saved[k]) for k,v in fresh.state_dict().items()))
    def test_weighted_accumulation_and_adam_resume(self):
        x=torch.randn(8,12);y=torch.tensor([0,0,1,0,1,0,0,1]);w=torch.tensor([.8,1.3])
        a=nn.Linear(12,2);b=nn.Linear(12,2);b.load_state_dict(a.state_dict())
        oa=torch.optim.Adam(a.parameters(),lr=.001,foreach=False);ob=torch.optim.Adam(b.parameters(),lr=.001,foreach=False)
        def step(model,opt,micro):
            opt.zero_grad()
            for start in range(0,8,micro):(nn.functional.cross_entropy(model(x[start:start+micro]),y[start:start+micro],weight=w,reduction='sum')/w[y].sum()).backward()
            head_penalty(model,.01).backward();opt.step()
        step(a,oa,8);step(b,ob,4)
        for pa,pb in zip(a.parameters(),b.parameters()):torch.testing.assert_close(pa,pb)
        buf=io.BytesIO();torch.save({'model':b.state_dict(),'optimizer':ob.state_dict(),'rng':torch.get_rng_state()},buf);buf.seek(0);st=torch.load(buf,weights_only=True)
        c=nn.Linear(12,2);oc=torch.optim.Adam(c.parameters(),lr=.001,foreach=False);c.load_state_dict(st['model']);oc.load_state_dict(st['optimizer']);torch.set_rng_state(st['rng'])
        step(b,ob,4);step(c,oc,4)
        for pb,pc in zip(b.parameters(),c.parameters()):self.assertTrue(torch.equal(pb,pc))
        self.assertTrue(all(int(s['step'])==2 for s in oc.state.values()))
if __name__=='__main__':unittest.main()
