"""Real frozen-1.7B projector gradient/memory preflight; zero optimizer steps."""
import argparse
import json
from pathlib import Path
import time
import torch
from src.data.alignment_ball_extension import extension_records
from src.data.alignment_text import NAMES
from src.data.movement_pairs import file_hash
from src.models.frozen_encoder import load_frozen_encoder
from src.models.language_v2 import load_frozen_v2_language
from src.models.relationship_language import IdentifiedObjectProjector
from src.models.ball_language import assemble_extension_prompt
from src.models.single_object_language import collate_prompts
from src.models.alignment_answer_loss import answer_only_nll


def memory():
    torch.mps.synchronize()
    return {'current_allocated_bytes':torch.mps.current_allocated_memory(),
        'driver_allocated_bytes':torch.mps.driver_allocated_memory(),
        'recommended_max_bytes':torch.mps.recommended_max_memory()}


def run(root):
    out=root/'outputs/alignment/alignment-v2-qwen1.7b-gradient-preflight-2026-10-28'
    saved=root/'outputs/checkpoints/alignment/alignment-v2-qwen1.7b-gradient-preflight-2026-10-28'
    if out.exists() or saved.exists():raise FileExistsError('Preserve preflight')
    started=time.perf_counter();torch.set_num_threads(2)
    setup=json.loads((root/'outputs/llm_setup/qwen3-1.7b-2026-10-28/setup.json').read_text())
    for path,h in setup['original_hashes_unchanged'].items():assert file_hash(root/path)==h
    plan=json.loads((root/'configs/alignment_v2_training_plan.json').read_text())
    encoder_path=root/plan['movement_encoder']['path'];assert file_hash(encoder_path)==plan['movement_encoder']['sha256']
    rows=extension_records(root,2)['Training']
    selected=[next(r for r in rows if r['kind']=='x_direction'),next(r for r in rows if r['kind']=='player_ball')]
    encoder=load_frozen_encoder(encoder_path)
    full=encoder(torch.tensor([r['input_xy'] for r in selected],dtype=torch.float32))['context']
    tokenizer,llm,config=load_frozen_v2_language(root,'mps')
    versions=[p._version for p in llm.parameters()]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42);projector=IdentifiedObjectProjector(llm.config.hidden_size,**config['projector']).to('mps')
    initial={k:v.detach().cpu().clone() for k,v in projector.state_dict().items()}
    checks=[]
    for i,row in enumerate(selected):
        x=full[i:i+1,row['objects']].to('mps')
        before=memory()
        def make():
            projected=projector(x);projected.retain_grad()
            b=assemble_extension_prompt(tokenizer,llm,projected,row,row['target'])
            assert (b['labels'][:,:b['prefix_length']]==-100).all()
            assert b['labels'][0,-1].item()==tokenizer.eos_token_id
            assert torch.equal(b['inputs_embeds'][:,b['object_vector_positions']],projected)
            return projected,b,collate_prompts([b])
        projector.zero_grad(set_to_none=True)
        projected,b,batch=make()
        native_loss=None;native_grad=None
        if i==0:
            loss=llm(**batch,use_cache=False).loss
            native_loss=loss.item();loss.backward()
            native_grad={k:p.grad.detach().cpu().clone() for k,p in projector.named_parameters()}
            del loss,projected,b,batch
            projector.zero_grad(set_to_none=True);torch.mps.empty_cache()
            projected,b,batch=make()
        sums,counts=answer_only_nll(llm,batch);loss=sums.sum()/counts.sum()
        forward_memory=memory();loss.backward();backward_memory=memory()
        gradients={k:p.grad.norm().item() for k,p in projector.named_parameters()}
        assert all(torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in projector.parameters())
        assert (projected.grad.norm(dim=-1)>0).all()
        delta=None;grad_delta=None
        if native_loss is not None:
            delta=abs(native_loss-loss.item());assert delta<=1e-5
            grad_delta={k:(p.grad.detach().cpu()-native_grad[k]).abs().max().item() for k,p in projector.named_parameters()}
            for k,p in projector.named_parameters():torch.testing.assert_close(p.grad.cpu(),native_grad[k],rtol=3e-4,atol=2e-6)
        checks.append({'family':row['kind'],'sample_id':row['sample_id'],'objects':[NAMES[j] for j in row['objects']],
            'answer_tokens':int(counts.sum()),'loss':loss.item(),'native_loss_delta':delta,'native_gradient_max_abs_delta':grad_delta,
            'gradient_norms':gradients,'object_gradient_norms':projected.grad.norm(dim=-1).cpu().tolist(),
            'memory_before':before,'memory_after_forward':forward_memory,'memory_after_backward':backward_memory})
        del projected,b,batch,loss,sums,counts
        projector.zero_grad(set_to_none=True);torch.mps.empty_cache()
    assert all(torch.equal(v.detach().cpu(),initial[k]) for k,v in projector.state_dict().items())
    assert versions==[p._version for p in llm.parameters()]
    assert all(not p.requires_grad and p.grad is None for model in (llm,encoder) for p in model.parameters())
    for path,h in setup['original_hashes_unchanged'].items():assert file_hash(root/path)==h
    out.mkdir(parents=True);saved.mkdir(parents=True)
    torch.save({'projector_state':initial,'seed':42,'learned_weights_loaded':False,'optimizer_steps':0,
        'llm_revision':config['revision'],'output_dim':llm.config.hidden_size},saved/'fresh-initial.pt')
    result={'status':'passed','model_id':config['model_id'],'revision':config['revision'],'dtype':config['dtype'],
        'attention':config['attention_implementation'],'projector_shape':[96,512,2048],
        'projector_parameters':sum(p.numel() for p in projector.parameters()),'seed':42,'fresh_initialization':True,
        'learned_v1_weights_loaded':False,'optimizer_steps':0,'checks':checks,'backbones_frozen_unchanged':True,
        'original_sources_unchanged':True,'testing_accessed':False,'duration_seconds':time.perf_counter()-started,
        'limits':'Microbatch1,one/two vectors,actual frozen-LLM backward; sampled memory readings, not a continuous measured peak. No training or precision changes.'}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');a=p.parse_args()
    if not a.run:raise ValueError('Explicit --run required')
    run(Path(__file__).resolve().parents[2])
