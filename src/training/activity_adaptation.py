"""Bounded matched diagnostic: task-adapt a copy of V1 versus a frozen connector."""
import argparse
import json
from pathlib import Path
import time
import torch
from torch import nn

from src.data.activity import load_partition
from src.data.movement_pairs import file_hash
from src.evaluation.activity_readouts import named_prefix
from src.evaluation.embedding_probe import score
from src.models.activity import PLAYER_NAMES,project_players
from src.models.frozen_encoder import load_frozen_encoder
from src.models.language import load_frozen_language
from src.models.relationship_language import IdentifiedObjectProjector
from src.training.activity import provenance


def run(root):
    torch.set_num_threads(8);started=time.perf_counter()
    cfg=json.loads((root/'configs/activity_task_diagnostic.json').read_text())
    config=json.loads((root/'configs/activity_v1.json').read_text())
    name='activity-v1-investigation-2026-10-25'
    out=root/'outputs/classification'/name;out.mkdir(exist_ok=True,parents=True)
    saved=root/'outputs/checkpoints/classification'/name;saved.mkdir(exist_ok=True,parents=True)
    if (out/'task_adaptation.json').exists() or (saved/'task_adaptation.pt').exists():raise FileExistsError('Preserve existing diagnostic')
    source=root/'outputs/checkpoints/classification/activity-v1-2026-10-25'
    source_classifier_hash=file_hash(source/'classifiers.pt')
    data=torch.load(source/'train_features.pt',map_location='cpu',weights_only=True)
    original=torch.load(source/'classifiers.pt',map_location='cpu',weights_only=True)['classifiers']['qwen_v1']['state']
    manifest,paths,hashes,prepared=provenance(root,config)
    encoder=load_frozen_encoder(paths['encoder']);context={};rows={}
    for p in ('Training','Validation'):
        rows[p],_,x,_,_=load_partition(root,prepared,p,config['input_offsets'])
        assert rows[p]==data['selections'][p]
        with torch.no_grad():context[p]=torch.cat([encoder(b)['context'] for b in x.split(64)]).to('mps')
    del encoder
    tokenizer,llm,llm_cfg=load_frozen_language(root,'mps');versions=[p._version for p in llm.parameters()]
    projector=IdentifiedObjectProjector(llm.config.hidden_size,**llm_cfg['projector']).to('mps')
    projector.load_state_dict(torch.load(paths['connector'],map_location='cpu',weights_only=True)['projector_state'])
    projector.train().requires_grad_(True)
    source_projector={k:v.detach().cpu().clone() for k,v in projector.state_dict().items()}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg['seed']);head=nn.Linear(1024,2)
        nn.init.normal_(head.weight,std=.01);nn.init.zeros_(head.bias)
    control=nn.Linear(1024,2);control.load_state_dict(head.state_dict())
    initial_head={k:v.detach().clone() for k,v in head.state_dict().items()}
    head=head.to('mps');control=control.to('mps')
    mean,std=original['mean'].float().to('mps'),original['std'].float().to('mps')
    labels={p:y.to('mps') for p,y in data['labels'].items()}
    fixed={p:(f.to('mps')-mean)/std for p,f in data['features']['qwen_v1'].items()}
    weights=(len(data['labels']['Training'])/(2*torch.bincount(data['labels']['Training'],minlength=2).float())).to('mps')
    adapt_optimizer=torch.optim.Adam([{'params':projector.parameters(),'lr':cfg['connector_learning_rate']},
        {'params':head.parameters(),'lr':cfg['head_learning_rate']}],foreach=False)
    control_optimizer=torch.optim.Adam(control.parameters(),lr=cfg['head_learning_rate'],foreach=False)
    generator=torch.Generator().manual_seed(cfg['seed']);history=[];updates=0;first_projector_gradient=None
    def representations(c):
        inputs,_=named_prefix(tokenizer,llm,project_players(projector,c),PLAYER_NAMES,config)
        return llm.model(**inputs,use_cache=False,return_dict=True).last_hidden_state[:,-1]
    for epoch in range(1,cfg['epochs']+1):
        order=torch.randperm(len(labels['Training']),generator=generator)
        epoch_loss=0.;control_loss=0.
        for start in range(0,len(order),cfg['batch_size']):
            indices=order[start:start+cfg['batch_size']].to('mps');y=labels['Training'][indices]
            denominator=weights[y].sum()
            control_optimizer.zero_grad(set_to_none=True)
            value=nn.functional.cross_entropy(control(fixed['Training'][indices]),y,weight=weights,reduction='sum')/denominator
            value=value+cfg['head_l2']*control.weight.square().sum()/2
            value.backward();torch.nn.utils.clip_grad_norm_(control.parameters(),cfg['gradient_clip'],foreach=False);control_optimizer.step()
            control_loss+=float(value.detach())
            adapt_optimizer.zero_grad(set_to_none=True);loss_sum=0.
            for offset in range(0,len(indices),cfg['microbatch_size']):
                chosen=indices[offset:offset+cfg['microbatch_size']]
                hidden=representations(context['Training'][chosen]);logits=head((hidden-mean)/std)
                loss=nn.functional.cross_entropy(logits,labels['Training'][chosen],weight=weights,reduction='sum')/denominator
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite task loss')
                loss.backward();loss_sum+=float(loss.detach())
            penalty=cfg['head_l2']*head.weight.square().sum()/2;penalty.backward();loss_sum+=float(penalty.detach())
            norm=torch.nn.utils.clip_grad_norm_(projector.parameters(),cfg['gradient_clip'],foreach=False)
            head_norm=torch.nn.utils.clip_grad_norm_(head.parameters(),cfg['gradient_clip'],foreach=False)
            if not torch.isfinite(norm) or not torch.isfinite(head_norm):raise RuntimeError('Nonfinite task gradient')
            if first_projector_gradient is None:
                first_projector_gradient={k:p.grad.norm().item() for k,p in projector.named_parameters()}
                assert all(v>0 for v in first_projector_gradient.values())
            adapt_optimizer.step();updates+=1;epoch_loss+=loss_sum
            if updates%20==0:
                progress={'phase':'task_adaptation','epoch':epoch,'updates':updates,'elapsed_seconds':time.perf_counter()-started}
                (out/'task_progress.json').write_text(json.dumps(progress,indent=2)+'\n');print(json.dumps(progress),flush=True)
        history.append({'epoch':epoch,'updates':updates,'online_mean_weighted_objective':epoch_loss/((len(order)+cfg['batch_size']-1)//cfg['batch_size']),
            'control_online_mean_weighted_objective':control_loss/((len(order)+cfg['batch_size']-1)//cfg['batch_size'])})
    projector.eval();head.eval();control.eval();results={};final_features={}
    with torch.no_grad():
        for p,c in context.items():
            hidden=torch.cat([representations(b).cpu() for b in c.split(8)]);final_features[p]=hidden
            predictions=head((hidden.to('mps')-mean)/std).argmax(1).cpu()
            control_prediction=control(fixed[p]).argmax(1).cpu()
            results[p]={'task_adapted':score(data['labels'][p],predictions),'matched_frozen_control':score(data['labels'][p],control_prediction)}
    assert versions==[p._version for p in llm.parameters()]
    assert all(not p.requires_grad and p.grad is None for p in llm.parameters())
    assert all(file_hash(path)==hashes[name] for name,path in paths.items())
    assert file_hash(source/'classifiers.pt')==source_classifier_hash
    changes={k:(v.detach().cpu()-source_projector[k]).norm().item() for k,v in projector.state_dict().items()}
    assert all(v>0 for v in changes.values())
    torch.save({'projector_state':{k:v.detach().cpu() for k,v in projector.state_dict().items()},
        'head_state':{k:v.detach().cpu() for k,v in head.state_dict().items()},
        'control_head_state':{k:v.detach().cpu() for k,v in control.state_dict().items()},
        'initial_head_state':initial_head,'features':final_features,'labels':data['labels'],'mean':mean.cpu(),'std':std.cpu(),
        'config':cfg,'status':'diagnostic task-adaptation copy, not replacement V1 or V2 alignment'},saved/'task_adaptation.pt')
    report={'config':cfg,'history':history,'results':results,'updates_per_branch':updates,'first_projector_gradient_norms':first_projector_gradient,
        'copied_projector_parameter_change_l2':changes,'original_v1_encoder_connector_classifier_unchanged':True,
        'LLM_and_movement_encoder_frozen_unchanged':True,'testing_accessed':False,'validation_used_for_updates_or_stopping':False,
        'duration_seconds':time.perf_counter()-started,'backbone_hashes':hashes,'source_classifier_sha256':source_classifier_hash,
        'artifact_sha256':file_hash(saved/'task_adaptation.pt'),'source_sha256':file_hash(Path(__file__)),
        'limits':'One seed, fixed8epochs; Training labels reused. Controlled fresh-head initialization/batches/headoptimizer/scaling; only adapted branch updates copied MLP. No claim of converged or faithful SensorLLM reproduction. No Validation during updates, final evaluation only. No Testing or larger model.'}
    (out/'task_adaptation.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'task_progress.json').write_text(json.dumps({'completed':True,'updates':updates},indent=2)+'\n')
    print(json.dumps({'completed':True,'results':results,'seconds':report['duration_seconds']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    if not parser.parse_args().run:raise SystemExit('Explicit --run required')
    run(Path(__file__).resolve().parents[2])
