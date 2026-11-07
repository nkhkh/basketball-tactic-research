"""Task-only control: fresh connector, trained frozen movement encoder/Qwen."""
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


def fresh_connector(hidden_size, projector_config, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return IdentifiedObjectProjector(hidden_size,**projector_config)


def training_scaling(initial_features):
    x=initial_features.double()
    mean=x.mean(0);std=x.std(0,unbiased=False)
    std=torch.where(std<1e-6,torch.ones_like(std),std)
    return mean.float(),std.float()


def run(root):
    torch.set_num_threads(8);started=time.perf_counter()
    protocol=json.loads((root/'configs/activity_no_alignment.json').read_text())
    cfg=json.loads((root/protocol['training_config']).read_text())
    config=json.loads((root/'configs/activity_v1.json').read_text())
    comparison=json.loads((root/protocol['comparison_report']).read_text())
    assert cfg==comparison['config']
    assert file_hash(root/protocol['comparison_artifact'])==comparison['artifact_sha256']
    aligned=torch.load(root/protocol['comparison_artifact'],map_location='cpu',weights_only=True)
    out=root/'outputs/classification'/protocol['run_name'];saved=root/'outputs/checkpoints/classification'/protocol['run_name']
    if out.exists() or saved.exists():raise FileExistsError('Preserve prior runs')
    out.mkdir(parents=True);saved.mkdir(parents=True)
    source=root/'outputs/checkpoints/classification/activity-v1-2026-10-25'
    source_classifier_hash=file_hash(source/'classifiers.pt');source_feature_hash=file_hash(source/'train_features.pt')
    source_report=json.loads((root/'outputs/classification/activity-v1-2026-10-25/training_results.json').read_text())
    assert source_classifier_hash==source_report['classifier_bundle_sha256'] and source_feature_hash==source_report['feature_bundle_sha256']
    data=torch.load(source/'train_features.pt',map_location='cpu',weights_only=True)
    assert set(data['features']['qwen_random_connector'])=={'Training','Validation'}
    manifest,paths,hashes,prepared=provenance(root,config)
    assert hashes==comparison['backbone_hashes']
    encoder=load_frozen_encoder(paths['encoder']);context={};rows={}
    for p in ('Training','Validation'):
        rows[p],_,x,_,_=load_partition(root,prepared,p,config['input_offsets'])
        assert rows[p]==data['selections'][p]
        with torch.no_grad():context[p]=torch.cat([encoder(b)['context'] for b in x.split(64)]).to('mps')
    del encoder
    tokenizer,llm,llm_cfg=load_frozen_language(root,'mps');versions=[p._version for p in llm.parameters()]
    projector=fresh_connector(llm.config.hidden_size,llm_cfg['projector'],protocol['connector_seed']).to('mps')
    initial_projector={k:v.detach().cpu().clone() for k,v in projector.state_dict().items()}
    source_weights=torch.load(paths['connector'],map_location='cpu',weights_only=True)['projector_state']
    assert all(not torch.equal(initial_projector[k],v) for k,v in source_weights.items())
    del source_weights
    head=nn.Linear(1024,2);head.load_state_dict(aligned['initial_head_state'],strict=True);head=head.to('mps')
    initial_head={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
    assert all(torch.equal(initial_head[k],v) for k,v in aligned['initial_head_state'].items())
    # Own initial Training feature statistics; no activity labels used to fit them.
    mean,std=training_scaling(data['features']['qwen_random_connector']['Training'])
    mean=mean.to('mps');std=std.to('mps')
    def representations(c):
        inputs,_=named_prefix(tokenizer,llm,project_players(projector,c),PLAYER_NAMES,config)
        return llm.model(**inputs,use_cache=False,return_dict=True).last_hidden_state[:,-1]
    with torch.no_grad():
        initial_features=representations(context['Training'][:8]).cpu()
        expected=data['features']['qwen_random_connector']['Training'][:8]
        torch.testing.assert_close(initial_features,expected,atol=2e-4,rtol=2e-4)
        initial_feature_difference=(initial_features-expected).abs().max().item()
    torch.save({'projector_state':initial_projector,'head_state':initial_head,'mean':mean.cpu(),'std':std.cpu(),
        'protocol':protocol,'training_config':cfg,'scope':'Random connector, random head before any activity updates'},saved/'initial.pt')
    labels={p:y.to('mps') for p,y in data['labels'].items()}
    weights=(len(data['labels']['Training'])/(2*torch.bincount(data['labels']['Training'],minlength=2).float())).to('mps')
    projector.train().requires_grad_(True);head.train()
    optimizer=torch.optim.Adam([{'params':projector.parameters(),'lr':cfg['connector_learning_rate']},
        {'params':head.parameters(),'lr':cfg['head_learning_rate']}],foreach=False)
    generator=torch.Generator().manual_seed(cfg['seed']);history=[];updates=0;first_gradient=None;batch_order=[]
    (out/'protocol.json').write_text(json.dumps({'protocol':protocol,'training_config':cfg,
        'comparison_report_sha256':file_hash(root/protocol['comparison_report']),'source_hashes':hashes},indent=2)+'\n')
    for epoch in range(1,cfg['epochs']+1):
        order=torch.randperm(len(labels['Training']),generator=generator);batch_order.append(order.tolist());epoch_loss=0.
        for start in range(0,len(order),cfg['batch_size']):
            indices=order[start:start+cfg['batch_size']].to('mps');denominator=weights[labels['Training'][indices]].sum()
            optimizer.zero_grad(set_to_none=True);loss_sum=0.
            for offset in range(0,len(indices),cfg['microbatch_size']):
                chosen=indices[offset:offset+cfg['microbatch_size']]
                hidden=representations(context['Training'][chosen]);logits=head((hidden-mean)/std)
                loss=nn.functional.cross_entropy(logits,labels['Training'][chosen],weight=weights,reduction='sum')/denominator
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite task loss')
                loss.backward();loss_sum+=float(loss.detach())
            penalty=cfg['head_l2']*head.weight.square().sum()/2;penalty.backward();loss_sum+=float(penalty.detach())
            norm=torch.nn.utils.clip_grad_norm_(projector.parameters(),cfg['gradient_clip'],foreach=False)
            head_norm=torch.nn.utils.clip_grad_norm_(head.parameters(),cfg['gradient_clip'],foreach=False)
            if not torch.isfinite(norm) or not torch.isfinite(head_norm):raise RuntimeError('Nonfinite gradient')
            if first_gradient is None:
                first_gradient={k:p.grad.norm().item() for k,p in projector.named_parameters()}
                assert all(v>0 for v in first_gradient.values())
            optimizer.step();updates+=1;epoch_loss+=loss_sum
            if updates%20==0:
                progress={'epoch':epoch,'updates':updates,'total_updates':568,'elapsed_seconds':time.perf_counter()-started}
                (out/'progress.json').write_text(json.dumps(progress,indent=2)+'\n');print(json.dumps(progress),flush=True)
        history.append({'epoch':epoch,'updates':updates,'online_mean_weighted_objective':epoch_loss/((len(order)+cfg['batch_size']-1)//cfg['batch_size'])})
        (out/'history.json').write_text(json.dumps(history,indent=2)+'\n')
    projector.eval();head.eval();results={};features={};predictions={}
    with torch.no_grad():
        for p,c in context.items():
            features[p]=torch.cat([representations(b).cpu() for b in c.split(8)])
            predictions[p]=head((features[p].to('mps')-mean)/std).argmax(1).cpu()
            results[p]=score(data['labels'][p],predictions[p])
            results[p]['by_game']={g:score(data['labels'][p][mask],predictions[p][mask]) for g in sorted({r['game_id'] for r in rows[p]})
                for mask in [torch.tensor([r['game_id']==g for r in rows[p]])]}
    assert versions==[p._version for p in llm.parameters()]
    assert all(not p.requires_grad and p.grad is None for p in llm.parameters())
    assert all(file_hash(p)==hashes[k] for k,p in paths.items())
    assert file_hash(source/'classifiers.pt')==source_classifier_hash and file_hash(source/'train_features.pt')==source_feature_hash
    changes={k:(v.detach().cpu()-initial_projector[k]).norm().item() for k,v in projector.state_dict().items()}
    assert all(v>0 for v in changes.values())
    torch.save({'projector_state':{k:v.detach().cpu() for k,v in projector.state_dict().items()},
        'head_state':{k:v.detach().cpu() for k,v in head.state_dict().items()},'mean':mean.cpu(),'std':std.cpu(),
        'features':features,'labels':data['labels'],'selections':rows,'predictions':predictions,'batch_orders':batch_order,
        'config':cfg,'protocol':protocol,'status':'Task-only diagnostic, no movement-language prealignment; requires trained movement encoder/frozen Qwen'},saved/'final.pt')
    # Compare paired scene predictions, not merely different class totals.
    paired={}
    for p in ('Training','Validation'):
        state=aligned['head_state'];h=(aligned['features'][p]-aligned['mean'])/aligned['std']
        aligned_pred=nn.functional.linear(h,state['weight'],state['bias']).argmax(1)
        truth=data['labels'][p];a_good=aligned_pred==truth;b_good=predictions[p]==truth
        paired[p]={'aligned_only_correct':int((a_good&~b_good).sum()),'unaligned_only_correct':int((~a_good&b_good).sum()),
            'both_correct':int((a_good&b_good).sum()),'both_wrong':int((~a_good&~b_good).sum())}
    report={'status':'no_alignment_task_control_complete','protocol':protocol,'training_config':cfg,'results':results,
        'aligned_task_reference':{p:comparison['results'][p]['task_adapted'] for p in ('Training','Validation')},
        'paired_outcomes':paired,'history':history,'updates':updates,'initial_random_feature_recompute_max_abs_difference':initial_feature_difference,
        'first_connector_gradient_norms':first_gradient,'connector_parameter_change_l2':changes,
        'original_models_and_reports_preserved':True,'movement_encoder_and_Qwen_frozen':True,'testing_accessed':False,
        'validation_used_for_updates_or_selection':False,'duration_seconds':time.perf_counter()-started,
        'comparison_report_sha256':file_hash(root/protocol['comparison_report']),
        'comparison_artifact_sha256':file_hash(root/protocol['comparison_artifact']),
        'initial_artifact_sha256':file_hash(saved/'initial.pt'),'final_artifact_sha256':file_hash(saved/'final.pt'),
        'backbone_hashes':hashes,'source_feature_sha256':source_feature_hash,
        'source_sha256':{p:file_hash(root/p) for p in ('src/training/activity_no_alignment.py','configs/activity_no_alignment.json','configs/activity_task_diagnostic.json','src/evaluation/activity_readouts.py')},
        'limits':'One connector seed, same565Training/184Validation and8fixedepochs, already-used Validation games. Same initial random head, activity optimizer/schedule and Training-only scaling rule; own numeric scaling because initial representations differ. Comparing a language-prealigned warm start with task-only learning, not an untrained movement encoder. No convergence, significance, final-model or Testing claim.'}
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'progress.json').write_text(json.dumps({'completed':True,'updates':updates,'testing_accessed':False},indent=2)+'\n')
    print(json.dumps({'completed':True,'results':results,'seconds':report['duration_seconds']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    if not parser.parse_args().run:raise SystemExit('Explicit --run required')
    run(Path(__file__).resolve().parents[2])
