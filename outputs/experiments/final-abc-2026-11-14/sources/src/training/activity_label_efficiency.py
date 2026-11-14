"""Matched nested-label-subset V1-aligned versus fresh-MLP activity training."""
import argparse
import json
from pathlib import Path
import time
import torch
from torch import nn
from src.data.movement_pairs import file_hash
from src.evaluation.activity_sequence import subset_indices
from src.evaluation.activity_readouts import named_prefix
from src.evaluation.embedding_probe import score
from src.models.activity import PLAYER_NAMES,project_players
from src.models.language import load_frozen_language
from src.models.relationship_language import IdentifiedObjectProjector
from src.training.activity import fit_classifier,predict,provenance
from src.training.activity_no_alignment import training_scaling,fresh_connector


def run(root,allow_training=False):
    if not allow_training:raise ValueError('Explicit --train required')
    torch.set_num_threads(8);started=time.perf_counter()
    cfg=json.loads((root/'configs/activity_diagnosis_sequence.json').read_text())
    interface=json.loads((root/'configs/activity_v1.json').read_text())
    out=root/'outputs/classification'/cfg['run_name'];saved=root/'outputs/checkpoints/classification'/cfg['run_name']
    assert (out/'bottleneck.json').exists() and (out/'disagreements.json').exists(), 'Complete stages1/2 first'
    destination=out/'label_efficiency';checkpoints=saved/'label_efficiency'
    if destination.exists() or checkpoints.exists():raise FileExistsError('Preserve previous experiments')
    destination.mkdir();checkpoints.mkdir()
    data=torch.load(saved/'features.pt',weights_only=True,map_location='cpu')
    original=torch.load(root/'outputs/checkpoints/classification/activity-v1-2026-10-25/train_features.pt',weights_only=True,map_location='cpu')
    assert data['selections']==original['selections']
    _,paths,hashes,_=provenance(root,interface)
    assert hashes==data['source_backbone_hashes']
    reference_path=root/'outputs/checkpoints/classification/activity-v1-investigation-2026-10-25/task_adaptation.pt'
    aligned_reference=torch.load(reference_path,weights_only=True,map_location='cpu')
    original_weights=torch.load(paths['connector'],weights_only=True,map_location='cpu')['projector_state']
    context={p:c.to('mps') for p,c in data['context'].items()};labels=data['labels']
    tokenizer,llm,lcfg=load_frozen_language(root,'mps');versions=[p._version for p in llm.parameters()]
    protocol={'config':cfg,'interface':interface,'source_backbone_hashes':hashes,'feature_artifact_sha256':file_hash(saved/'features.pt'),
        'original_feature_artifact_sha256':file_hash(root/'outputs/checkpoints/classification/activity-v1-2026-10-25/train_features.pt'),
        'initial_head_source_sha256':file_hash(reference_path),
        'source_sha256':{p:file_hash(root/p) for p in ['src/training/activity_label_efficiency.py','src/evaluation/activity_sequence.py','configs/activity_diagnosis_sequence.json','src/evaluation/activity_readouts.py']},
        'scope':'Three label-subset seeds; model/head/shuffle initialization fixed42. Fractions vary unique labeled scenes and updates at fixed8epochs; not equal-update comparisons. Original movement encoder pretraining/QA alignment may use all unlabeled Training scenes. Activity updates restricted to declared indices. No Testing/V2/download.'}
    (destination/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    reports=[];baseline_reports=[]
    def status(**value):
        value['elapsed_seconds']=time.perf_counter()-started
        (destination/'progress.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value),flush=True)
    for fraction in cfg['fractions']:
        for subset_seed in cfg['subset_seeds']:
            indices=subset_indices(data['selections']['Training'],fraction,subset_seed)
            chosen_rows=[data['selections']['Training'][i] for i in indices.tolist()]
            subset_y=labels['Training'][indices];weights=(len(indices)/(2*torch.bincount(subset_y,minlength=2).float())).to('mps')
            batch_generator_seed=42
            # Small fixed-penalty heads on the same selected labels, no Validation selection.
            for name,train,val in [('geometry',original['features']['geometry']['Training'],original['features']['geometry']['Validation']),
                ('movement_pool_ball',original['features']['movement_nets_pool']['Training'],original['features']['movement_nets_pool']['Validation'])]:
                state,history=fit_classifier(train[indices],subset_y,interface['classifier'])
                metric={p:score(y,predict(state,x).argmax(1)) for p,x,y in [('Training_selected',train[indices],subset_y),('Validation',val,labels['Validation'])]}
                baseline_reports.append({'fraction':fraction,'subset_seed':subset_seed,'scenes':len(indices),'name':name,'metrics':metric,
                    'final_max_abs_gradient':history[-1]['max_abs_gradient']})
            for branch in ['aligned','fresh']:
                run_name=f'{int(100*fraction)}pct-subset{subset_seed}-{branch}'
                folder=checkpoints/run_name;folder.mkdir()
                if branch=='aligned':
                    projector=IdentifiedObjectProjector(llm.config.hidden_size,**lcfg['projector'])
                    projector.load_state_dict(original_weights,strict=True)
                else:projector=fresh_connector(llm.config.hidden_size,lcfg['projector'],cfg['fresh_connector_seed'])
                projector=projector.to('mps').train().requires_grad_(True)
                initial={k:v.detach().cpu().clone() for k,v in projector.state_dict().items()}
                head=nn.Linear(1024,2);head.load_state_dict(aligned_reference['initial_head_state'],strict=True);head=head.to('mps')
                mean,std=training_scaling(original['features']['qwen_v1' if branch=='aligned' else 'qwen_random_connector']['Training'][indices])
                mean=mean.to('mps');std=std.to('mps')
                x=context['Training'][indices.to('mps')];y=subset_y.to('mps')
                def feature(c):
                    prefix,_=named_prefix(tokenizer,llm,project_players(projector,c),PLAYER_NAMES,interface)
                    return llm.model(**prefix,use_cache=False,return_dict=True).last_hidden_state[:,-1]
                with torch.no_grad():
                    check=feature(x[:min(8,len(x))]).cpu()
                    expected=original['features']['qwen_v1' if branch=='aligned' else 'qwen_random_connector']['Training'][indices[:len(check)]]
                    torch.testing.assert_close(check,expected,atol=2e-4,rtol=2e-4)
                torch.save({'projector_state':initial,'head_state':aligned_reference['initial_head_state'],'mean':mean.cpu(),'std':std.cpu(),'indices':indices},folder/'initial.pt')
                optimizer=torch.optim.Adam([{'params':projector.parameters(),'lr':cfg['connector_learning_rate']},{'params':head.parameters(),'lr':cfg['head_learning_rate']}],foreach=False)
                generator=torch.Generator().manual_seed(batch_generator_seed);history=[];updates=0;first_gradients=None;batch_orders=[]
                status(run=run_name,stage='training',selected_scenes=len(indices),updates=0)
                for epoch in range(1,cfg['epochs']+1):
                    order=torch.randperm(len(x),generator=generator);batch_orders.append(order.tolist());online=0.
                    for start in range(0,len(order),cfg['batch_size']):
                        batch=order[start:start+cfg['batch_size']].to('mps');denominator=weights[y[batch]].sum();optimizer.zero_grad(set_to_none=True);value=0.
                        for offset in range(0,len(batch),cfg['microbatch_size']):
                            select=batch[offset:offset+cfg['microbatch_size']]
                            logits=head((feature(x[select])-mean)/std)
                            loss=nn.functional.cross_entropy(logits,y[select],weight=weights,reduction='sum')/denominator
                            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                            loss.backward();value+=float(loss.detach())
                        penalty=cfg['head_l2']*head.weight.square().sum()/2;penalty.backward();value+=float(penalty.detach())
                        for model in (projector,head):
                            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],foreach=False)
                            if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient')
                        if first_gradients is None:
                            first_gradients={group:{k:float(p.grad.norm()) if p.grad is not None else None for k,p in model.named_parameters()} for group,model in [('MLP',projector),('head',head)]}
                            assert all(v is not None and v>0 for d in first_gradients.values() for v in d.values())
                        optimizer.step();updates+=1;online+=value
                    history.append({'epoch':epoch,'updates':updates,'online_training_objective':online/len(order.split(cfg['batch_size']))})
                    status(run=run_name,stage='training',epoch=epoch,updates=updates,selected_scenes=len(indices))
                projector.eval();head.eval();features={};predictions={};metrics={}
                with torch.no_grad():
                    for p,c,truth in [('Training_selected',x,subset_y),('Validation',context['Validation'],labels['Validation'])]:
                        features[p]=torch.cat([feature(b).cpu() for b in c.split(8)])
                        predictions[p]=head((features[p].to('mps')-mean)/std).argmax(1).cpu();metrics[p]=score(truth,predictions[p])
                        rr=chosen_rows if p=='Training_selected' else data['selections']['Validation']
                        metrics[p]['by_game']={g:score(truth[mask],predictions[p][mask]) for g in sorted({r['game_id'] for r in rr}) for mask in [torch.tensor([r['game_id']==g for r in rr])]}
                assert versions==[p._version for p in llm.parameters()]
                assert all(not p.requires_grad and p.grad is None for p in llm.parameters())
                assert all(file_hash(p)==hashes[k] for k,p in paths.items())
                changes={k:float((v.detach().cpu()-initial[k]).norm()) for k,v in projector.state_dict().items()};assert all(v>0 for v in changes.values())
                torch.save({'projector_state':{k:v.detach().cpu() for k,v in projector.state_dict().items()},'head_state':{k:v.detach().cpu() for k,v in head.state_dict().items()},
                    'mean':mean.cpu(),'std':std.cpu(),'features':features,'predictions':predictions,'indices':indices,'labels':{'Training_selected':subset_y,'Validation':labels['Validation']},'batch_orders':batch_orders},folder/'final.pt')
                report={'name':run_name,'fraction':fraction,'subset_seed':subset_seed,'branch':branch,'scenes':len(indices),'classes':torch.bincount(subset_y,minlength=2).tolist(),
                    'selected_window_ids':[r['window_id'] for r in chosen_rows],'metrics':metrics,'history':history,'updates':updates,'first_gradient_norms':first_gradients,'MLP_parameter_change_l2':changes,
                    'initial_sha256':file_hash(folder/'initial.pt'),'final_sha256':file_hash(folder/'final.pt'),'testing_accessed':False,'Validation_used_for_selection':False}
                reports.append(report);(destination/(run_name+'.json')).write_text(json.dumps(report,indent=2)+'\n')
                (destination/'partial_results.json').write_text(json.dumps({'runs':reports,'baselines':baseline_reports},indent=2)+'\n')
                status(run=run_name,stage='completed',Validation_balanced_accuracy=metrics['Validation']['balanced_accuracy'],runs_complete=len(reports),runs_total=18)
                del optimizer,projector,head,x,y,features;torch.mps.empty_cache()
    assert all(file_hash(p)==hashes[k] for k,p in paths.items())
    final={'status':'complete','config':cfg,'runs':reports,'baselines':baseline_reports,'duration_seconds':time.perf_counter()-started,'testing_accessed':False,
        'original_backbones_unchanged':True,'Qwen_frozen_unchanged':True,'protocol_sha256':file_hash(destination/'protocol.json'),
        'limits':protocol['scope']+' Retrospective development study: activity hyperparameters and architecture were informed by earlier full-label experiments. Three subset seeds do not measure weight-initialization variability.'}
    (destination/'results.json').write_text(json.dumps(final,indent=2)+'\n');status(stage='complete',runs_complete=len(reports))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--train',action='store_true');args=parser.parse_args()
    run(Path(__file__).resolve().parents[2],args.train)
