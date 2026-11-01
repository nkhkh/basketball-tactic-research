"""Frozen V2 layer probe, with Training-game CV selection and saved-only replay."""
import argparse
import json
import shutil
import statistics
from pathlib import Path

import torch
from torch import nn

from src.data.movement_pairs import file_hash
from src.evaluation.activity_readouts import named_prefix
from src.evaluation.activity_sequence import subset_indices
from src.evaluation.embedding_probe import score
from src.models.activity import PLAYER_NAMES
from src.models.language_v2 import load_frozen_v2_language
from src.models.relationship_language import IdentifiedObjectProjector
from src.training.activity_no_alignment import training_scaling

CONFIG='configs/activity_v2_layer_readouts.json'


def write(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')


def readouts(model,output,layers):
    """Equal-width states at one position; match final RMSNorm convention."""
    depth=model.config.num_hidden_layers
    return {f'layer{k}':(output.last_hidden_state[:,-1] if k==depth else
            model.norm(output.hidden_states[k][:,-1])) for k in layers}


def game_folds(rows,indices):
    games=sorted({rows[int(i)]['game_id'] for i in indices})
    folds=[]
    for game in games:
        held=torch.tensor([rows[int(i)]['game_id']==game for i in indices])
        folds.append((game,indices[~held],indices[held]))
    assert sorted(torch.cat([f[2] for f in folds]).tolist())==sorted(indices.tolist())
    return folds


def fit(feature,labels,ids,sequence):
    mean,std=training_scaling(feature[ids]);x=(feature[ids]-mean)/std;truth=labels[ids]
    assert set(truth.tolist())=={0,1}
    weights=len(ids)/(2*torch.bincount(truth,minlength=2).float())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42);head=nn.Linear(x.shape[1],2)
    initial={k:v.detach().clone() for k,v in head.state_dict().items()}
    optimizer=torch.optim.Adam(head.parameters(),lr=sequence['head_learning_rate'],foreach=False)
    generator=torch.Generator().manual_seed(42);orders=[];updates=0
    for _ in range(8):
        order=torch.randperm(len(ids),generator=generator);orders.append(order.tolist())
        for start in range(0,len(order),sequence['batch_size']):
            batch=order[start:start+sequence['batch_size']];den=weights[truth[batch]].sum();optimizer.zero_grad(set_to_none=True)
            for offset in range(0,len(batch),sequence['microbatch_size']):
                chosen=batch[offset:offset+sequence['microbatch_size']]
                (nn.functional.cross_entropy(head(x[chosen]),truth[chosen],weight=weights,reduction='sum')/den).backward()
            (sequence['head_l2']*head.weight.square().sum()/2).backward()
            norm=torch.nn.utils.clip_grad_norm_(head.parameters(),sequence['gradient_clip'],foreach=False)
            assert torch.isfinite(norm);optimizer.step();updates+=1
    return {'state':{k:v.detach().clone() for k,v in head.state_dict().items()},'initial':initial,
        'indices':ids,'batch_orders':orders,'mean':mean,'std':std,'updates':updates}


def predict(state,x):
    return (((x-state['mean'])/state['std'])@state['state']['weight'].T+state['state']['bias']).argmax(1)


def run(root):
    root=Path(root);cfg=json.loads((root/CONFIG).read_text());name=cfg['run_name'];reference=cfg['reference_run']
    out=root/'outputs/classification'/name;saved=root/'outputs/checkpoints/classification'/name
    if out.exists() or saved.exists():raise FileExistsError('Preserve existing run; use saved-only report')
    if not torch.backends.mps.is_available():raise RuntimeError('Host MPS required')
    torch.set_num_threads(2)
    original=root/'outputs/classification'/reference
    previous=json.loads((original/'results.json').read_text())
    stage=json.loads((root/'outputs/alignment'/reference/'stage5/results.json').read_text())
    checkpoint=root/stage['checkpoint'];assert file_hash(checkpoint)==stage['checkpoint_sha256']
    source=root/'outputs/checkpoints/classification/activity-diagnosis-sequence-2026-10-25/features.pt'
    assert file_hash(source)==previous['context_source_sha256']
    data=torch.load(source,map_location='cpu',weights_only=True)
    for p,h in data['prepared_hashes'].items():assert file_hash(root/p)==h
    ref_saved=root/'outputs/checkpoints/classification'/reference
    assert file_hash(ref_saved/'features.pt')==previous['features_sha256']
    assert file_hash(ref_saved/'heads.pt')==previous['heads_sha256']
    prior=torch.load(ref_saved/'features.pt',map_location='cpu',weights_only=True)
    prior_heads=torch.load(ref_saved/'heads.pt',map_location='cpu',weights_only=True)['states']
    assert data['selections']==prior['selections']
    sequence=json.loads((root/'configs/activity_diagnosis_sequence.json').read_text())
    interface=json.loads((root/'configs/activity_v1.json').read_text())
    paths=[CONFIG,'src/evaluation/activity_v2_layer_readouts.py','src/evaluation/activity_readouts.py',
        'src/models/language_v2.py','src/models/relationship_language.py','configs/activity_v1.json',
        'configs/activity_diagnosis_sequence.json','configs/language_model_v2_qwen3_1_7b.json',
        str(checkpoint.relative_to(root)),str(source.relative_to(root)),str((original/'results.json').relative_to(root)),
        'outputs/checkpoints/encoders/movement-epoch-277-v1/encoder.pt',
        'outputs/checkpoints/alignment/alignment-v1-relationships-2026-10-25/connector.pt']
    hashes={p:file_hash(root/p) for p in paths}
    out.mkdir(parents=True);saved.mkdir(parents=True);write(out/'protocol.json',cfg);write(out/'source_hashes.json',hashes)
    for p in paths:
        if p.startswith(('src/','configs/')):
            dest=out/'sources'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/p,dest)
    tokenizer,llm,lconfig=load_frozen_v2_language(root,'mps')
    assert llm.config.num_hidden_layers==28 and llm.config.hidden_size==2048
    assert lconfig['revision']=='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
    projector=IdentifiedObjectProjector(2048,input_dim=96,hidden_dim=512).to('mps').eval().requires_grad_(False)
    projector.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['projector_state'])
    versions=[[p._version for p in m.parameters()] for m in (llm,projector)]
    features={f'layer{k}':{} for k in cfg['layers']};deltas={}
    with torch.no_grad():
        for part in ('Training','Validation'):
            gathered={k:[] for k in features};context=data['context'][part]
            for start in range(0,len(context),8):
                batch=context[start:start+8].to('mps');b=len(batch)
                projected=projector(batch.reshape(b*11,1,96)).reshape(b,11,-1)
                prefix,_=named_prefix(tokenizer,llm,projected,PLAYER_NAMES+['Ball'],interface)
                output=llm.model(**prefix,output_hidden_states=True,use_cache=False,return_dict=True)
                for mode,x in readouts(llm.model,output,cfg['layers']).items():
                    assert torch.isfinite(x).all() and x.shape==(b,2048);gathered[mode].append(x.cpu())
                del output
            for mode in gathered:features[mode][part]=torch.cat(gathered[mode])
            old=prior['features']['v2_stage5']['Qwen_last'][part]
            torch.testing.assert_close(features['layer28'][part],old,atol=2e-4,rtol=2e-4)
            deltas[part]=float((features['layer28'][part]-old).abs().max())
            # Original heads/features remain the exact baseline; recomputation is checked, never substituted silently.
            for seed in cfg['subset_seeds']:
                s=prior_heads[f'v2_stage5/Qwen_last/subset{seed}']
                assert torch.equal(predict(s,features['layer28'][part]),predict(s,old))
            features['layer28'][part]=old
            print('Layer features extracted',part,len(context),'final max delta',deltas[part],flush=True)
    assert versions==[[p._version for p in m.parameters()] for m in (llm,projector)]
    assert all(not p.requires_grad and p.grad is None for m in (llm,projector) for p in m.parameters())
    del llm,projector;torch.mps.empty_cache()
    torch.save({'features':features,'labels':data['labels'],'selections':data['selections']},saved/'features.pt')
    cv=[];cv_states={};choices={}
    for seed in cfg['subset_seeds']:
        ids=subset_indices(data['selections']['Training'],.25,seed)
        assert len(ids)==140 and torch.equal(ids,prior_heads[f'v2_stage5/Qwen_last/subset{seed}']['indices'])
        scores={}
        for mode,f in features.items():
            oof=torch.full_like(data['labels']['Training'],-1);fold_info=[]
            for game,train_ids,held_ids in game_folds(data['selections']['Training'],ids):
                s=fit(f['Training'],data['labels']['Training'],train_ids,sequence)
                pred=predict(s,f['Training'][held_ids]);oof[held_ids]=pred
                key=f'{mode}/subset{seed}/held{game}';s['held_indices']=held_ids;s['predictions']=pred;cv_states[key]=s
                fold_info.append({'game':game,'train_indices':train_ids.tolist(),'held_indices':held_ids.tolist(),'updates':s['updates']})
            assert (oof[ids]>=0).all();metric=score(data['labels']['Training'][ids],oof[ids]);scores[mode]=metric['balanced_accuracy']
            cv.append({'mode':mode,'subset_seed':seed,'metrics':metric,'folds':fold_info})
        # Explicit tie order preserves the prior final-layer reference where CV does not distinguish choices.
        choices[str(seed)]=max(['layer28','layer21','layer14'],key=lambda m:scores[m])
        print('Training-only layer choice',seed,choices[str(seed)],scores,flush=True)
    write(out/'training_selection.json',{'choices':choices,'cv':cv,'validation_used_for_selection':False})
    torch.save({'states':cv_states},saved/'cv_heads.pt')
    # Candidate Validation scores are computed only after all Training-only choices have been locked above.
    runs=[];states={}
    for seed in cfg['subset_seeds']:
        ids=subset_indices(data['selections']['Training'],.25,seed)
        baseline=prior_heads[f'v2_stage5/Qwen_last/subset{seed}']
        for mode,f in features.items():
            if mode=='layer28':s={k:baseline[k] for k in ('state','initial','indices','batch_orders','mean','std')};s['updates']=144
            else:s=fit(f['Training'],data['labels']['Training'],ids,sequence)
            assert s['updates']==144 and s['batch_orders']==baseline['batch_orders']
            assert all(torch.equal(v,baseline['initial'][k]) for k,v in s['initial'].items())
            pred={'Training_selected':predict(s,f['Training'][ids]),'Validation':predict(s,f['Validation'])}
            if mode=='layer28':
                assert all(torch.equal(pred[p],baseline['predictions'][p]) for p in pred)
            metrics={'Training_selected':score(data['labels']['Training'][ids],pred['Training_selected']),
                'Validation':score(data['labels']['Validation'],pred['Validation'])}
            metrics['Validation']['by_game']={g:score(data['labels']['Validation'][mask],pred['Validation'][mask])
                for g in sorted({r['game_id'] for r in data['selections']['Validation']})
                for mask in [torch.tensor([r['game_id']==g for r in data['selections']['Validation']])]}
            s['predictions']=pred;states[f'{mode}/subset{seed}']=s
            runs.append({'mode':mode,'subset_seed':seed,'metrics':metrics,'reference_reused':mode=='layer28','selected_by_training_cv':choices[str(seed)]==mode})
    torch.save({'states':states},saved/'heads.pt')
    summary={mode:{'mean_balanced_accuracy':statistics.mean(v),'subset_sample_sd':statistics.stdev(v),'values':v}
        for mode in features for v in [[r['metrics']['Validation']['balanced_accuracy'] for r in runs if r['mode']==mode]]}
    selected=[r for seed in cfg['subset_seeds'] for r in runs if r['subset_seed']==seed and r['mode']==choices[str(seed)]]
    values=[r['metrics']['Validation']['balanced_accuracy'] for r in selected]
    for p,h in hashes.items():assert file_hash(root/p)==h,p
    result={'status':'complete','config':cfg,'runs':runs,'summary':summary,'training_choices':choices,
        'selected_validation':{'mean_balanced_accuracy':statistics.mean(values),'subset_sample_sd':statistics.stdev(values),'values':values},
        'cv':cv,'all_backbones_frozen_unchanged':True,'alignment_optimizer_steps':0,'testing_accessed':False,
        'final_layer_recompute_max_delta':deltas,'head_fits_full_new':6,'head_fits_full_reused':3,'head_fits_cv':len(cv_states),
        'artifacts_sha256':{p:file_hash(saved/p) for p in ('features.pt','heads.pt','cv_heads.pt')},'source_hashes':hashes}
    write(out/'results.json',result);print('LAYER_COMPARISON_COMPLETE',json.dumps(summary),'selected',result['selected_validation'],flush=True)
    report(root)


def report(root):
    root=Path(root);cfg=json.loads((root/CONFIG).read_text());out=root/'outputs/classification'/cfg['run_name'];saved=root/'outputs/checkpoints/classification'/cfg['run_name']
    r=json.loads((out/'results.json').read_text())
    for p,h in r['source_hashes'].items():assert file_hash(root/p)==h,p
    for p,h in r['artifacts_sha256'].items():assert file_hash(saved/p)==h,p
    data=torch.load(saved/'features.pt',map_location='cpu',weights_only=True);states=torch.load(saved/'heads.pt',map_location='cpu',weights_only=True)['states']
    for run in r['runs']:
        s=states[f"{run['mode']}/subset{run['subset_seed']}"]
        for part in ('Training_selected','Validation'):
            x=data['features'][run['mode']]['Training'][s['indices']] if part=='Training_selected' else data['features'][run['mode']]['Validation']
            truth=data['labels']['Training'][s['indices']] if part=='Training_selected' else data['labels']['Validation']
            pred=predict(s,x);assert torch.equal(pred,s['predictions'][part]);metric=score(truth,pred)
            for key in ('accuracy','balanced_accuracy','macro_f1','recall','confusion_matrix'):assert metric[key]==run['metrics'][part][key]
    cv_states=torch.load(saved/'cv_heads.pt',map_location='cpu',weights_only=True)['states']
    for row in r['cv']:
        ids=subset_indices(data['selections']['Training'],.25,row['subset_seed']);oof=torch.full_like(data['labels']['Training'],-1)
        for fold in row['folds']:
            s=cv_states[f"{row['mode']}/subset{row['subset_seed']}/held{fold['game']}"]
            assert not set(s['indices'].tolist())&set(s['held_indices'].tolist())
            assert all(data['selections']['Training'][int(i)]['game_id']!=fold['game'] for i in s['indices'])
            pred=predict(s,data['features'][row['mode']]['Training'][s['held_indices']]);assert torch.equal(pred,s['predictions']);oof[s['held_indices']]=pred
        assert score(data['labels']['Training'][ids],oof[ids])==row['metrics']
    lines=['# V2 frozen layer readout comparison','',
        'Same completed stage5 MLP and Qwen3-1.7B, non-thinking, same eleven-object prefix and scene IDs. Only activity heads learned. '
        'Task: provider picks (including pick-and-pop) versus handoffs. No other class or new Testing evaluation.','',
        'Read the last input position after blocks14/21/28. Apply the existing frozen final RMSNorm to intermediate states; '
        'final state already includes it. Every feature has2048dimensions. Eight fixed head epochs,144updates, '
        'identical initial heads, batches and selected140labels per seed; own Training-only scaling/class weights. '
        'Original final-layer features/heads reused exactly; new forward outputs checked against them.','',
        '| Layer | Subset42 BACC | Subset7 | Subset123 | Mean ± subset SD | Difference vs final |',
        '|---|---:|---:|---:|---:|---:|']
    for mode,m in r['summary'].items():
        lines.append('| '+mode+' | '+' | '.join(f'{100*v:.2f}%' for v in m['values'])+f" | {100*m['mean_balanced_accuracy']:.2f} ± {100*m['subset_sample_sd']:.2f}% | {100*(m['mean_balanced_accuracy']-r['summary']['layer28']['mean_balanced_accuracy']):+.2f}pp |")
    lines+=['','## Training-only layer selection','',
        'Leave-one-game-out across the six Training games, restricted to the selected140labeled scenes. '
        'Pooled out-of-fold balanced accuracy selects one layer per subset, ties prefer28/21/14. '
        'Choices saved before candidate Validation scoring. CV folds use the same eight epochs but fewer examples/updates.','',
        '| Label subset | Selected layer | CV BACC layer14 / layer21 / layer28 | Selected Validation BACC |',
        '|---|---|---|---:|']
    for seed,value in zip(cfg['subset_seeds'],r['selected_validation']['values']):
        cv={x['mode']:x['metrics']['balanced_accuracy'] for x in r['cv'] if x['subset_seed']==seed}
        lines.append(f"| {seed} | {r['training_choices'][str(seed)]} | "+' / '.join(f'{100*cv[m]:.2f}%' for m in ('layer14','layer21','layer28'))+f' | {100*value:.2f}% |')
    chosen=r['selected_validation'];delta=100*(chosen['mean_balanced_accuracy']-r['summary']['layer28']['mean_balanced_accuracy'])
    lines+=['',f"Training-selected procedure: **{100*chosen['mean_balanced_accuracy']:.2f} ± {100*chosen['subset_sample_sd']:.2f}% BACC**, {delta:+.2f}pp versus the fixed final-layer reference.",'',
        'Candidate Validation differences are descriptive; no best-Validation layer is promoted. One trained alignment MLP, three label subsets, '
        'reused Validation and small Training folds limit conclusions. A changed readout cannot recover information absent from input embeddings. '
        'No alignment retraining, temporal representation change, generated reasoning, model download or automatic continuation.','']
    (root/'V2_LAYER_READOUT_RESULTS.md').write_text('\n'.join(lines))
    write(out/'verification.json',{'full_heads_predictions_metrics_replayed':9,'cv_heads_predictions_metrics_replayed':len(cv_states),
        'training_game_disjoint_folds_verified':True,'original_final_heads_reused':3,'all_source_hashes_match':True,'testing_accessed':False})
    print('Saved-only layer report and full/CV replay passed',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--report',action='store_true');args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    if args.run:run(root)
    elif args.report:report(root)
    else:parser.error('Use --run or --report')
