"""Add the authorized stage2 comparison, reusing all original/stage1 fits unchanged."""
import argparse
import json
from pathlib import Path
import statistics
import torch
from torch import nn
from src.data.movement_pairs import file_hash
from src.evaluation.activity_readouts import named_prefix
from src.evaluation.activity_sequence import subset_indices
from src.evaluation.embedding_probe import score
from src.models.activity import PLAYER_NAMES
from src.models.language import load_frozen_language
from src.models.relationship_language import IdentifiedObjectProjector
from src.training.activity_no_alignment import training_scaling
from src.evaluation.alignment_ball_stage_review import review_player_ball


def pooled(x):
    return torch.cat([x[:,:5].sum(1),x[:,5:10].sum(1),x[:,10]],1)


def run(root, fit=False):
    if not fit:raise ValueError('Explicit --fit required')
    plan=json.loads((root/'configs/alignment_v1_ball_old_interface_plan.json').read_text())
    qa=root/'outputs/alignment'/plan['experiment_name']
    stage1=json.loads((qa/'stage1/results.json').read_text())
    if not stage1['review']['heuristics_pass']:raise ValueError('Stage1 failed; stop and review rather than expanding')
    stage2=json.loads((qa/'stage2/results.json').read_text())
    qa_review=review_player_ball(stage2['baseline'],stage2['final'])
    branches={'stage2':root/stage2['checkpoint']}
    excluded={}
    original_name=plan['experiment_name']
    prior_out=root/'outputs/classification'/original_name
    prior_saved=root/'outputs/checkpoints/classification'/original_name
    prior=json.loads((prior_out/'results.json').read_text())
    assert file_hash(prior_saved/'features.pt')==prior['features_sha256']
    assert file_hash(prior_saved/'heads.pt')==prior['heads_sha256']
    prior_features=torch.load(prior_saved/'features.pt',map_location='cpu',weights_only=True)
    prior_heads=torch.load(prior_saved/'heads.pt',map_location='cpu',weights_only=True)
    name=original_name+'-with-stage2'
    out=root/'outputs/classification'/name;saved=root/'outputs/checkpoints/classification'/name
    if out.exists() or saved.exists():raise FileExistsError('Preserve comparison')
    cfg=json.loads((root/'configs/activity_diagnosis_sequence.json').read_text())
    interface=json.loads((root/'configs/activity_v1.json').read_text())
    diagnosis=root/'outputs/checkpoints/classification'/cfg['run_name']
    source=diagnosis/'features.pt'
    protocol=json.loads((root/'outputs/classification'/cfg['run_name']/'protocol.json').read_text())
    assert file_hash(source)==protocol['features_sha256']
    data=torch.load(source,map_location='cpu',weights_only=True)
    assert data['source_backbone_hashes']['encoder']==plan['initialization']['encoder_sha256']
    assert data['source_backbone_hashes']['connector']==plan['initialization']['mlp_sha256']
    for p,h in data['prepared_hashes'].items():assert file_hash(root/p)==h
    assert file_hash(root/plan['initialization']['encoder'])==plan['initialization']['encoder_sha256']
    original_data=torch.load(root/'outputs/checkpoints/classification/activity-v1-2026-10-25/train_features.pt',map_location='cpu',weights_only=True)
    assert data['selections']==original_data['selections']
    reference=torch.load(diagnosis/'frozen_subset_heads.pt',map_location='cpu',weights_only=True)
    initial_head=reference['initial_head_state']
    hashes={k:file_hash(p) for k,p in branches.items()}
    assert hashes['stage2']==stage2['checkpoint_sha256']
    assert prior['source_sha256']['original_v1']==plan['initialization']['mlp_sha256']
    assert prior['source_sha256']['stage1']==stage1['checkpoint_sha256']
    for branch,path in [('original_v1',root/plan['initialization']['mlp']),('stage1',root/stage1['checkpoint'])]:
        assert file_hash(path)==prior['source_sha256'][branch]
    assert prior_features['selections']==data['selections']
    assert all(torch.equal(prior_features['labels'][p],data['labels'][p]) for p in data['labels'])
    assert torch.equal(prior_heads['initial_head_1024']['weight'],initial_head['weight'])
    assert torch.equal(prior_heads['initial_head_1024']['bias'],initial_head['bias'])
    torch.set_num_threads(2)
    tokenizer,llm,lcfg=load_frozen_language(root,'mps')
    versions=[p._version for p in llm.parameters()]
    features={};projectors=[]
    with torch.no_grad():
        for branch,path in branches.items():
            projector=IdentifiedObjectProjector(llm.config.hidden_size,**lcfg['projector']).to('mps').eval().requires_grad_(False)
            state=torch.load(path,map_location='cpu',weights_only=True)
            assert state['llm_revision']==lcfg['revision']
            projector.load_state_dict(state['projector_state'],strict=True)
            projectors.append(projector)
            features[branch]={k:{} for k in ('Qwen_last','before_Qwen_pool','after_Qwen_pool')}
            for part,c in data['context'].items():
                values={k:[] for k in features[branch]}
                for start in range(0,len(c),8):
                    batch=c[start:start+8].to('mps');b=len(batch)
                    projected=projector(batch.reshape(b*11,1,96)).reshape(b,11,-1)
                    prefix,positions=named_prefix(tokenizer,llm,projected,PLAYER_NAMES+['Ball'],interface)
                    hidden=llm.model(**prefix,use_cache=False,return_dict=True).last_hidden_state
                    values['Qwen_last'].append(hidden[:,-1].cpu())
                    values['before_Qwen_pool'].append(pooled(projected).cpu())
                    values['after_Qwen_pool'].append(pooled(hidden[:,positions]).cpu())
                for kind,parts in values.items():features[branch][kind][part]=torch.cat(parts)
                print('Extracted',branch,part,len(c),flush=True)
    assert versions==[p._version for p in llm.parameters()]
    assert all(not p.requires_grad and p.grad is None for m in [llm]+projectors for p in m.parameters())
    assert all(file_hash(p)==hashes[k] for k,p in branches.items())
    # Reuse the already verified original/stage1 features; do not repeat their inference or fitting.
    fresh_features=features
    features={**prior_features['features'],**fresh_features}
    hashes={**prior['source_sha256'],**hashes}
    # Cross-check the reused original explicit-Ball features against the earlier saved ablation.
    old_ball=torch.load(root/'outputs/checkpoints/classification/activity-v1-investigation-2026-10-25/readout_features.pt',map_location='cpu',weights_only=True)
    assert old_ball['selections']==data['selections']
    for part in ('Training','Validation'):
        torch.testing.assert_close(features['original_v1']['Qwen_last'][part],old_ball['features']['last_with_ball'][part],atol=2e-4,rtol=2e-4)
    del llm,projectors,projector
    torch.mps.empty_cache()
    out.mkdir(parents=True);saved.mkdir(parents=True)
    torch.save({'features':features,'labels':data['labels'],'selections':data['selections'],'checkpoint_sha256':hashes},saved/'features.pt')
    runs=list(prior['runs']);states=dict(prior_heads['states'])
    for seed in (42,7,123):
        ids=subset_indices(data['selections']['Training'],.25,seed)
        assert len(ids)==140
        old=reference['states'][f'25pct-subset{seed}-aligned']
        assert torch.equal(ids,old['indices'])
        truth=data['labels']['Training'][ids]
        weights=len(ids)/(2*torch.bincount(truth,minlength=2).float())
        for branch,modes in fresh_features.items():
            for mode,feature in modes.items():
                mean,std=training_scaling(feature['Training'][ids])
                x=(feature['Training'][ids]-mean)/std;val=(feature['Validation']-mean)/std
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(42);head=nn.Linear(x.shape[1],2)
                if mode=='Qwen_last':head.load_state_dict(initial_head,strict=True)
                initial={k:v.detach().clone() for k,v in head.state_dict().items()}
                optimizer=torch.optim.Adam(head.parameters(),lr=cfg['head_learning_rate'],foreach=False)
                generator=torch.Generator().manual_seed(42);orders=[];updates=0
                for epoch in range(8):
                    order=torch.randperm(len(ids),generator=generator);orders.append(order.tolist())
                    assert orders[-1]==old['batch_orders'][epoch]
                    for start in range(0,len(order),cfg['batch_size']):
                        batch=order[start:start+cfg['batch_size']];denominator=weights[truth[batch]].sum()
                        optimizer.zero_grad(set_to_none=True)
                        for offset in range(0,len(batch),cfg['microbatch_size']):
                            chosen=batch[offset:offset+cfg['microbatch_size']]
                            (nn.functional.cross_entropy(head(x[chosen]),truth[chosen],weight=weights,reduction='sum')/denominator).backward()
                        (cfg['head_l2']*head.weight.square().sum()/2).backward()
                        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),cfg['gradient_clip'],foreach=False)
                        assert torch.isfinite(norm)
                        optimizer.step();updates+=1
                assert updates==144
                with torch.no_grad():pred={'Training_selected':head(x).argmax(1),'Validation':head(val).argmax(1)}
                metrics={'Training_selected':score(truth,pred['Training_selected']),'Validation':score(data['labels']['Validation'],pred['Validation'])}
                metrics['Validation']['by_game']={g:score(data['labels']['Validation'][mask],pred['Validation'][mask])
                    for g in sorted({r['game_id'] for r in data['selections']['Validation']})
                    for mask in [torch.tensor([r['game_id']==g for r in data['selections']['Validation']])]}
                key=f'{branch}/{mode}/subset{seed}'
                runs.append({'branch':branch,'mode':mode,'subset_seed':seed,'scenes':140,'updates':updates,'metrics':metrics})
                states[key]={'state':{k:v.detach().clone() for k,v in head.state_dict().items()},'initial':initial,
                    'indices':ids,'batch_orders':orders,'mean':mean,'std':std,'predictions':pred}
    summary={}
    for branch in features:
        summary[branch]={}
        for mode in features[branch]:
            values=[r['metrics']['Validation']['balanced_accuracy'] for r in runs if r['branch']==branch and r['mode']==mode]
            summary[branch][mode]={'mean_balanced_accuracy':statistics.mean(values),'subset_sample_sd':statistics.stdev(values),'values':values}
    old_runs=json.loads((root/'outputs/classification'/cfg['run_name']/'frozen_subset_heads.json').read_text())['runs']
    historical=[r for r in old_runs if r['fraction']==.25 and r['branch']=='aligned']
    baselines=json.loads((root/'outputs/classification'/cfg['run_name']/'label_efficiency/results.json').read_text())['baselines']
    torch.save({'states':states,'initial_head_1024':initial_head},saved/'heads.pt')
    report={'status':'complete','runs':runs,'summary':summary,'historical_ten_player_reference':historical,
        'existing_baselines':[r for r in baselines if r['fraction']==.25],
        'config':cfg,'interface':interface,'names_in_order':PLAYER_NAMES+['Ball'],'source_sha256':hashes,'excluded_unaccepted_stages':excluded,
        'frozen_source_context_sha256':file_hash(source),'features_sha256':file_hash(saved/'features.pt'),'heads_sha256':file_hash(saved/'heads.pt'),
        'testing_accessed':False,'all_backbones_frozen_unchanged':True,
        'stage2_inclusion':'User explicitly requested direct activity evaluation despite QA review failure; inclusion is not QA acceptance or promotion.',
        'stage2_qa_review':qa_review,
        'new_head_runs':9,'reused_head_runs':18,
        'reuse':{'results_sha256':file_hash(prior_out/'results.json'),'features_sha256':file_hash(prior_saved/'features.pt'),'heads_sha256':file_hash(prior_saved/'heads.pt')},
        'implementation_sha256':file_hash(Path(__file__)),
        'limits':'Reused Validation, fixed 8 epochs, three label-subset seeds (not initialization replicates). '
        'Primary Qwen_last uses exact initial1024head and batches from existing controls. Before/after pooled features include same explicit Ball, '
        '3072-wide heads follow same seed/rule and capacity; their parameter count differs from1024primary. Existing movement+ball/geometry controls use their earlier fixed fit procedure.'}
    assert file_hash(prior_out/'results.json')==report['reuse']['results_sha256']
    assert file_hash(prior_saved/'features.pt')==report['reuse']['features_sha256']
    assert file_hash(prior_saved/'heads.pt')==report['reuse']['heads_sha256']
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--fit',action='store_true');args=parser.parse_args()
    run(Path(__file__).resolve().parents[2],args.fit)
