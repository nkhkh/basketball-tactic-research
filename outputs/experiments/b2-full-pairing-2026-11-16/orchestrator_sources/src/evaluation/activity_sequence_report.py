"""Verify saved diagnosis artifacts; no new backbone inference or task optimization."""
import argparse
import json
import os
from pathlib import Path
import statistics
import tempfile
import torch
from torch import nn
from src.data.movement_pairs import file_hash
from src.evaluation.activity_sequence import subset_indices
from src.evaluation.activity_diagnostics import pca
from src.evaluation.embedding_probe import score
from src.training.activity import predict,provenance
from src.training.activity_no_alignment import training_scaling,fresh_connector


def ranking_auc(logits,truth):
    score_value=logits[:,1]-logits[:,0]
    positive=score_value[truth==1][:,None];negative=score_value[truth==0][None,:]
    return float(((positive>negative).double()+.5*(positive==negative).double()).mean())


def locations(root):
    cfg=json.loads((root/'configs/activity_diagnosis_sequence.json').read_text())
    return cfg,root/'outputs/classification'/cfg['run_name'],root/'outputs/checkpoints/classification'/cfg['run_name']


def verify_probes(root):
    torch.set_num_threads(8);cfg,out,saved=locations(root)
    data=torch.load(saved/'features.pt',weights_only=True,map_location='cpu')
    protocol=json.loads((out/'protocol.json').read_text());report=json.loads((out/'bottleneck.json').read_text())
    assert file_hash(saved/'features.pt')==protocol['features_sha256']==report['features_sha256']
    assert file_hash(saved/'probes.pt')==report['probes_sha256']
    # A plotting-only int-ID formatting fix happened after extraction/probing;
    # the exact prior source is archived rather than invalidating its hashes.
    archive=out/'activity_sequence_extraction_probe_source.py'
    assert file_hash(archive)==protocol['source_sha256']==report['source_sha256']
    _,paths,hashes,_=provenance(root,json.loads((root/'configs/activity_v1.json').read_text()))
    assert hashes==protocol['source_backbone_hashes']==data['source_backbone_hashes']
    assert all(file_hash(root/p)==h for p,h in data['prepared_hashes'].items())
    assert not {r['game_id'] for r in data['selections']['Training']} & {r['game_id'] for r in data['selections']['Validation']}
    assert set(data['labels'])=={'Training','Validation'}
    probes=torch.load(saved/'probes.pt',weights_only=True,map_location='cpu')
    for key,result in report['results'].items():
        reduce=key.endswith('_PCA32');name=key[:-6] if reduce else key
        x,va=data['features'][name]['Training'],data['features'][name]['Validation']
        if reduce:x,va=pca(x,va,cfg['pca_components'])
        for part,z in [('Training',x),('Validation',va)]:
            prediction=predict(probes['states'][key],z).argmax(1)
            assert torch.equal(prediction,probes['predictions'][key][part])
            metric=score(data['labels'][part],prediction)
            for k,v in metric.items():assert result['metrics'][part][k]==v
            for game,expected in result['metrics'][part]['by_game'].items():
                mask=torch.tensor([r['game_id']==game for r in data['selections'][part]])
                assert score(data['labels'][part][mask],prediction[mask])==expected
        cv=result['cv'];means={str(l2):statistics.mean(v['balanced_accuracy'] for v in cv['folds'] if v['l2']==l2) for l2 in cfg['regularization_grid']}
        assert all(abs(v-cv['equal_game_mean_balanced_accuracy'][k])<1e-14 for k,v in means.items())
        assert result['l2']==max(cfg['regularization_grid'],key=lambda k:(means[str(k)],k))
        assert result['final_max_abs_gradient']<=1e-4
    inspection=json.loads((out/'disagreements.json').read_text())
    assert sum(g['count'] for g in inspection['summaries'].values())==184
    for e in inspection['examples']:
        assert data['selections']['Validation'][e['index']]['window_id']==e['window_id']
        assert (out/e['plot']).exists()
    result={'feature_source_provenance_and_source_snapshot_match':True,'all12saved_probe_predictions_and_metrics_reconstructed':True,
        'Training_only_CV_selection_replayed':True,'partition_games_disjoint':True,'all184inspection_groups_accounted':True,'no_Testing_or_new_backbone_inference':True}
    (out/'probe_verification.json').write_text(json.dumps(result,indent=2)+'\n');return result


def verify_labels(root):
    torch.set_num_threads(8);cfg,out,saved=locations(root);folder=out/'label_efficiency';weights=saved/'label_efficiency'
    result=json.loads((folder/'results.json').read_text());protocol=json.loads((folder/'protocol.json').read_text())
    assert result['status']=='complete' and len(result['runs'])==18 and result['testing_accessed'] is False
    assert file_hash(folder/'protocol.json')==result['protocol_sha256']
    assert all(file_hash(root/p)==h for p,h in protocol['source_sha256'].items())
    data=torch.load(saved/'features.pt',weights_only=True,map_location='cpu')
    original=torch.load(root/'outputs/checkpoints/classification/activity-v1-2026-10-25/train_features.pt',weights_only=True,map_location='cpu')
    assert file_hash(saved/'features.pt')==protocol['feature_artifact_sha256']
    assert file_hash(root/'outputs/checkpoints/classification/activity-v1-2026-10-25/train_features.pt')==protocol['original_feature_artifact_sha256']
    reference=root/'outputs/checkpoints/classification/activity-v1-investigation-2026-10-25/task_adaptation.pt'
    assert file_hash(reference)==protocol['initial_head_source_sha256']
    head=torch.load(reference,weights_only=True,map_location='cpu')['initial_head_state']
    _,paths,hashes,_=provenance(root,json.loads((root/'configs/activity_v1.json').read_text()));assert hashes==protocol['source_backbone_hashes']
    encoder=torch.load(paths['connector'],weights_only=True,map_location='cpu')['projector_state']
    projector_config=json.loads((root/'configs/language_model.json').read_text())['projector']
    fresh_state=fresh_connector(1024,projector_config,42).state_dict()
    for run in result['runs']:
        name=run['name'];initial=torch.load(weights/name/'initial.pt',weights_only=True,map_location='cpu');final=torch.load(weights/name/'final.pt',weights_only=True,map_location='cpu')
        assert file_hash(weights/name/'initial.pt')==run['initial_sha256'] and file_hash(weights/name/'final.pt')==run['final_sha256']
        ids=subset_indices(data['selections']['Training'],run['fraction'],run['subset_seed'])
        assert torch.equal(ids,initial['indices']) and torch.equal(ids,final['indices'])
        assert run['selected_window_ids']==[data['selections']['Training'][i]['window_id'] for i in ids.tolist()]
        assert torch.equal(final['labels']['Training_selected'],data['labels']['Training'][ids])
        assert torch.equal(final['labels']['Validation'],data['labels']['Validation'])
        assert run['classes']==torch.bincount(final['labels']['Training_selected'],minlength=2).tolist()
        for k,v in head.items():assert torch.equal(v,initial['head_state'][k])
        if run['branch']=='aligned':
            for k,v in encoder.items():assert torch.equal(v,initial['projector_state'][k])
        else:
            for k,v in fresh_state.items():assert torch.equal(v,initial['projector_state'][k])
        feature_name='qwen_v1' if run['branch']=='aligned' else 'qwen_random_connector'
        mean,std=training_scaling(original['features'][feature_name]['Training'][ids])
        torch.testing.assert_close(mean,initial['mean'],atol=0,rtol=0);torch.testing.assert_close(std,initial['std'],atol=0,rtol=0)
        torch.testing.assert_close(mean,final['mean'],atol=0,rtol=0);torch.testing.assert_close(std,final['std'],atol=0,rtol=0)
        for part in ['Training_selected','Validation']:
            logits=nn.functional.linear((final['features'][part]-mean)/std,final['head_state']['weight'],final['head_state']['bias'])
            prediction=logits.argmax(1);assert torch.equal(prediction,final['predictions'][part])
            for k,v in score(final['labels'][part],prediction).items():assert run['metrics'][part][k]==v
            rows=[data['selections']['Training'][i] for i in ids.tolist()] if part=='Training_selected' else data['selections']['Validation']
            for game,expected in run['metrics'][part]['by_game'].items():
                mask=torch.tensor([r['game_id']==game for r in rows])
                assert score(final['labels'][part][mask],prediction[mask])==expected
        assert all(not torch.equal(v,initial['head_state'][k]) for k,v in final['head_state'].items())
        assert all(v is not None and v>0 for group in run['first_gradient_norms'].values() for v in group.values())
        assert len(final['batch_orders'])==8
        generator=torch.Generator().manual_seed(42)
        for order in final['batch_orders']:
            assert order==torch.randperm(len(ids),generator=generator).tolist()
        assert run['updates']==8*((len(ids)+7)//8)
        assert all(not torch.equal(v,initial['projector_state'][k]) for k,v in final['projector_state'].items())
        paired=next(r for r in result['runs'] if r['fraction']==run['fraction'] and r['subset_seed']==run['subset_seed'] and r['branch']!=run['branch'])
        pair_final=torch.load(weights/paired['name']/'final.pt',weights_only=True,map_location='cpu')
        assert pair_final['batch_orders']==final['batch_orders'] and torch.equal(pair_final['indices'],ids)
    for seed in cfg['subset_seeds']:
        previous=set()
        for fraction in cfg['fractions']:
            current=set(subset_indices(data['selections']['Training'],fraction,seed).tolist());assert previous<=current;previous=current
    for b in result['baselines']:assert b['final_max_abs_gradient']<=1e-4
    baseline_check=json.loads((folder/'baseline_verification.json').read_text())
    assert baseline_check['count']==18 and file_hash(weights/'baseline_heads.pt')==baseline_check['artifact_sha256']
    baseline_heads=torch.load(weights/'baseline_heads.pt',weights_only=True,map_location='cpu')
    assert baseline_heads['source_report_sha256']==file_hash(folder/'results.json')
    for row in result['baselines']:
        key=f"{row['fraction']}-{row['subset_seed']}-{row['name']}"
        artifact=baseline_heads['heads'][key];ids=artifact['indices']
        features=original['features']['geometry' if row['name']=='geometry' else 'movement_nets_pool']
        for p,z,y in [('Training_selected',features['Training'][ids],data['labels']['Training'][ids]),('Validation',features['Validation'],data['labels']['Validation'])]:
            pred=predict(artifact['state'],z).argmax(1)
            assert torch.equal(pred,artifact['predictions'][p])
            assert score(y,pred)==row['metrics'][p]

    head_report=json.loads((out/'frozen_subset_heads.json').read_text())
    assert file_hash(saved/'frozen_subset_heads.pt')==head_report['artifact_sha256']
    assert file_hash(root/'src/evaluation/activity_frozen_subset_heads.py')==head_report['source_sha256']
    heads=torch.load(saved/'frozen_subset_heads.pt',weights_only=True,map_location='cpu')
    assert all(torch.equal(v,heads['initial_head_state'][k]) for k,v in head.items())
    for r in head_report['runs']:
        state=heads['states'][r['name']];ids=subset_indices(data['selections']['Training'],r['fraction'],r['subset_seed'])
        assert torch.equal(state['indices'],ids)
        neural=torch.load(weights/r['name']/'final.pt',weights_only=True,map_location='cpu')
        assert neural['batch_orders']==state['batch_orders']
        name='qwen_v1' if r['branch']=='aligned' else 'qwen_random_connector'
        for part,z,y in [('Training_selected',original['features'][name]['Training'][ids],data['labels']['Training'][ids]),('Validation',original['features'][name]['Validation'],data['labels']['Validation'])]:
            logits=nn.functional.linear((z-state['mean'])/state['std'],state['head_state']['weight'],state['head_state']['bias'])
            pred=logits.argmax(1);assert torch.equal(pred,state['predictions'][part]);assert score(y,pred)==r['metrics'][part]
    backend=json.loads((out/'frozen_subset_head_backend_check.json').read_text())
    assert backend['source_head_artifact_sha256']==head_report['artifact_sha256']
    assert all(r['Validation_prediction_differences']==0 and r['Training_prediction_differences']==0 for r in backend['checks'])
    verification={'all18runs_completed':True,'all36partition_prediction_metric_reconstructions_passed':True,'all18posthoc_head_only_controls_reconstructed':True,'six_CPU_MPS_head_replays_identical_predictions':True,
        'selected_labels_and_nested_subsets_replayed':True,'paired_initial_heads_batches_and_scaling_rules_verified':True,
        'fixed8epoch_no_Validation_selection':True,'original_backbone_hashes_unchanged':True,'no_new_backbone_inference_task_optimization_or_Testing':True,
        'results_sha256':file_hash(folder/'results.json'),'assembler_sha256':file_hash(Path(__file__))}
    (folder/'verification.json').write_text(json.dumps(verification,indent=2)+'\n');return result


def assemble(root):
    verify_probes(root);low=verify_labels(root);cfg,out,saved=locations(root)
    full_aligned=json.loads((root/'outputs/classification/activity-v1-investigation-2026-10-25/task_adaptation.json').read_text())
    full_fresh=json.loads((root/'outputs/classification/activity-no-alignment-2026-10-25/results.json').read_text())
    full_initial=torch.load(root/'outputs/checkpoints/classification/activity-no-alignment-2026-10-25/initial.pt',weights_only=True,map_location='cpu')
    probe_data=torch.load(saved/'probes.pt',weights_only=True,map_location='cpu')
    ranking=[]
    for run in low['runs']:
        checkpoint=torch.load(saved/'label_efficiency'/run['name']/'final.pt',weights_only=True,map_location='cpu')
        features=(checkpoint['features']['Validation']-checkpoint['mean'])/checkpoint['std']
        logits=nn.functional.linear(features,checkpoint['head_state']['weight'],checkpoint['head_state']['bias'])
        ranking.append({'name':run['name'],'fraction':run['fraction'],'subset_seed':run['subset_seed'],'branch':run['branch'],
            'handoff_ROC_AUC':ranking_auc(logits,checkpoint['labels']['Validation'])})
    (out/'ranking_diagnostic.json').write_text(json.dumps({'runs':ranking,'posthoc':True,
        'definition':'Probability a random provider handoff has higher handoff-minus-pick logit than a random pick; ties count one half. No threshold changes, fitting or model selection.',
        'limits':'Exploratory Validation ranking, not calibrated probabilities or replacement of balanced accuracy. Same reused games.'},indent=2)+'\n')
    head_runs=json.loads((out/'frozen_subset_heads.json').read_text())['runs']
    summaries=[]
    for fraction in cfg['fractions']:
        entries=[r for r in low['runs'] if r['fraction']==fraction];row={'fraction':fraction,'scenes':entries[0]['scenes'],'classes':entries[0]['classes'],'branches':{}}
        for branch in ['aligned','fresh']:
            runs=[r for r in entries if r['branch']==branch];values=[r['metrics']['Validation']['balanced_accuracy'] for r in runs]
            row['branches'][branch]={'Validation_mean_balanced_accuracy':statistics.mean(values),'subset_sample_sd':statistics.stdev(values),
                'values':values,'Validation_mean_handoff_ROC_AUC':statistics.mean(v['handoff_ROC_AUC'] for v in ranking if v['fraction']==fraction and v['branch']==branch),'Training_selected_mean_balanced_accuracy':statistics.mean(r['metrics']['Training_selected']['balanced_accuracy'] for r in runs)}
        deltas=[]
        for seed in cfg['subset_seeds']:
            pair={r['branch']:r for r in entries if r['subset_seed']==seed}
            deltas.append(pair['aligned']['metrics']['Validation']['balanced_accuracy']-pair['fresh']['metrics']['Validation']['balanced_accuracy'])
        row['paired_alignment_minus_fresh_deltas']=deltas;row['paired_delta_mean']=statistics.mean(deltas)
        row['posthoc_head_only']={branch:{'Validation_mean_balanced_accuracy':statistics.mean(r['metrics']['Validation']['balanced_accuracy'] for r in head_runs if r['fraction']==fraction and r['branch']==branch),'subset_sample_sd':statistics.stdev(r['metrics']['Validation']['balanced_accuracy'] for r in head_runs if r['fraction']==fraction and r['branch']==branch)} for branch in ['aligned','fresh']}
        row['baseline_means']={name:statistics.mean(b['metrics']['Validation']['balanced_accuracy'] for b in low['baselines'] if b['name']==name and b['fraction']==fraction) for name in ['geometry','movement_pool_ball']}
        summaries.append(row)
    full_aligned_path=root/'outputs/checkpoints/classification/activity-v1-investigation-2026-10-25/task_adaptation.pt'
    full_fresh_path=root/'outputs/checkpoints/classification/activity-no-alignment-2026-10-25/final.pt'
    assert file_hash(full_aligned_path)==full_aligned['artifact_sha256']
    assert file_hash(full_fresh_path)==full_fresh['final_artifact_sha256']
    full_auc={}
    for branch,path in [('aligned',full_aligned_path),('fresh',full_fresh_path)]:
        artifact=torch.load(path,weights_only=True,map_location='cpu')
        z=(artifact['features']['Validation']-artifact['mean'])/artifact['std']
        logit=nn.functional.linear(z,artifact['head_state']['weight'],artifact['head_state']['bias'])
        full_auc[branch]=ranking_auc(logit,probe_data['labels']['Validation'])
    summaries.append({'fraction':1.,'scenes':565,'classes':[450,115],'reused_reference':True,
        'branches':{'aligned':{'Validation_mean_balanced_accuracy':full_aligned['results']['Validation']['task_adapted']['balanced_accuracy'],'subset_sample_sd':None},
        'fresh':{'Validation_mean_balanced_accuracy':full_fresh['results']['Validation']['balanced_accuracy'],'subset_sample_sd':None}},
        'baseline_means':{}})
    for branch in ['aligned','fresh']:summaries[-1]['branches'][branch]['Validation_mean_handoff_ROC_AUC']=full_auc[branch]
    # Use stored metrics, not literal historic values, for full-label baselines.
    old=json.loads((root/'outputs/classification/activity-v1-2026-10-25/training_results.json').read_text())
    summaries[-1]['baseline_means']={name:old['results'][key]['Validation']['balanced_accuracy'] for name,key in [('geometry','geometry'),('movement_pool_ball','movement_nets_pool')]}
    assert full_aligned['config']['epochs']==full_fresh['training_config']['epochs']==8
    assert full_aligned['backbone_hashes']==full_fresh['backbone_hashes']
    assert all(torch.equal(v,full_initial['head_state'][k]) for k,v in torch.load(root/'outputs/checkpoints/classification/activity-v1-investigation-2026-10-25/task_adaptation.pt',weights_only=True,map_location='cpu')['initial_head_state'].items())
    summary={'status':'complete','label_efficiency':summaries,'testing_accessed':False,
        'bottleneck_results':json.loads((out/'bottleneck.json').read_text())['results'],
        'inspection_summaries':json.loads((out/'disagreements.json').read_text())['summaries'],
        'tracking_quality':json.loads((out/'raw_tracking_quality.json').read_text()),
        'full_reference_report_hashes':{'aligned':file_hash(root/'outputs/classification/activity-v1-investigation-2026-10-25/task_adaptation.json'),
            'fresh':file_hash(root/'outputs/classification/activity-no-alignment-2026-10-25/results.json')},
        'limits':'Three label-subset seeds, fixed model initialization, development Validation. Fixed8epochs means different updates across fractions. Full100pct is reused one reference pair, not3replicates. Low-label hyperparameters were informed by full-label project development. Linear probe accessibility is not information-theoretic retention. No newTesting/V2/download/directgeneration.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    os.environ.setdefault('MPLCONFIGDIR',tempfile.mkdtemp(prefix='basketball-sequence-'));os.environ.setdefault('XDG_CACHE_HOME',tempfile.gettempdir())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    for name,color in [('aligned','#2563eb'),('fresh','#db6943')]:
        x=[100*r['fraction'] for r in summaries[:3]];v=[100*r['branches'][name]['Validation_mean_balanced_accuracy'] for r in summaries[:3]];sd=[100*r['branches'][name]['subset_sample_sd'] for r in summaries[:3]]
        ax.errorbar(x,v,yerr=sd,label=name+' MLP + head (3 label subsets)',marker='o',capsize=4,color=color)
        full=100*summaries[-1]['branches'][name]['Validation_mean_balanced_accuracy'];ax.plot([x[-1],100],[v[-1],full],linestyle=':',color=color);ax.scatter([100],[full],color=color,marker='s')
    for branch,color in [('aligned','#60a5fa'),('fresh','#f4a97c')]:
        ax.plot([100*r['fraction'] for r in summaries[:3]],[100*r['posthoc_head_only'][branch]['Validation_mean_balanced_accuracy'] for r in summaries[:3]],linestyle='--',marker='x',color=color,label=branch+' frozen MLP, head only (post-hoc)')
    for name,color in [('geometry','#0f766e'),('movement_pool_ball','#7c3aed')]:
        ax.plot([100*r['fraction'] for r in summaries],[100*r['baseline_means'][name] for r in summaries],label=name+' fixed-penalty head',marker='.',color=color,alpha=.8)
    ax.axhline(50,color='gray',linestyle='--');ax.set(xlabel='Nominal activity-label fraction (%)',ylabel='Validation balanced accuracy (%)',ylim=(35,95),xticks=[10,25,50,100]);ax.grid(alpha=.15);ax.legend(fontsize=8)
    ax.set_title('Label-efficiency diagnostic: subset mean ± sample SD; 100% reused single runs',fontsize=10)
    fig.savefig(out/'label_efficiency.png',dpi=160);plt.close(fig)
    names=['encoder_player_team_sums','MLP_player_team_sums','Qwen_player_team_sums','Qwen_last']
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained');positions=torch.arange(4).numpy()
    for offset,suffix,color,label in [(-.18,'','#2563eb','Original dimension'),(.18,'_PCA32','#0f766e','Same32 PCA dimensions')]:
        ax.bar(positions+offset,[100*summary['bottleneck_results'][n+suffix]['metrics']['Validation']['balanced_accuracy'] for n in names],width=.35,color=color,label=label)
    ax.set(xticks=positions,xticklabels=['Encoder team sums','MLP team sums','Qwen team sums','Qwen last token'],ylabel='Validation balanced accuracy (%)',ylim=(0,100));ax.axhline(50,color='gray',linestyle='--');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.15)
    ax.set_title('Same Training-game CV classifier procedure; original frozen V1 pipeline',fontsize=10)
    fig.savefig(out/'bottleneck.png',dpi=160);plt.close(fig)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--probe-only',action='store_true');args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    result=verify_probes(root) if args.probe_only else assemble(root)
    print(json.dumps(result if args.probe_only else result['label_efficiency'],indent=2))
