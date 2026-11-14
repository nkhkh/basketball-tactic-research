"""Verify and plot each saved fine-tuning run without model inference or fitting."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import torch
from torch import nn

from src.data.movement_pairs import file_hash
from src.evaluation.embedding_probe import score
from src.models.activity_finetuning import improved


def run(root,branch):
    name=f'activity-finetune-{branch}-2026-10-25'
    folder=root/'outputs/classification'/name;saved=root/'outputs/checkpoints/classification'/name
    report=json.loads((folder/'results.json').read_text())
    assert report['branch']==branch and report['testing_accessed'] is False
    assert file_hash(saved/'best.pt')==report['best_checkpoint_sha256']
    assert file_hash(saved/'evaluation.pt')==report['evaluation_artifact_sha256']
    assert all(file_hash(root/p)==h for p,h in report['source_sha256'].items())
    manifest=json.loads((root/'outputs/alignment/alignment-v1-relationships-2026-10-25/alignment_v1_manifest.json').read_text())
    assert file_hash(root/manifest['encoder_path'])==report['source_backbone_hashes']['encoder']
    assert file_hash(root/manifest['projector_weights'])==report['source_backbone_hashes']['connector']
    selected=torch.load(saved/'best.pt',map_location='cpu',weights_only=True)
    initial=torch.load(saved/'initial.pt',map_location='cpu',weights_only=True)
    data=torch.load(saved/'evaluation.pt',map_location='cpu',weights_only=True)
    torch.testing.assert_close(initial['mean'],selected['mean'],atol=0,rtol=0)
    torch.testing.assert_close(initial['std'],selected['std'],atol=0,rtol=0)
    assert set(data['labels'])=={'Training','Validation'}
    best=None;best_epoch=None;meaningful_best=-1.;patience=0
    for entry in report['history']:
        metric=entry['Validation']
        if improved(metric,best):best=metric;best_epoch=entry['epoch']
        if metric['balanced_accuracy']>meaningful_best+report['config']['min_delta_balanced_accuracy']:
            meaningful_best=metric['balanced_accuracy'];patience=0
        else:patience+=1
        assert entry['best_epoch']==best_epoch and entry['epochs_without_meaningful_improvement']==patience
    assert best_epoch==report['selected_epoch']==selected['epoch']
    assert best==selected['validation']
    metrics={}
    for p in ('Training','Validation'):
        features=(data['features'][p]-selected['mean'])/selected['std']
        logits=nn.functional.linear(features,selected['head_state']['weight'],selected['head_state']['bias'])
        predictions=logits.argmax(1);truth=data['labels'][p]
        assert torch.equal(predictions,data['predictions'][p])
        metric=score(truth,predictions)
        for key,value in metric.items():assert value==report['results'][p][key]
        metrics[p]=metric
    for group,key in [('encoder','encoder_state'),('head','head_state')]+([('projector','projector_state')] if branch=='joint' else []):
        assert any(not torch.equal(v,initial[key][n]) for n,v in selected[key].items())
    assert not {r['game_id'] for r in data['selections']['Training']} & {r['game_id'] for r in data['selections']['Validation']}
    os.environ.setdefault('MPLCONFIGDIR',tempfile.mkdtemp(prefix='basketball-finetune-mpl-'))
    os.environ.setdefault('XDG_CACHE_HOME',tempfile.gettempdir())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    history=report['history'];epochs=[r['epoch'] for r in history]
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    axes[0].plot(epochs,[100*r['Validation']['balanced_accuracy'] for r in history],marker='.',color='#2563eb')
    axes[0].scatter([best_epoch],[100*report['results']['Validation']['balanced_accuracy']],s=70,color='#0f766e',label=f'Selected epoch {best_epoch}',zorder=3)
    axes[0].axhline(50,color='gray',linestyle='--',linewidth=1)
    axes[0].set(xlabel='Epoch',ylabel='Validation balanced accuracy (%)',ylim=(40,100));axes[0].legend()
    axes[1].plot(epochs,[r['training_online_objective'] for r in history],color='#0f766e',marker='.')
    axes[1].set(xlabel='Epoch',ylabel='Training online objective (includes head L2)')
    for ax in axes:
        ax.grid(alpha=.15);ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle('NETS-style: encoder + pooled classifier' if branch=='nets' else 'Joint: encoder + V1 MLP + classifier; Qwen frozen')
    fig.savefig(folder/'learning_curve.png',dpi=160);plt.close(fig)
    verification={'branch':branch,'checkpoint_selection_and_patience_replayed':True,'selected_epoch':best_epoch,
        'selected_checkpoint_sha256':file_hash(saved/'best.pt'),'original_source_encoder_sha256':report['source_backbone_hashes']['encoder'],
        'source_code_and_evaluation_artifact_hashes_match':True,'saved_feature_predictions_and_metrics_reconstructed':True,
        'Training_scaling_unchanged_between_initial_and_selected_checkpoint':True,
        'all_requested_component_groups_changed':True,'partition_games_disjoint':True,
        'testing_accessed':False,'no_new_model_inference_or_fitting':True,
        'metrics':metrics,'report_sha256':file_hash(folder/'results.json'),'assembler_sha256':file_hash(Path(__file__))}
    (folder/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    nets=root/'outputs/classification/activity-finetune-nets-2026-10-25/results.json'
    joint=root/'outputs/classification/activity-finetune-joint-2026-10-25/results.json'
    if nets.exists() and joint.exists():
        comparisons={}
        for key,path in [('nets',nets),('joint',joint)]:
            result=json.loads(path.read_text())
            comparisons[key]={'result_path':str(path.relative_to(root)),'result_sha256':file_hash(path),
                'selected_epoch':result['selected_epoch'],'last_epoch':result['last_epoch'],'stop_reason':result['stop_reason'],
                'metrics':result['results'],'duration_seconds':result['duration_seconds'],
                'best_checkpoint_sha256':result['best_checkpoint_sha256'],'trainable_parameter_counts':result['trainable_parameter_counts']}
        index={'status':'both_separate_finetuning_runs_complete','runs':comparisons,'testing_accessed':False,
            'shared_scope':'Independent original epoch277encoder starts, same565Training/184Validation, max30/patience8 policy. Joint also uses originalV1MLP and frozenQwen.',
            'limits':'Method comparison with different readouts/direct ball access/head dimensions/CPUvsMPS and possibly realized budgets. Validation used for selection; no significance or pureLLM causal claim. Originals preserved.'}
        (root/'outputs/classification/activity-finetuning-comparison-2026-10-25.json').write_text(json.dumps(index,indent=2)+'\n')
    return verification


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--branch',choices=['nets','joint'],required=True)
    args=parser.parse_args();result=run(Path(__file__).resolve().parents[2],args.branch)
    print(json.dumps({'branch':result['branch'],'selected_epoch':result['selected_epoch'],'metrics':result['metrics']},indent=2))
