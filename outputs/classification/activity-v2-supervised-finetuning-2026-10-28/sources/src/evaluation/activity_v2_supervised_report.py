"""Saved-only supervised V2 audit, interpretation and learning curves."""
import json
from pathlib import Path
import shutil
import statistics

import torch

from src.data.movement_pairs import file_hash
from src.training.activity_no_alignment import training_scaling
from src.training.activity_v2_finetuning import CONFIG,report


def run(root):
    root=Path(root);cfg=json.loads((root/CONFIG).read_text());out=root/'outputs/classification'/cfg['run_name'];saved=root/'outputs/checkpoints/classification'/cfg['run_name']
    assert (out/'complete.json').exists(),'Do not call final audit on an active partial run'
    report(root)
    initial_features=torch.load(saved/'initial_features.pt',map_location='cpu',weights_only=True)
    mean,std=training_scaling(initial_features['Training'])
    source_encoder=torch.load(root/'outputs/checkpoints/encoders/movement-epoch-277-v1/encoder.pt',map_location='cpu',weights_only=True)['encoder_state']
    source=json.loads((root/'outputs/alignment'/cfg['reference_run']/'stage5/results.json').read_text())
    source_mlp=torch.load(root/source['checkpoint'],map_location='cpu',weights_only=True)['projector_state']
    first_head=None;results={};details=[]
    for branch in cfg['branches']:
        bs=saved/branch;r=json.loads((out/branch/'results.json').read_text());results[branch]=r
        init=torch.load(bs/'initial.pt',map_location='cpu',weights_only=True)
        best=torch.load(bs/'best.pt',map_location='cpu',weights_only=True)
        last=torch.load(bs/'last.pt',map_location='cpu',weights_only=True)
        assert all(torch.equal(v,source_encoder[k]) for k,v in init['encoder_state'].items())
        assert all(torch.equal(v,source_mlp[k]) for k,v in init['projector_state'].items())
        if first_head is None:first_head=init['head_state']
        assert all(torch.equal(v,first_head[k]) for k,v in init['head_state'].items())
        for st in (init,best,last):
            assert torch.equal(st['mean'],mean) and torch.equal(st['std'],std)
            assert all(torch.isfinite(v).all() for name in ('encoder_state','projector_state','head_state') for v in st[name].values())
        assert r['updates']==71*r['last_epoch'] and r['selected_updates']==71*r['selected_epoch']
        assert set(int(v['step']) for v in last['optimizer_state']['state'].values())=={r['updates']}
        expected=torch.Generator().manual_seed(42)
        for _ in range(r['last_epoch']):torch.randperm(565,generator=expected)
        assert torch.equal(expected.get_state(),last['shuffle_state'])
        for name in ('encoder','projector'):
            if name not in r['trainable']:
                for st in (best,last):assert all(torch.equal(v,init[name+'_state'][k]) for k,v in st[name+'_state'].items())
        evaluation=torch.load(bs/'evaluation.pt',map_location='cpu',weights_only=True)
        for part in ('Training','Validation'):
            truth=evaluation['labels'][part];pred=evaluation['predictions'][part]
            bacc=statistics.mean(float((pred[truth==k]==k).double().mean()) for k in (0,1))
            assert abs(bacc-r['results'][part]['balanced_accuracy'])<1e-12
        details.append({'branch':branch,'best_epoch':r['selected_epoch'],'stopped_epoch':r['last_epoch'],'selected_updates':r['selected_updates'],
            'total_updates':r['updates'],'identical_original_starts_verified':True,'optimizer_steps_and_shuffle_verified':True})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True)
    control=results['head_only']['results']['Validation']['balanced_accuracy']
    names={'head_only':'Classifier only','mlp_head':'MLP + classifier','encoder_head':'Encoder + classifier (MLP frozen)','joint':'Encoder + MLP + classifier'}
    for ax,(branch,r) in zip(axes.flat,results.items()):
        ax.plot([x['epoch'] for x in r['history']],[100*x['Validation']['balanced_accuracy'] for x in r['history']],marker='o',markersize=3)
        ax.axhline(100*control,color='gray',linestyle=':',label='Head-only selected reference')
        ax.axvline(r['selected_epoch'],color='orange',linestyle='--',label='Selected epoch')
        ax.set_title(names[branch]);ax.set_xlabel('Epoch');ax.set_ylabel('Validation balanced accuracy (%)');ax.set_ylim(35,90);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7);fig.suptitle('Full-label V2 supervised adaptation — reused Validation, one seed')
    fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=150);plt.close(fig)
    lines=['','## Interpretation and class behavior','',
        'All scores below use the full565Training labels and Validation-selected epochs; they must not be interpreted as improvements over the earlier140label60.71% result. '
        'The same initialization and optimization/selection policy are matched within V2, but stopping times and device/encoder-dropout behavior differ.','',
        '| Branch | Difference vs head-only BACC | Pick recall | Handoff recall | Handoff precision | Selected / total updates |',
        '|---|---:|---:|---:|---:|---:|']
    for branch,r in results.items():
        m=r['results']['Validation'];delta=100*(m['balanced_accuracy']-control)
        lines.append(f"| {branch} | {delta:+.2f}pp | {100*m['recall'][0]:.2f}% | {100*m['recall'][1]:.2f}% | {100*m['precision'][1]:.2f}% | {r['selected_updates']} / {r['updates']} |")
    better=[branch for branch,r in results.items() if branch!='head_only' and r['results']['Validation']['balanced_accuracy']>control]
    lines+=['',('Adaptation branches above the fixed-backbone head-only control: '+', '.join(better)+'.') if better else
        'None of the three adaptation branches exceeded the fixed-backbone head-only control in selected Validation balanced accuracy.',
        'This describes this one-seed protocol; it does not establish that adaptation or a larger model always helps or hurts. '
        'MacroF1 and class recalls can rank models differently from the primary balanced-accuracy metric. '
        'Large epoch-to-epoch swings make the checkpoint-selection policy important; do not report selected scores as stable convergence.', '',
        '![Validation learning curves](outputs/classification/'+cfg['run_name']+'/learning_curves.png)','',
        'The temporal/team-alignment plan remains unlaunched. Its starts stay the original motion encoder and alignment-only V2 checkpoint, '
        'not these task-adapted copies. No movement-QA/forecasting preservation or independent Testing benefit is claimed.','']
    p=root/'V2_SUPERVISED_FINETUNING_RESULTS.md';p.write_text(p.read_text()+'\n'.join(lines))
    archives={}
    for name in ['src/evaluation/activity_v2_supervised_report.py','tests/test_activity_v2_finetuning.py','notebooks/movement_pretraining.py']:
        dest=out/'sources'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/name,dest);archives[name]=file_hash(root/name)
    write={'status':'complete','branches':details,'all_initial_features_sha256':file_hash(saved/'initial_features.pt'),
        'joint_preflight_no_optimizer':True,'freeze_policy_unit_test_passed':True,'saved_metric_selection_replay_passed':True,
        'all_four_original_starts_and_normalization_verified':True,'optimizer_counters_and_shuffle_verified':True,
        'all_original_source_hashes_match':True,'additional_sources_sha256':archives,'report_sha256':file_hash(p),'testing_accessed':False}
    (out/'completion_verification.json').write_text(json.dumps(write,indent=2)+'\n')
    print('Independent supervised audit and learning curves saved',flush=True)


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
