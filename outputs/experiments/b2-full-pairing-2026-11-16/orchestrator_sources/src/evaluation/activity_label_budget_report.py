"""Saved-only label-budget comparison, final audit and scientific learning curves."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import torch
from torch import nn
from src.data.movement_pairs import file_hash
from src.evaluation.embedding_probe import score
from src.models.activity_finetuning import improved
from src.models.activity_label_budget import NetsTemporalClassifier
from src.training.activity_no_alignment import training_scaling

NAME='activity-nets-language-label-budget-2026-11-01'


def audit(root):
    root=Path(root);out=root/'outputs/classification'/NAME;saved=root/'outputs/checkpoints/classification'/NAME
    assert json.loads((out/'complete.json').read_text())['Testing_fits']==30
    protocol=json.loads((out/'execution_protocol.json').read_text());cfg=protocol['design_config']
    lock=json.loads((out/'execution_lock.json').read_text())
    for key,path in [('protocol_sha256',out/'execution_protocol.json'),('runtime_source_hashes_sha256',out/'runtime_source_hashes.json'),
                     ('preflight_sha256',out/'preflight.json'),('initial_features_sha256',saved/'initial_features.pt')]:assert file_hash(path)==lock[key]
    hashes=json.loads((out/'runtime_source_hashes.json').read_text())
    for p,h in hashes.items():assert file_hash(root/p)==h,p
    test_selection=json.loads((out/'Testing_selection.json').read_text())
    for p,h in test_selection['data_hashes'].items():assert file_hash(root/p)==h,p
    data=torch.load(saved/'data.pt',map_location='cpu',weights_only=True)
    initial_features=torch.load(saved/'initial_features.pt',map_location='cpu',weights_only=True)
    source_encoder=torch.load(root/cfg['encoder_path'],map_location='cpu',weights_only=True)['encoder_state']
    source_projector=torch.load(root/cfg['alignment_path'],map_location='cpu',weights_only=True)['projector_state']
    schedule=json.loads((out/'schedule.json').read_text());subsets={s['key']:s for s in json.loads((out/'subsets.json').read_text())}
    test_lock={x['fit_id']:x for x in json.loads((out/'testing_lock.json').read_text())['fits']}
    verified=[];pred_count=0
    for spec in schedule:
        key=spec['fit_id'];method=spec['method'];fs=saved/'fits'/key;fo=out/'fits'/key;r=json.loads((fo/'results.json').read_text());t=json.loads((fo/'Testing.json').read_text())
        assert file_hash(fs/'best.pt')==r['best_checkpoint_sha256']==test_lock[key]['sha256']==t['selected_checkpoint_sha256']
        assert file_hash(fs/'evaluation.pt')==r['evaluation_sha256'] and file_hash(fs/'Testing.pt')==t['evaluation_sha256']
        start=torch.load(fs/'initial.pt',map_location='cpu',weights_only=True);best=torch.load(fs/'best.pt',map_location='cpu',weights_only=True);last=torch.load(fs/'last.pt',map_location='cpu',weights_only=True)
        ids=torch.tensor(subsets[spec['subset_key']]['indices']);n=len(ids)
        assert start['updates']==0 and torch.equal(start['indices'],ids)
        assert all(torch.equal(v,source_encoder[k]) for k,v in start['encoder_state'].items())
        if method=='ours':assert all(torch.equal(v,source_projector[k]) for k,v in start['projector_state'].items())
        else:assert start['projector_state'] is None
        mean,std=training_scaling(initial_features[method][ids]);weights=n/(2*torch.bincount(data['labels']['Training'][ids],minlength=2).float())
        assert torch.equal(mean,start['mean']) and torch.equal(std,start['std']) and torch.equal(weights,start['class_weights'])
        assert r['updates']==last['updates']==r['stopped_epoch']*math.ceil(n/cfg['batch_size'])
        assert all(int(v['step'])==r['updates'] for v in last['optimizer_state']['state'].values())
        rng=torch.Generator().manual_seed(spec['seed'])
        for _ in range(r['stopped_epoch']):torch.randperm(n,generator=rng)
        assert torch.equal(rng.get_state(),last['shuffle_state'])
        current=None;chosen=None;meaningful=-1.;bad=0
        for row in r['history']:
            if improved(row['Validation'],current):current=row['Validation'];chosen=row['epoch']
            if row['Validation']['balanced_accuracy']>meaningful+cfg['meaningful_BACC_delta']:meaningful=row['Validation']['balanced_accuracy'];bad=0
            else:bad+=1
            assert row['best_epoch']==chosen and row['patience_used']==bad
        assert chosen==r['selected_epoch']==best['epoch'] and (bad>=cfg['patience'] or r['stopped_epoch']==cfg['max_epochs'])
        head=NetsTemporalClassifier() if method=='nets' else nn.Linear(2048,2)
        head.load_state_dict(best['head_state']);head.requires_grad_(False).eval()
        ev=torch.load(fs/'evaluation.pt',map_location='cpu',weights_only=True);test=torch.load(fs/'Testing.pt',map_location='cpu',weights_only=True)
        assert torch.equal(ev['mean'],mean) and torch.equal(ev['std'],std) and torch.equal(test['mean'],mean) and torch.equal(test['std'],std)
        for part,record,metric,expected_rows in [('Training_selected',ev['data']['Training_selected'],r['metrics']['Training_selected'],[data['rows']['Training'][i] for i in ids.tolist()]),
                ('Validation',ev['data']['Validation'],r['metrics']['Validation'],data['rows']['Validation']),
                ('Testing',test,t['Testing'],test_selection['rows'])]:
            assert record['rows']==expected_rows
            truth=torch.tensor([protocol['interface']['classes'].index(row['kind']) for row in expected_rows]);assert torch.equal(truth,record['labels'])
            with torch.no_grad():logits=head((record['features']-mean)/std)
            torch.testing.assert_close(logits,record['logits'],atol=2e-3,rtol=2e-3)
            pred=logits.argmax(1);assert torch.equal(pred,record['predictions'])
            measured=score(truth,pred)
            for field,value in measured.items():assert metric[field]==value
            for game,value in metric['by_game'].items():
                mask=torch.tensor([row['game_id']==game for row in expected_rows]);assert score(truth[mask],pred[mask])==value
            pred_count+=len(pred)
        assert t['optimizer_steps']==0 and best['best']['balanced_accuracy']==r['metrics']['Validation']['balanced_accuracy']
        verified.append({'fit_id':key,'Training_count':n,'selected_epoch':chosen,'updates':r['updates'],'Validation_BACC':r['metrics']['Validation']['balanced_accuracy'],'Testing_BACC':t['Testing']['balanced_accuracy']})
    receipt={'status':'PASS','fits':verified,'verified_fits':30,'saved_predictions_replayed':pred_count,
        'initial_encoders_and_B_alignment_only_projectors_verified':True,'selected_subset_scaling_and_class_weights_verified':True,
        'selection_patience_optimizer_shuffle_replayed':True,'Testing_selected_checkpoints_locked_and_unchanged':True,
        'source_data_and_original_checkpoint_hashes_preserved':True,'audit_gpu_forwards':0,'audit_optimizer_steps':0}
    (out/'completion_verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('LABEL_BUDGET_AUDIT_PASS',pred_count,'predictions',flush=True)


def collect(root):
    out=Path(root)/'outputs/classification'/NAME;schedule=json.loads((out/'schedule.json').read_text());result=[]
    for spec in schedule:
        fo=out/'fits'/spec['fit_id'];p=fo/'results.json'
        if not p.exists():continue
        r=json.loads(p.read_text());entry={'fit_id':spec['fit_id'],'method':spec['method'],'seed':spec['seed'],
            'Training_count':spec['Training_count'],'fraction':r['subset']['fraction'],'selected_epoch':r['selected_epoch'],
            'stopped_epoch':r['stopped_epoch'],'updates':r['updates'],'Validation_BACC':r['metrics']['Validation']['balanced_accuracy'],
            'Validation_macroF1':r['metrics']['Validation']['macro_f1'],'Testing_BACC':None,'Testing_macroF1':None,
            'Testing_picks_recall':None,'Testing_handoffs_recall':None}
        if (fo/'Testing.json').exists():
            t=json.loads((fo/'Testing.json').read_text())['Testing'];entry.update(Testing_BACC=t['balanced_accuracy'],Testing_macroF1=t['macro_f1'],Testing_picks_recall=t['recall'][0],Testing_handoffs_recall=t['recall'][1])
        result.append(entry)
    return result


def render(root):
    root=Path(root);out=root/'outputs/classification'/NAME;fits=collect(root)
    text='# NETS-style versus B language alignment: labeled-data learning curves\n\n'
    text+='Two independently task-adapted pipelines, same encoder277 starts,17observedtimestamps/threeH10windows, paired game/class-stratified nested Training subsets. NETS-style learns encoder+nonlinear864→512ReLU→2classifier; ours learns encoder+B96→512→2048projector+linear2048→2classifier with frozenQwen3-1.7B. No generated answers/thinking. No activity-tuned full-label starts. Different model capacity, external language pretraining and runtime are disclosed; this is a pipeline comparison, not an isolated alignment-loss ablation.\n\n'
    text+='| Nominal Training budget | Scenes | Picks | Handoffs | Validation | Testing |\n|---|---:|---:|---:|---:|---:|\n'
    for pct,n,p,h in [(5,28,22,6),(10,58,46,12),(25,140,112,28),(50,281,224,57),(100,565,450,115)]:text+=f'| {pct}% | {n} | {p} | {h} | 184 | 178 |\n'
    text+='\nTraining uses sixgames; Validation two separate games; Testing two further games. The same184Validationlabels select checkpoints at everybudget, so percentages refer toTraininglabels only. Held-back Training activity labels do not enter gradients, classweights or normalization. Three paired seeds42/7/123 vary subset/head/shuffle/dropout; B alignment itself is fixed, not repeated three times. All30Validationselected checkpoints are locked before anynewTestinginference in this study. Testing was previously disclosed and is development-informed.\n\n'
    text+=f"Completed training fits: **{len(fits)}/30**. Completed Testing fits: **{sum(x['Testing_BACC'] is not None for x in fits)}/30**.\n\n"
    live=out/'live.json'
    if live.exists():text+='Latest saved progress: `'+json.dumps(json.loads(live.read_text()),separators=(',',':'))+'`.\n\n'
    text+='| Training scenes | Method | Completed seeds | Validation BACC mean±SD | Testing BACC mean±SD |\n|---|---|---:|---:|---:|\n'
    for n in (28,58,140,281,565):
        for method in ('nets','ours'):
            entries=[x for x in fits if x['Training_count']==n and x['method']==method]
            def summary(key):
                values=[x[key] for x in entries if x[key] is not None]
                if len(values)!=3:return 'pending'
                return f'{100*statistics.mean(values):.2f} ± {100*statistics.stdev(values):.2f}%'
            text+=f"| {n} | {method} | {len(entries)}/3 | {summary('Validation_BACC')} | {summary('Testing_BACC')} |\n"
    text+='\nAdam/noWD,encoder/projectorlr1e-5,headlr.001,headweightL2.01,componentclip1,batch8/commonpreflightmicrobatch,max30epochs/patience8. HighestValidationBACC selects; tieslowerweightedCE; only>.001BACCgain resets patience. Per-fit selected-Training featuremean/popstd and selectedclassweights, fixed/noValidationfitting. Recoveryevery10updates+epoch preserves optimizer/order/CPU+MPS RNG/selectionpatience; unsaved updates roll back on restart. Pairedmean differences and three-seedSD are descriptive, not independentdatasetreplicates or statisticalsignificance. No checkpoint is selected onTesting.\n'
    if (out/'completion_verification.json').exists():text+='\nIndependent completion audit **PASS**: all30starts,subsetscalers/classweights,selection/patience,optimizer/shuffle,lockedTestingcheckpoints and allsavedpredictions replayed with original/source/data hashespreserved.\n'
    return text


def save(root):
    root=Path(root);out=root/'outputs/classification'/NAME;fits=collect(root)
    (root/'NETS_VS_LANGUAGE_LABEL_BUDGET_RESULTS.md').write_text(render(root))
    if fits:
        with (out/'comparison.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(fits[0]));writer.writeheader();writer.writerows(fits)
    if len(fits)==30 and all(x['Testing_BACC'] is not None for x in fits):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
        for axis,key,title in zip(axes,('Validation_BACC','Testing_BACC'),('Validation','Testing (previously disclosed)')):
            for method,label,color in [('nets','NETS-style','#2864a5'),('ours','Language-aligned B','#bc4a30')]:
                ns=(28,58,140,281,565);values=[[100*r[key] for r in fits if r['method']==method and r['Training_count']==n] for n in ns]
                axis.errorbar(ns,[statistics.mean(x) for x in values],yerr=[statistics.stdev(x) for x in values],marker='o',capsize=4,label=label,color=color)
            axis.set(title=title,xlabel='Labeled Training scenes',xticks=[28,58,140,281,565]);axis.grid(alpha=.2);axis.legend()
        axes[0].set_ylabel('Balanced accuracy (%)');fig.suptitle('Same Training subsets; mean ± sample SD over three paired seeds');fig.tight_layout()
        fig.savefig(out/'learning_curves.png',dpi=180);fig.savefig(out/'learning_curves.pdf');plt.close(fig)
        paired=[]
        for n in (28,58,140,281,565):
            entry={'Training_count':n}
            for key in ('Validation_BACC','Testing_BACC'):
                diffs=[next(x[key] for x in fits if x['method']=='ours' and x['seed']==seed and x['Training_count']==n)-next(x[key] for x in fits if x['method']=='nets' and x['seed']==seed and x['Training_count']==n) for seed in (42,7,123)]
                entry[key]={'ours_minus_nets':diffs,'mean':statistics.mean(diffs),'sample_SD':statistics.stdev(diffs)}
            paired.append(entry)
        (out/'paired_differences.json').write_text(json.dumps(paired,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--audit',action='store_true');args=parser.parse_args();root=Path(__file__).resolve().parents[2]
    if args.audit:audit(root)
    save(root)
