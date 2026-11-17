"""Saved-only three-Ball joint progress/comparison, with immutable prior references."""
import argparse,csv,json,math,statistics
from pathlib import Path
import torch
from torch import nn
from src.data.movement_pairs import file_hash
from src.evaluation.embedding_probe import score
from src.models.activity_finetuning import improved
from src.models.activity_label_budget import NetsTemporalClassifier
from src.training.activity_no_alignment import training_scaling

NAME='activity-qwen-alignment-factorial-2026-11-03'
REFERENCE='activity-nets-language-label-budget-2026-11-01'

def audit(root):
    root=Path(root);out=root/'outputs/classification'/NAME;saved=root/'outputs/checkpoints/classification'/NAME
    assert json.loads((out/'complete.json').read_text())['Testing_fits']==45
    protocol=json.loads((out/'execution_protocol.json').read_text());cfg=protocol['design_config']
    lock=json.loads((out/'execution_lock.json').read_text())
    for key,path in [('protocol_sha256',out/'execution_protocol.json'),('runtime_source_hashes_sha256',out/'runtime_source_hashes.json'),
                     ('preflight_sha256',out/'preflight.json'),('initial_features_sha256',saved/'initial_features.pt')]:assert file_hash(path)==lock[key]
    hashes=json.loads((out/'runtime_source_hashes.json').read_text())
    for p,h in hashes.items():assert file_hash(root/p)==h,p
    test_selection=json.loads((out/'Testing_selection.json').read_text())
    for p,h in test_selection['data_hashes'].items():assert file_hash(root/p)==h,p
    prep=json.loads((out/'preparation.json').read_text())
    data=torch.load(root/prep['data_cache'],map_location='cpu',weights_only=True)
    references=json.loads((out/'reference_lock.json').read_text())
    for path,expected in references['files'].items():assert file_hash(root/path)==expected,path
    initial_features=torch.load(saved/'initial_features.pt',map_location='cpu',weights_only=True)
    source_encoder=torch.load(root/cfg['encoder_path'],map_location='cpu',weights_only=True)['encoder_state']
    source_projector=torch.load(root/cfg['alignment_path'],map_location='cpu',weights_only=True)['projector_state']
    random_projector=torch.load(root/cfg['random_projector_path'],map_location='cpu',weights_only=True)['projector_state']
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
        expected_projector=source_projector if method=='aligned_bypass' else random_projector
        assert all(torch.equal(v,expected_projector[k]) for k,v in start['projector_state'].items())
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
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec['seed']);initial_head=nn.Linear(6144,2)
            nn.init.normal_(initial_head.weight,std=.01);nn.init.zeros_(initial_head.bias)
        assert all(torch.equal(v,start['head_state'][k]) for k,v in initial_head.state_dict().items())
        head=nn.Linear(6144,2)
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
    receipt={'status':'PASS','fits':verified,'verified_fits':45,'saved_predictions_replayed':pred_count,
        'initial_encoders_and_condition_specific_projectors_verified':True,'selected_subset_scaling_and_class_weights_verified':True,
        'selection_patience_optimizer_shuffle_replayed':True,'Testing_selected_checkpoints_locked_and_unchanged':True,
        'source_data_and_original_checkpoint_hashes_preserved':True,'audit_gpu_forwards':0,'audit_optimizer_steps':0}
    (out/'completion_verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('COMPONENT_ABLATION_AUDIT_PASS',pred_count,'predictions',flush=True)


ALIGNED='activity-three-ball-joint-label-budget-2026-11-01'
METHODS=['nets','aligned_qwen','unaligned_qwen','aligned_bypass','unaligned_bypass']
LABELS={'nets':'NETS-style','aligned_qwen':'Aligned + Qwen','unaligned_qwen':'Unaligned + Qwen','aligned_bypass':'Aligned, no Qwen','unaligned_bypass':'Unaligned, no Qwen'}
def collect(root):
    records=[]
    for name in [REFERENCE,ALIGNED,NAME]:
        out=root/'outputs/classification'/name
        for spec in json.loads((out/'schedule.json').read_text()):
            if name==REFERENCE and spec['method']!='nets':continue
            folder=out/'fits'/spec['fit_id'];f=folder/'results.json'
            if not f.exists():continue
            r=json.loads(f.read_text());metrics={**r['metrics']}
            if (folder/'Testing.json').exists():metrics['Testing']=json.loads((folder/'Testing.json').read_text())['Testing']
            method='aligned_qwen' if name==ALIGNED else spec['method']
            records.append({'run':name,'method':method,'seed':spec['seed'],'Training_count':spec['Training_count'],'selected_epoch':r['selected_epoch'],'stopped_epoch':r['stopped_epoch'],'metrics':metrics})
    return records

def save(root):
    root=Path(root);out=root/'outputs/classification'/NAME;records=collect(root)
    rows=[]
    for r in records:
        for part,m in r['metrics'].items():
            row={k:r[k] for k in ['run','method','seed','Training_count','selected_epoch','stopped_epoch']}
            row.update(partition=part,accuracy=m['accuracy'],balanced_accuracy=m['balanced_accuracy'],macro_f1=m['macro_f1'],confusion_matrix=json.dumps(m['confusion_matrix']),by_game=json.dumps(m['by_game']))
            for i,c in enumerate(['pick','handoff']):
                for k in ['precision','recall','f1']:row[c+'_'+k]=m[k][i]
            rows.append(row)
    with (out/'per_class_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    new=[r for r in records if r['run']==NAME]
    text=f'''# Alignment and Qwen component comparison

New Training/Validation fits: {len(new)}/45. Testing fits: {sum('Testing' in r['metrics'] for r in new)}/45. Existing15aligned-Qwen and15NETS fits are reused, never retrained.

All conditions jointly train encoder/MLP/head under the same label-budget/selection policy; Qwen remains frozen. Aligned = inherited individual+3000groupQA B checkpoint. Unaligned = one fixed seed42freshMLP, no movement-QA pretraining. The no-Qwen readout concatenates projected prefix means over3/6/9vectors,6144dimensions; all nine groups have gradient paths. Same6144linearhead. This is a Qwen-pathway versus specified pooling comparison, not isolated language semantics or equal frozen compute. Bypass phases keep Qwen resident in this shared runner but do not forward through it; driver allocation is not standalone deployment memory.

565Training/184Validation/178Testing scenes,6/2/2games. All184Validation labels select every budget and are additional annotation cost. Testing has been inspected during development, including23handoffs. Seeds are classifier/subset/shuffle variations, not new games or independent pretraining replicates. No Testing fitting/calibration/selection. All45new selections locked together before Testing. Same optimizer/max30epochs/patience8; this compares transfer under inherited adaptation rules, not separately tuned architecture optima.
'''
    summary=[]
    for part in ['Validation','Testing']:
        for field in ['balanced_accuracy','macro_f1','pick_f1','handoff_f1','accuracy']:
            text+=f'\n## {part}: {field}, mean ± sample SD (%)\n\n| Training scenes |'+'|'.join(LABELS[m] for m in METHODS)+'|\n|---:|'+ '|'.join(['---:']*5)+'|\n'
            for n in [28,58,140,281,565]:
                cells=[]
                for method in METHODS:
                    a=[x[field] for x in rows if x['partition']==part and x['Training_count']==n and x['method']==method]
                    cells.append(f'{100*statistics.mean(a):.2f} ± {100*statistics.stdev(a):.2f}' if len(a)==3 else f'pending ({len(a)}/3)')
                    if len(a)==3:summary.append({'partition':part,'metric':field,'Training_count':n,'method':method,'mean':statistics.mean(a),'sample_SD':statistics.stdev(a)})
                text+=f'|{n}|'+ '|'.join(cells)+'|\n'
    complete=len(new)==45 and all('Testing' in r['metrics'] for r in new)
    paired=[]
    if complete:
        def metric(method,n,part,field,seed):
            return next(x[field] for x in rows if x['method']==method and x['Training_count']==n and x['partition']==part and x['seed']==seed)
        for part in ['Validation','Testing']:
            for field in ['balanced_accuracy','macro_f1','pick_f1','handoff_f1','accuracy']:
                for n in [28,58,140,281,565]:
                    for label,a,b in [('alignment_with_Qwen','aligned_qwen','unaligned_qwen'),('Qwen_after_alignment','aligned_qwen','aligned_bypass'),('alignment_without_Qwen','aligned_bypass','unaligned_bypass'),('Qwen_without_alignment','unaligned_qwen','unaligned_bypass')]:
                        d=[metric(a,n,part,field,s)-metric(b,n,part,field,s) for s in [42,7,123]]
                        paired.append({'contrast':label,'metric':field,'Training_count':n,'partition':part,'seeds':[42,7,123],'differences':d,'mean':statistics.mean(d),'sample_SD':statistics.stdev(d)})
                    d=[metric('aligned_qwen',n,part,field,s)-metric('unaligned_qwen',n,part,field,s)-metric('aligned_bypass',n,part,field,s)+metric('unaligned_bypass',n,part,field,s) for s in [42,7,123]]
                    paired.append({'contrast':'exploratory_interaction','metric':field,'Training_count':n,'partition':part,'seeds':[42,7,123],'differences':d,'mean':statistics.mean(d),'sample_SD':statistics.stdev(d)})
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axs=plt.subplots(2,2,figsize=(13,9))
        for ax,(part,field) in zip(axs.flat,[(p,m) for p in ['Validation','Testing'] for m in ['balanced_accuracy','macro_f1']]):
            for method in METHODS:
                ns=[28,58,140,281,565];v=[[metric(method,n,part,field,s)*100 for s in [42,7,123]] for n in ns]
                ax.errorbar(ns,[statistics.mean(a) for a in v],yerr=[statistics.stdev(a) for a in v],marker='o',capsize=3,label=LABELS[method])
            ax.set_title(part+' '+field);ax.set_xlabel('Labeled Training scenes');ax.set_ylabel('%');ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=160);fig.savefig(out/'learning_curves.pdf');plt.close(fig)
    if (out/'completion_verification.json').exists():text+='\nIndependent saved-prediction/checkpoint/source audit PASS.\n'
    (root/'QWEN_ALIGNMENT_COMPONENT_RESULTS.md').write_text(text)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');(out/'paired_differences.json').write_text(json.dumps(paired,indent=2)+'\n')
    (out/'saved_results.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',action='store_true');args=p.parse_args();root=Path(__file__).resolve().parents[2]
    if args.audit:audit(root)
    save(root)
