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

NAME='activity-three-ball-joint-label-budget-2026-11-01'
REFERENCE='activity-nets-language-label-budget-2026-11-01'

def audit(root):
    root=Path(root);out=root/'outputs/classification'/NAME;saved=root/'outputs/checkpoints/classification'/NAME
    assert json.loads((out/'complete.json').read_text())['Testing_fits']==15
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
        if method=='three_ball':assert all(torch.equal(v,source_projector[k]) for k,v in start['projector_state'].items())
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
    receipt={'status':'PASS','fits':verified,'verified_fits':15,'saved_predictions_replayed':pred_count,
        'initial_encoders_and_B_alignment_only_projectors_verified':True,'selected_subset_scaling_and_class_weights_verified':True,
        'selection_patience_optimizer_shuffle_replayed':True,'Testing_selected_checkpoints_locked_and_unchanged':True,
        'source_data_and_original_checkpoint_hashes_preserved':True,'audit_gpu_forwards':0,'audit_optimizer_steps':0}
    (out/'completion_verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('THREE_BALL_JOINT_AUDIT_PASS',pred_count,'predictions',flush=True)



def collect(root):
    root=Path(root);values=[]
    for run in [REFERENCE,NAME]:
        base=root/'outputs/classification'/run
        for spec in json.loads((base/'schedule.json').read_text()):
            folder=base/'fits'/spec['fit_id']
            if not (folder/'results.json').exists():continue
            r=json.loads((folder/'results.json').read_text());t=json.loads((folder/'Testing.json').read_text()) if (folder/'Testing.json').exists() else None
            values.append({'fit_spec':spec,'run':run,'selected_epoch':r['selected_epoch'],'stopped_epoch':r['stopped_epoch'],
                'metrics':{'Training_selected':r['metrics']['Training_selected'],'Validation':r['metrics']['Validation'],**({'Testing':t['Testing']} if t else {})}})
    return values


def render(root):
    root=Path(root);out=root/'outputs/classification'/NAME;records=collect(root)
    new=[r for r in records if r['run']==NAME];methods=['nets','ours','three_ball'];labels={'nets':'NETS-style joint','ours':'Previous single-output joint','three_ball':'Three-Ball joint'}
    text='''# Matched joint fine-tuning: three Ball outputs versus NETS and previous model

User authorized joint fine-tuning on1November. This comparison reuses the30completed, locked NETS/single-output joint fits and adds15new three-Ball joint fits. It is separate from the earlier frozen-feature/head-only experiment.

**Trainable components:** NETS encoder+nonlinear classifier; both language pipelines encoder+alignment MLP+linear classifier. Qwen stays frozen. The new head consumes the Earlier/Middle/Later contextual Ball outputs concatenated6144, while the previous language head consumes the last input hidden2048. Pooling, input windows, original starts, labeled subsets, seeds and training/selection policies match. Output width/head parameter count changes and remains a stated capacity difference.

'''
    text+=f"New Training/Validation fits completed: **{len(new)}/15**. New Testing evaluations completed: **{sum('Testing' in r['metrics'] for r in new)}/15**.\n\n"
    if (out/'live.json').exists():text+='Latest saved progress: `'+json.dumps(json.loads((out/'live.json').read_text()),separators=(',',':'))+'`.\n\n'
    text+='No new three-Ball Testing result is available until all15Validation-selected checkpoints are locked. Previous reference Testing results were already disclosed. AllTestinghere is development-informed.\n\n'
    for part in ['Validation','Testing']:
        text+=f'## {part}: mean balanced accuracy ± sample SD\n\n| Training budget | Scenes | NETS joint | Previous single joint | Three-Ball joint |\n|---|---:|---:|---:|---:|\n'
        for pct,n in [(5,28),(10,58),(25,140),(50,281),(100,565)]:
            cells=[]
            for method in methods:
                rr=[r['metrics'][part]['balanced_accuracy'] for r in records if r['fit_spec']['method']==method and r['fit_spec']['Training_count']==n and part in r['metrics']]
                cells.append(f'{100*statistics.mean(rr):.2f}% ± {100*statistics.stdev(rr):.2f}' if len(rr)==3 else f'pending ({len(rr)}/3)')
            text+=f'|{pct}%|{n}|'+ '|'.join(cells)+'|\n'
        text+='\n'
    text+='''## Data and execution

Training565scenes/6games; Validation184/2games; Testing178/2games with155picks/23handoffs. Actual selected Training counts28/58/140/281/565 with22/46/112/224/450picks and6/12/28/57/115handoffs. Allmethods use the exact same nested indices for each budget/seed. Full184Validation labels select everybudget, disclosed as additional annotation cost. Each new fit resets original encoder277 and alignment-onlyBMLP, never a565-label adapted checkpoint. Seeds42/7/123 vary subset, head initialization, shuffling and dropout; they are not independent alignment seeds or Testing games.

The inherited policy is Adam encoder/MLPLR1e-5, headLR.001; explicit headLinear-weightL2.01, per-component gradient clip1, batch8/micro4subject to recorded preflight memory result, maximum30epochs, patience8, meaningfulBACCdelta.001, exact selection ties lower weightedCE. Fit/scaling/class weights use selected Training labels only. Each fit's original selected-Training mean/populationstd stays fixed. Recovery every10updates and epoch preserves Adam/shuffle/CPU+MPSRNG/patience; partial accumulation is discarded on interruption. A process lock prevents duplicate trainers.

All15new Validation checkpoints must be locked before new Testing inference. Testing never fits/calibrates/selects a new model. Completion automatically triggers a separate CPU saved-prediction/checkpoint/source audit and this comparison report. Original30reference fits are reused unchanged and hashed before new optimizer steps.

## Reading recall, precision, F1 and balanced accuracy

For handoffs, **recall** is the fraction of real handoffs found. **Precision** is the fraction of predicted handoffs that are real handoffs. **F1** combines precision and recall: finding most handoffs does not produce high F1 if many picks are falsely called handoffs. It equals2TP/(2TP+FP+FN).

**Balanced accuracy** averages pick recall and handoff recall, giving the two classes equal weight. **Ordinary accuracy** counts all scenes equally; this dataset contains many more picks. **MacroF1** averages the two classF1scores; it also incorporates false-positive reliability. These metrics answer different questions and all will be reported, without choosing the favorable metric afterward.

The earlier classifier-only full-data three-Ball run averaged about21correct handoffs,2missed handoffs and32picks falsely called handoffs perseed. Handoff recall was about91%, precision40%, F1about55%; pickrecall79% yields balanced accuracy85%. Those are earlier head-only results, not new joint results.

No statistical significance, fresh-final-Test confirmation, activity-label reasoning or isolated language-alignment causality is claimed. OneTestinghandoff changes BACCby2.17points. This is our NETS-style adaptation, not an exact publishedNETS reproduction.
'''
    if (out/'completion_verification.json').exists():text+='\nIndependent completion audit **PASS**. The per-class CSV includes recall/precision/F1 for both classes, balanced/ordinary accuracy, macroF1 and all paired seeds.\n'
    for old,new in {'on1November':'on 1 November','the30completed':'the 30 completed','adds15new':'adds 15 new','concatenated6144':'concatenated (6,144 dimensions)','hidden2048':'hidden (2,048 dimensions)','all15Validation':'all 15 Validation','AllTestinghere':'All Testing here','Training565scenes/6games':'Training: 565 scenes / 6 games','Validation184/2games':'Validation: 184 / 2 games','Testing178/2games':'Testing: 178 / 2 games','with155picks/23handoffs':'with 155 picks / 23 handoffs','counts28/58/140/281/565':'counts 28/58/140/281/565','with22/46/112/224/450picks':'with 22/46/112/224/450 picks','and6/12/28/57/115handoffs':'and 6/12/28/57/115 handoffs','Allmethods':'All methods','Full184Validation':'Full 184 Validation','everybudget':'every budget','encoder277':'encoder 277','alignment-onlyBMLP':'alignment-only B MLP','a565-label':'a 565-label','Seeds42/7/123':'Seeds 42/7/123','MLPLR1e-5':'MLP LR 1e-5','headLR.001':'head LR .001','headLinear-weightL2.01':'head Linear-weight L2 .01','clip1':'clip 1','batch8/micro4subject':'batch 8 / micro 4 subject','maximum30epochs':'maximum 30 epochs','patience8':'patience 8','meaningfulBACCdelta.001':'meaningful BACC delta .001','weightedCE':'weighted CE','Training-onlymean':'Training-only mean','mean/populationstd':'mean/population std','every10updates':'every 10 updates','CPU+MPSRNG':'CPU + MPS RNG','All15new':'All 15 new','Original30reference':'Original 30 reference','equals2TP':'equals 2TP','classF1scores':'class F1 scores','about21correct':'about 21 correct','handoffs,2missed':'handoffs, 2 missed','and32picks':'and 32 picks','perseed':'per seed','about91%':'about 91%','precision40%':'precision 40%','F1about55%':'F1 about 55%','pickrecall79%':'pick recall 79%','accuracy85%':'accuracy 85%','OneTestinghandoff':'One Testing handoff','BACCby2.17points':'BACC by 2.17 points','publishedNETS':'published NETS'}.items():text=text.replace(old,new)
    return text


def save(root):
    root=Path(root);out=root/'outputs/classification'/NAME;records=collect(root);(root/'THREE_BALL_JOINT_COMPARISON.md').write_text(render(root))
    rows=[]
    for r in records:
        for part,m in r['metrics'].items():
            row={'run':r['run'],'method':r['fit_spec']['method'],'seed':r['fit_spec']['seed'],'Training_count':r['fit_spec']['Training_count'],'partition':part,'selected_epoch':r['selected_epoch'],'stopped_epoch':r['stopped_epoch'],'accuracy':m['accuracy'],'balanced_accuracy':m['balanced_accuracy'],'macro_f1':m['macro_f1']}
            for c,label in enumerate(['pick','handoff']):
                for key in ['recall','precision','f1']:row[label+'_'+key]=m[key][c]
            rows.append(row)
    if rows:
        with (out/'per_class_comparison.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    if len(records)==45 and all('Testing' in r['metrics'] for r in records):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(11,4.3))
        for ax,part in zip(axes,['Validation','Testing']):
            for method,label,color in [('nets','NETS-style joint','#5d6878'),('ours','Previous single joint','#246cac'),('three_ball','Three Ball joint','#25845e')]:
                ns=[28,58,140,281,565];values=[[r['metrics'][part]['balanced_accuracy']*100 for r in records if r['fit_spec']['method']==method and r['fit_spec']['Training_count']==n] for n in ns]
                ax.errorbar(ns,[statistics.mean(x) for x in values],yerr=[statistics.stdev(x) for x in values],marker='o',capsize=3,label=label,color=color)
            ax.set_title(part);ax.set_xlabel('Labeled Training scenes');ax.set_ylabel('Balanced accuracy (%)');ax.grid(alpha=.2)
        axes[0].legend(fontsize=8);fig.suptitle('Matched joint label-budget comparison · three paired seeds');fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=160);fig.savefig(out/'learning_curves.pdf');plt.close(fig)
        paired=[]
        for n in [28,58,140,281,565]:
            for reference in ['nets','ours']:
                for part in ['Validation','Testing']:
                    deltas=[]
                    for seed in [42,7,123]:
                        a=next(r['metrics'][part]['balanced_accuracy'] for r in records if r['fit_spec']['method']=='three_ball' and r['fit_spec']['Training_count']==n and r['fit_spec']['seed']==seed)
                        b=next(r['metrics'][part]['balanced_accuracy'] for r in records if r['fit_spec']['method']==reference and r['fit_spec']['Training_count']==n and r['fit_spec']['seed']==seed);deltas.append(a-b)
                    paired.append({'Training_count':n,'reference':reference,'partition':part,'paired_differences':deltas,'mean_difference':statistics.mean(deltas),'sample_SD':statistics.stdev(deltas)})
        (out/'paired_differences.json').write_text(json.dumps(paired,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--audit',action='store_true');args=parser.parse_args();root=Path(__file__).resolve().parents[2]
    if args.audit:audit(root)
    save(root)
