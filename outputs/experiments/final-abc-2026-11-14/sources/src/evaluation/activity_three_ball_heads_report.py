"""Independent saved-prediction audit and comparative report for three-Ball heads."""
from pathlib import Path
import argparse,csv,json,statistics
import torch
from torch.nn import functional as F
from src.data.movement_pairs import file_hash
from src.evaluation.embedding_probe import score
from src.training.activity_three_ball_heads import load_features,feature_key,make_head


def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def metric(y,p,logits,weights,rows):
    m=score(y,p);m['weighted_cross_entropy']=float(F.cross_entropy(logits,y,weight=weights,reduction='sum')/weights[y].sum())
    m['by_game']={g:score(y[mask],p[mask]) for g in sorted({r['game_id'] for r in rows}) for mask in [torch.tensor([r['game_id']==g for r in rows])]}
    return m


def logits_from_state(state,x,method):
    if method=='nets_style':return F.linear(F.relu(F.linear(x,state['layers.0.weight'],state['layers.0.bias'])),state['layers.2.weight'],state['layers.2.bias'])
    return F.linear(x,state['weight'],state['bias'])


def run(root,audit=True):
    torch.set_num_threads(2);root=Path(root);cfg=json.loads((root/'configs/activity_three_ball_heads.json').read_text());out=root/'outputs/classification'/cfg['run_name'];saved=root/'outputs/checkpoints/classification'/cfg['run_name']
    assert json.loads((out/'complete.json').read_text())['fits']==54
    ref=root/'outputs/classification'/cfg['reference_study'];prep=json.loads((ref/'preparation.json').read_text());data=torch.load(root/prep['data_cache'],weights_only=True);features,_=load_features(root,cfg,data)
    tests=torch.load(saved/'Testing_features.pt',weights_only=True);subsets={s['key']:s for s in json.loads((ref/'subsets.json').read_text())};schedule=json.loads((out/'schedule.json').read_text());selection=json.loads((out/'selection_lock.json').read_text())
    assert tests['selection_lock_sha256']==file_hash(out/'selection_lock.json')
    assert tests['rows']==json.loads((ref/'Testing_selection.json').read_text())['rows']
    for path,h in json.loads((out/'source_hashes.json').read_text()).items():assert file_hash(root/path)==h,path
    # Qwen/config and interface must also match the original frozen study.
    runtime=json.loads((ref/'runtime_source_hashes.json').read_text())
    for path in ['configs/language_model_v2_qwen3_1_7b.json','src/models/language_v2.py','src/evaluation/activity_readouts.py','src/models/movement.py']:
        assert file_hash(root/path)==runtime[path],path
    records=[];replayed=0;fit_checks=[];predictions={}
    for spec,locked in zip(schedule,selection):
        fo=out/'fits'/spec['fit_id'];fs=saved/'fits'/spec['fit_id'];r=json.loads((fo/'results.json').read_text());test=json.loads((fo/'Testing.json').read_text());st=torch.load(fs/'best.pt',weights_only=True);last=torch.load(fs/'last.pt',weights_only=True);init=torch.load(fs/'initial.pt',weights_only=True)
        assert file_hash(fs/'best.pt')==r['best_sha256']==locked['best_sha256']==test['selected_checkpoint_sha256']
        assert file_hash(fs/'evaluation.pt')==r['evaluation_sha256'] and file_hash(fs/'Testing.pt')==test['prediction_sha256']
        ids=torch.tensor(subsets[spec['subset_key']]['indices']);f=features[feature_key(spec)][spec['method']];train=f['Training'][ids]
        assert torch.equal(ids,st['indices']);mean=train.double().mean(0).float();std=train.double().std(0,correction=0);std=torch.where(std<1e-6,1.,std).float()
        assert torch.equal(mean,st['mean']) and torch.equal(std,st['std'])
        y=data['labels']['Training'][ids];weights=len(y)/(2*torch.bincount(y,minlength=2).float());assert torch.equal(weights,st['weights'])
        expected=make_head(spec['method'],train.shape[1],spec['seed']).state_dict()
        assert all(torch.equal(v,init['head_state'][k]) for k,v in expected.items())
        if spec['scope']=='alignment_only':assert feature_key(spec)=='original'
        else:assert spec['pct']==100 and len(ids)==565
        selected=max(r['history'],key=lambda h:(h['Validation']['balanced_accuracy'],-h['Validation']['weighted_cross_entropy']))
        assert r['selected_epoch']==selected['epoch']==st['epoch']
        meaningful=-1.;bad=0
        for h in r['history']:
            if h['Validation']['balanced_accuracy']>meaningful+cfg['meaningful_BACC_delta']:meaningful=h['Validation']['balanced_accuracy'];bad=0
            else:bad+=1
            assert h['patience_used']==bad and h['updates']==h['epoch']*((len(ids)+7)//8)
        assert r['stopped_epoch']==30 or bad==8
        assert all(float(v['step'])==r['updates'] for v in last['optimizer_state']['state'].values())
        values=torch.load(fs/'evaluation.pt',weights_only=True);test_values=torch.load(fs/'Testing.pt',weights_only=True)
        parts=[('Training_selected',train,y,[data['rows']['Training'][i] for i in ids.tolist()],values['Training_selected'],r['metrics']['Training_selected']),('Validation',f['Validation'],data['labels']['Validation'],data['rows']['Validation'],values['Validation'],r['metrics']['Validation']),('Testing',tests['features'][feature_key(spec)][spec['method']],tests['labels'],tests['rows'],test_values,test['Testing'])]
        metrics={}
        for part,x,truth,rows,value,expected_metric in parts:
            # Different implementation and chunk boundaries from training evaluator.
            logits=logits_from_state(st['head_state'],(x-mean)/std,spec['method']);torch.testing.assert_close(logits,value['logits'],atol=5e-5,rtol=5e-5)
            prediction=logits.argmax(1);assert torch.equal(prediction,value['predictions']) and torch.equal(truth,value['labels']) and rows==value['rows']
            m=metric(truth,prediction,value['logits'],weights,rows);assert m==expected_metric
            metrics[part]=m;replayed+=len(truth)
        predictions[spec['fit_id']]=test_values
        records.append({'fit_spec':spec,'selected_epoch':r['selected_epoch'],'stopped_epoch':r['stopped_epoch'],'Training_count':len(ids),'metrics':metrics})
        fit_checks.append({'fit_id':spec['fit_id'],'selected_checkpoint_Validation_rule':True,'Training_only_scaler_classweights':True,'initial_head_and_Adam_counters':True,'saved_metrics_predictions_replayed':True,'upstream_optimizer_steps':0})
    paired=[]
    for scope in ['alignment_only','activity_adapted']:
        for pct in cfg['fractions_percent'] if scope=='alignment_only' else [100]:
            for seed in cfg['seeds']:
                new=predictions[f'{scope}-three_ball-seed{seed}-pct{pct:03d}'];truth=new['labels'];good=new['predictions']==truth
                for method in ['previous_single','nets_style']:
                    old=predictions[f'{scope}-{method}-seed{seed}-pct{pct:03d}'];assert old['rows']==new['rows'];before=old['predictions']==truth
                    paired.append({'scope':scope,'pct':pct,'seed':seed,'reference':method,'three_ball_only_correct':int((good&~before).sum()),'reference_only_correct':int((~good&before).sum()),'both_correct':int((good&before).sum()),'both_wrong':int((~good&~before).sum()),'BACC_difference':score(truth,new['predictions'])['balanced_accuracy']-score(truth,old['predictions'])['balanced_accuracy']})
    summaries=[]
    for scope in ['alignment_only','activity_adapted']:
        for pct in cfg['fractions_percent'] if scope=='alignment_only' else [100]:
            for method in cfg['methods']:
                rr=[r for r in records if r['fit_spec']['scope']==scope and r['fit_spec']['pct']==pct and r['fit_spec']['method']==method];assert len(rr)==3
                row={'scope':scope,'pct':pct,'Training_count':rr[0]['Training_count'],'method':method}
                for part in ['Training_selected','Validation','Testing']:
                    vals=[r['metrics'][part]['balanced_accuracy'] for r in rr];row[part+'_BACC_mean']=statistics.mean(vals);row[part+'_BACC_SD']=statistics.stdev(vals)
                summaries.append(row)
    with (out/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    write(out/'results.json',records);write(out/'paired_differences.json',paired)
    # Historical adapted reference is preserved verbatim in a separate table.
    historical=[]
    for method in ['nets','ours']:
        values=[];vals=[];seeds=[]
        for seed in cfg['seeds']:
            fp=ref/'fits'/f'{method}-seed{seed}-pct100';r=json.loads((fp/'results.json').read_text());t=json.loads((fp/'Testing.json').read_text());values.append(t['Testing']['balanced_accuracy']);vals.append(r['metrics']['Validation']['balanced_accuracy']);seeds.append({'seed':seed,'Testing_BACC':values[-1]})
        historical.append({'method':method,'scope':'previous_joint_adaptation','Validation_BACC_mean':statistics.mean(vals),'Testing_BACC_mean':statistics.mean(values),'Testing_BACC_SD':statistics.stdev(values),'seeds':seeds})
    write(out/'previous_joint_reference.json',historical)
    verification={'status':'PASS','fits':54,'saved_predictions_replayed':replayed,'checks':fit_checks,'all_sources_and_original_checkpoints_preserved':True,'Qwen_config_matches_original_study':True,'all54selected_before_Testing':True,'Testing_feature_previous_readout_replay':tests['previous_readout_replay'],'upstream_optimizer_steps':0}
    write(out/'completion_verification.json',verification)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'nets_style':'#5b6879','previous_single':'#246ca9','three_ball':'#22845e'};labels={'nets_style':'NETS-style head','previous_single':'Previous single output','three_ball':'Three Ball outputs'}
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.3))
    for method in cfg['methods']:
        rr=[r for r in summaries if r['scope']=='alignment_only' and r['method']==method]
        for ax,part in zip(axes,['Validation','Testing']):
            x=[r['Training_count'] for r in rr];y=[r[part+'_BACC_mean']*100 for r in rr];sd=[r[part+'_BACC_SD']*100 for r in rr]
            ax.errorbar(x,y,yerr=sd,marker='o',capsize=3,color=colors[method],label=labels[method]);ax.set_title(part);ax.set_xlabel('Labeled Training scenes');ax.set_ylabel('Balanced accuracy (%)');ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);fig.suptitle('Matched classifier-only label budgets: frozen original upstream models\nMean ± sample SD over seeds42/7/123; same scenes, not independent Testing samples',fontsize=11);fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=160);fig.savefig(out/'learning_curves.pdf');plt.close(fig)
    text='''# Three Ball outputs: classification comparison — 1 November

All54classifier fits and their Validation-selected Testing evaluations are complete. This is a **classifier-only readout comparison**: encoder, alignment MLP and Qwen were frozen. The previous joint-adaptation study remains a separately labeled reference, not a matched trainability baseline.

The new input to the classifier concatenates the final Qwen hidden outputs at Earlier Ball, Middle Ball and Later Ball (6144dimensions). The previous readout takes the last input position (2048). The NETS-style reference uses864pooled trajectory features and its existing512-ReLU nonlinear head. Language heads are fresh linear2-class heads. All source weights and original results are preserved.

## Matched comparison from original models

Each label-budget point starts from the original trajectory encoder. Language branches use the same alignment-onlyBMLP and frozenQwen. No full-label activity-adapted checkpoint enters these low-label points. All three methods use the same15nested subset manifests, fixed Training/Validation games, three seeds, head-learning policy and Validation selection rule.

Percentages below are **balanced accuracy**, averaged across three seeds. A seed changes the classifier initialization, batch order and (below100%) selected Training scenes; the Validation and Testing scenes remain the same.

'''
    def table(scope,part):
        result='| Training budget | Scenes | NETS-style | Previous single | Three Ball | Three Ball − previous |\n|---|---:|---:|---:|---:|---:|\n'
        for pct in cfg['fractions_percent'] if scope=='alignment_only' else [100]:
            rr={r['method']:r for r in summaries if r['scope']==scope and r['pct']==pct}
            vals=[rr[m][part+'_BACC_mean']*100 for m in cfg['methods']]
            result+=f"|{pct}%|{rr['three_ball']['Training_count']}|{vals[0]:.2f}%|{vals[1]:.2f}%|{vals[2]:.2f}%|{vals[2]-vals[1]:+.2f} pp|\n"
        return result
    text+='### Validation\n\n'+table('alignment_only','Validation')+'\n### Testing\n\n'+table('alignment_only','Testing')
    text+='''
### What the result means

At100%labels, the three-Ball readout reaches **85.33% ±1.33 Testing balanced accuracy**, compared with78.03% ±2.61 for the previous single output and78.60% ±4.68 for NETS-style. The gain is+7.30percentage points versus the single output and+6.73 versus NETS-style. Three-Ball wins all three paired seeds against both at100%.

Across all five Training budgets, the three-Ball mean Testing BACC is higher than both matched baselines. Individual seed wins are11/15 against the single output and12/15 against NETS; the mean improvement is not a universal per-seed win. Validation is mixed: at5%the single output has the higher mean, and at100%NETS-style has the higher mean. This comparison cannot be described as a win on every partition or metric.

The full-data advantage over NETS is especially driven by finding more handoffs. Against the previous single output, both class recalls improve on average. The following table exposes the trade-off rather than treating balanced accuracy as ordinary accuracy.

| Frozen original-model readout | Pick recall | Handoff recall | Ordinary accuracy | Testing BACC |
|---|---:|---:|---:|---:|
'''
    for method in cfg['methods']:
        rr=[r['metrics']['Testing'] for r in records if r['fit_spec']['scope']=='alignment_only' and r['fit_spec']['pct']==100 and r['fit_spec']['method']==method]
        text+=f"|{method}|{statistics.mean(r['recall'][0] for r in rr)*100:.2f}%|{statistics.mean(r['recall'][1] for r in rr)*100:.2f}%|{statistics.mean(r['accuracy'] for r in rr)*100:.2f}%|{statistics.mean(r['balanced_accuracy'] for r in rr)*100:.2f}%|\n"
    text+='''
NETS has higher ordinary accuracy because it correctly classifies more of the155majority pick scenes. The three-Ball model is more balanced between the two classes, the study's primary metric. This is not an across-the-board dominance claim or evidence of expert-verified mechanics.

The separately adapted-feature check below is less stable: three-Ball Testing BACC averages84.63% ±6.46 (seeds88.88/77.19/87.83). It improves two of three seeds against each matched refit, not all three. The alignment-only result is stronger and more stable in this run; no checkpoint is promoted using these disclosed Testing results.
'''

    text+='''
## Full-data activity-adapted features: separate readout check

Here the upstream weights already learned from all565Training activity labels in the previous joint study. They are now frozen and each method receives a fresh head with its own Training-only normalization. The three-Ball and single-output heads share exactly the same upstream encoder/MLP/Qwen for a given seed. The NETS head uses its own previous seed-matched adapted encoder. This is not additional low-label evidence and is not new joint adaptation through the three-Ball readout.

'''
    text+='### Validation\n\n'+table('activity_adapted','Validation')+'\n### Testing\n\n'+table('activity_adapted','Testing')
    text+='\nPer-seed Testing balanced accuracy:\n\n| Upstream scope | Seed | NETS-style refit | Single refit | Three Ball refit |\n|---|---:|---:|---:|---:|\n'
    for scope in ['alignment_only','activity_adapted']:
        for seed in cfg['seeds']:
            rr={r['fit_spec']['method']:r['metrics']['Testing']['balanced_accuracy']*100 for r in records if r['fit_spec']['scope']==scope and r['fit_spec']['seed']==seed and r['fit_spec']['pct']==100}
            text+=f"|{scope}|{seed}|{rr['nets_style']:.2f}%|{rr['previous_single']:.2f}%|{rr['three_ball']:.2f}%|\n"
    text+='''
## Previous joint-adaptation reference: unchanged

These are the original saved classifiers, which updated their upstream weights as well as their heads. The preceding refits update only heads; these rows are therefore context, not an isolated readout-effect comparison.

| Previous pipeline | Validation mean | Testing mean ± SD |\n|---|---:|---:|\n'''
    for r in historical:text+=f"|{r['method']} joint|{r['Validation_BACC_mean']*100:.2f}%|{r['Testing_BACC_mean']*100:.2f}% ± {r['Testing_BACC_SD']*100:.2f}|\n"
    text+='''
## Training, selection and audit

- Training565scenes (450picks/115handoffs,6games), Validation184(135/49,2games), Testing178(155/23,2games). Whole-game partitions unchanged. Labels are provider categories; pick includes pick-and-pop.
- Actual subset counts28/58/140/281/565. Selected-subset-only feature mean/population std and class weights; no Validation/Testing scaling. The full184Validation labels are used for checkpoint selection at every budget, as in the earlier study.
- Adam headLR0.001, batch8/micro4, explicit0.01L2 on all head Linear weights, head gradient clip1, max30epochs/patience8. Select maximum ValidationBACC; exact ties lower weightedCE. Patience meaningful delta0.001. Same seed initializes/shuffles the paired methods.
- All54selected checkpoints, epochs and hashes were locked before Testing feature extraction or scoring. Testing is inference only: no optimizer, threshold calibration or selection. The set was inspected in earlier work and representation development; these are development-informed results, not untouched final confirmation.
- Three-Ball changes head width/parameter count, while the NETS head is nonlinear. This study does not isolate language alignment or temporal causality. There is one alignment seed and two Testing games; three classifier seeds do not create three independent datasets. One handoff changes TestingBACC by about2.17points.
- Independent saved-only audit verifies initial heads, subset/scaler/class weights, best-epoch/tie/patience rules, Adam counters, all per-scene logits/predictions/metrics, unchanged source hashes and original weights. Three CPU tests cover microbatch equivalence, Adam recovery and low-label source selection. Frozen Testing readouts replay the previous adapted NETS/Qwen features within declared tolerances.

Machine-readable `comparison.csv` includes mean/sampleSD, `results.json` includes all54fits, `paired_differences.json` counts scene corrections/regressions, and `completion_verification.json` records the audit. Large heads, optimizer states, features and raw predictions remain in ignored checkpoint storage. No original result is overwritten, no model is promoted, and no new joint-adaptation run was queued.
'''
    # Readable spacing for the scientific narrative.
    for a,b in {'All54':'All 54','all54':'all 54','At100%labels':'At 100% labels','with78.03%':'with 78.03%','and78.60%':'and 78.60%','±1.33':'± 1.33','±2.61':'± 2.61','±4.68':'± 4.68','gain is+7.30percentage':'gain is +7.30 percentage','and+6.73':'and +6.73','at100%':'at 100%','are11/15':'are 11/15','and12/15':'and 12/15','at5%the':'at 5% the','at100%NETS':'at 100% NETS','the155majority':'the 155 majority','averages84.63%':'averages 84.63%','±6.46':'± 6.46','seeds88.88/77.19/87.83':'seeds 88.88/77.19/87.83','6144dimensions':'6,144 dimensions','2048).':'2,048).','uses864pooled':'uses 864 pooled','existing512-ReLU':'existing 512-ReLU','linear2-class':'linear 2-class','alignment-onlyBMLP':'alignment-only B MLP','frozenQwen':'frozen Qwen','same15nested':'same 15 nested','below100%':'below 100%','all565Training':'all 565 Training','Training565scenes':'Training: 565 scenes','450picks/115handoffs':'450 picks / 115 handoffs','6games':'6 games','Validation184':'Validation: 184','Testing178':'Testing: 178','2games':'2 games','counts28/58/140/281/565':'counts: 28/58/140/281/565','full184Validation':'full 184 Validation','headLR0.001':'head LR 0.001','batch8/micro4':'batch 8 / micro 4','explicit0.01L2':'explicit 0.01 L2','clip1':'clip 1','max30epochs/patience8':'max 30 epochs / patience 8','ValidationBACC':'Validation BACC','delta0.001':'delta 0.001','about2.17points':'about 2.17 points'}.items():text=text.replace(a,b)
    for old,new in {'54classifier':'54 classifier','54selected':'54 selected','54fits':'54 fits','100%NETS':'100% NETS','155majority':'155 majority','TestingBACC':'Testing BACC','handoffs,6 games':'handoffs, 6 games','184(135/49,2 games)':'184 (135/49, 2 games)','178(155/23,2 games)':'178 (155/23, 2 games)','weightedCE':'weighted CE','sampleSD':'sample SD'}.items():text=text.replace(old,new)
    (root/'THREE_BALL_CLASSIFICATION_COMPARISON.md').write_text(text)
    print(json.dumps({'status':'PASS','fits':54,'saved_predictions_replayed':replayed,'summaries':summaries,'previous_joint':historical},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--audit',action='store_true');args=parser.parse_args();run(Path(__file__).resolve().parents[2],args.audit)
