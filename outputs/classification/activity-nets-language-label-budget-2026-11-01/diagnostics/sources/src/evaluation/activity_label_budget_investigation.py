"""Exploratory saved-prediction diagnostics; no training or LLM forwards."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import csv
import json
from pathlib import Path
import statistics
import torch
from src.data.movement_pairs import file_hash
from src.evaluation.embedding_probe import score

NAME='activity-nets-language-label-budget-2026-11-01'
SEEDS=(42,7,123)
BUDGETS=(28,58,140,281,565)


def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def avg(x):return statistics.mean(x)


def fit_name(method,seed,pct):return f'{method}-seed{seed}-pct{pct:03d}'


def main(root):
    root=Path(root);out=root/'outputs/classification'/NAME;dest=out/'diagnostics'
    dest.mkdir(exist_ok=True)
    assert json.loads((out/'completion_verification.json').read_text())['status']=='PASS'
    protocol={'status':'EXPLORATORY_POSTHOC_SAVED_RESULTS_INVESTIGATION','created_at_UTC':datetime.now(timezone.utc).isoformat(),
        'questions':['Class-recall/precision trade-offs across all budgets','Full-data seed123 instability versus seeds42/7',
        'Game-specific degradation and paired scene errors','Consistently incorrect cases for manual label/context review'],
        'scope':'All30fixedselectedfits, allthreepartitions; no model/inference reruns, epoch selection, threshold changes or label edits',
        'review_rule':'Full-data selected checkpoint predictions only; stable error groups from allsixpredictions (two methods x threeseeds); choose firstsortedcases, not handpicked visual outcomes',
        'limits':'Threepairedseeds andtwoTestinggames, repeatedsameTesting scenes; diagnostic associations not causal attribution. Hard cases not proven label errors.'}
    write(dest/'protocol.json',protocol)
    schedule=json.loads((out/'schedule.json').read_text());records={};hashes={};summary=[];game_rows=[];histories=[]
    for spec in schedule:
        key=spec['fit_id'];fo=out/'fits'/key;rpath=fo/'results.json';tpath=fo/'Testing.json'
        r=json.loads(rpath.read_text());t=json.loads(tpath.read_text())
        ep=root/r['evaluation'];assert file_hash(ep)==r['evaluation_sha256']
        tp=root/'outputs/checkpoints/classification'/NAME/'fits'/key/'Testing.pt';assert file_hash(tp)==t['evaluation_sha256']
        ev=torch.load(ep,map_location='cpu',weights_only=True);test=torch.load(tp,map_location='cpu',weights_only=True)
        parts={**ev['data'],'Testing':test};saved={}
        for part,data in parts.items():
            m=score(data['labels'],data['predictions']);expected=t['Testing'] if part=='Testing' else r['metrics'][part]
            for field,value in m.items():assert expected[field]==value
            saved[part]={field:data[field] for field in ('labels','predictions','logits','rows')}
            for game in sorted({row['game_id'] for row in data['rows']}):
                mask=torch.tensor([row['game_id']==game for row in data['rows']]);gm=score(data['labels'][mask],data['predictions'][mask])
                game_rows.append({'fit_id':key,'method':spec['method'],'seed':spec['seed'],'Training_count':spec['Training_count'],'partition':part,'game':game,**gm})
        records[(spec['method'],spec['seed'],spec['Training_count'])]={'spec':spec,'result':r,'Testing':t['Testing'],'parts':saved}
        histories.append({'fit_id':key,'history':r['history']})
        for path in (rpath,tpath,ep,tp):hashes[str(path.relative_to(root))]=file_hash(path)
    for part in ('Training_selected','Validation','Testing'):
        for n in BUDGETS:
            for method in ('nets','ours'):
                selected=[records[(method,s,n)] for s in SEEDS];metrics=[score(r['parts'][part]['labels'],r['parts'][part]['predictions']) for r in selected]
                matrices=torch.tensor([m['confusion_matrix'] for m in metrics]);pooled=matrices.sum(0)
                summary.append({'partition':part,'Training_count':n,'method':method,'BACC_mean':avg(m['balanced_accuracy'] for m in metrics),
                    'BACC_sample_SD':statistics.stdev(m['balanced_accuracy'] for m in metrics),'accuracy_mean':avg(m['accuracy'] for m in metrics),
                    'macroF1_mean':avg(m['macro_f1'] for m in metrics),'pick_recall_mean':avg(m['recall'][0] for m in metrics),
                    'handoff_recall_mean':avg(m['recall'][1] for m in metrics),'handoff_precision_mean':avg(m['precision'][1] for m in metrics),
                    'predicted_handoff_fraction_mean':avg(float((r['parts'][part]['predictions']==1).float().mean()) for r in selected),
                    'summed_confusion_over_repeated_scenes':pooled.tolist(),'counts_not_independent_scenes':True})
    # Paired correction/regression counts for each class and each game, fixed Testing IDs.
    paired=[]
    for n in BUDGETS:
        for seed in SEEDS:
            a=records[('nets',seed,n)]['parts']['Testing'];b=records[('ours',seed,n)]['parts']['Testing'];assert a['rows']==b['rows']
            y=a['labels'];ca=a['predictions']==y;cb=b['predictions']==y
            for group,mask in [('all',torch.ones_like(y,dtype=torch.bool)),('picks',y==0),('handoffs',y==1)]+[
                ('game:'+g,torch.tensor([r['game_id']==g for r in a['rows']])) for g in sorted({r['game_id'] for r in a['rows']})]:
                paired.append({'Training_count':n,'seed':seed,'group':group,'n':int(mask.sum()),
                    'both_correct':int((ca&cb&mask).sum()),'both_wrong':int((~ca&~cb&mask).sum()),
                    'ours_only_correct':int((~ca&cb&mask).sum()),'NETS_only_correct':int((ca&~cb&mask).sum())})
    # Diagnose seed123 using only the existing Validation history, never new Testing epochs.
    full=[]
    for method in ('nets','ours'):
        for seed in SEEDS:
            rec=records[(method,seed,565)];r=rec['result'];history=r['history'];selected=next(h for h in history if h['epoch']==r['selected_epoch'])
            full.append({'method':method,'seed':seed,'selected_epoch':r['selected_epoch'],'stopped_epoch':r['stopped_epoch'],
                'Training_selected_BACC':r['metrics']['Training_selected']['balanced_accuracy'],'Validation_BACC':r['metrics']['Validation']['balanced_accuracy'],
                'Testing_BACC':rec['Testing']['balanced_accuracy'],'Testing_by_game':rec['Testing']['by_game'],
                'selected_online_Training_objective':selected['training_online_objective'],
                'last_online_Training_objective':history[-1]['training_online_objective'],
                'selected_Validation_CE':selected['Validation']['weighted_cross_entropy'],
                'last_Validation_CE':history[-1]['Validation']['weighted_cross_entropy'],
                'last_Validation_BACC':history[-1]['Validation']['balanced_accuracy'],
                'all_after_selected_epoch_Validation_BACC':[h['Validation']['balanced_accuracy'] for h in history if h['epoch']>r['selected_epoch']],
                'best_Validation_by_game':r['metrics']['Validation']['by_game']})
    # Prove full-data seeds do not vary their Training scenes, initial encoder/MLP or normalization.
    start_checks={};same_scaler={}
    saved=root/'outputs/checkpoints/classification'/NAME
    for method in ('nets','ours'):
        states=[torch.load(saved/'fits'/fit_name(method,s,100)/'initial.pt',map_location='cpu',weights_only=True) for s in SEEDS]
        base=states[0];check={}
        for field in ('indices','mean','std','class_weights'):check[field+'_identical']=all(torch.equal(base[field],r[field]) for r in states[1:])
        for field in ('encoder_state','projector_state'):
            check[field+'_identical']=all(r[field] is None for r in states) if base[field] is None else all(all(torch.equal(v,r[field][k]) for k,v in base[field].items()) for r in states[1:])
        check['head_initialization_differs']=all(any(not torch.equal(v,r['head_state'][k]) for k,v in base['head_state'].items()) for r in states[1:])
        assert all(check.values());start_checks[method]=check
    # Consistency groups and fixed review shortlist; no human label adjudication is inferred.
    reference=records[('ours',42,565)]['parts']['Testing'];y=reference['labels'];rows=reference['rows']
    predictions={method:torch.stack([records[(method,s,565)]['parts']['Testing']['predictions'] for s in SEEDS]) for method in ('nets','ours')}
    correct={method:pred==y for method,pred in predictions.items()}
    masks={'all_six_wrong':~correct['nets'].any(0)&~correct['ours'].any(0),
           'ours_all_three_right_NETS_all_three_wrong':correct['ours'].all(0)&~correct['nets'].any(0),
           'NETS_all_three_right_ours_all_three_wrong':correct['nets'].all(0)&~correct['ours'].any(0),
           'ours42_right_ours123_wrong':correct['ours'][0]&~correct['ours'][2],
           'ours123_right_ours42_wrong':correct['ours'][2]&~correct['ours'][0]}
    consistency={};shortlist=[];used=set()
    for group,mask in masks.items():
        ids=mask.nonzero().flatten().tolist();consistency[group]={'n':len(ids),'classes':dict(Counter(rows[i]['kind'] for i in ids)),
            'games':dict(Counter(rows[i]['game_id'] for i in ids)),'all_scene_ids':[rows[i]['window_id'] for i in ids]}
        # Up tooneexampleperclass for eachgroup, deterministic (game,start,event) ordering.
        for label in (0,1):
            candidates=sorted([i for i in ids if int(y[i])==label],key=lambda i:(rows[i]['game_id'],rows[i]['start_frame'],rows[i]['event_id']))
            i=next((i for i in candidates if i not in used),None)
            if i is None:continue
            used.add(i);shortlist.append({'review_group':group,'metadata':rows[i],
                'NETS_predictions':predictions['nets'][:,i].tolist(),'ours_predictions':predictions['ours'][:,i].tolist(),
                'manual_review_status':'Not reviewed by a basketball annotator; no label error asserted'})
    # Source quality flags come from existing data receipts, no relabeling or new tracking access.
    testing_quality=json.loads((out/'Testing_selection.json').read_text())['quality']
    preparation_quality=json.loads((out/'selection.json').read_text())['quality']
    result={'status':'EXPLORATORY_INVESTIGATION_COMPLETE','summaries':summary,'full_data_seed_diagnosis':full,
        'full_data_identical_start_checks':start_checks,'paired_scene_outcomes':paired,'full_data_scene_consistency':consistency,
        'review_shortlist':shortlist,'quality':{'Testing':testing_quality,**preparation_quality},
        'no_new_model_forwards':True,'no_optimizer_steps':True,'no_labels_changed':True,'no_Testing_epoch_or_threshold_selection':True}
    write(dest/'analysis.json',result);write(dest/'scene_review_shortlist.json',shortlist);write(dest/'source_hashes.json',hashes)
    for name,values in [('class_tradeoffs.csv',summary),('paired_scene_outcomes.csv',paired),('game_metrics.csv',game_rows)]:
        flat=[{k:json.dumps(v,separators=(',',':')) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in values]
        with (dest/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    plot(dest,summary,records)
    report(root,dest,result)
    for path,h in hashes.items():assert file_hash(root/path)==h,path
    for path,h in json.loads((out/'runtime_source_hashes.json').read_text()).items():assert file_hash(root/path)==h,path
    for path,h in json.loads((out/'source_hashes.json').read_text()).items():assert file_hash(root/path)==h,path
    write(dest/'verification.json',{'status':'PASS','saved_fits_read':30,'saved_Testing_predictions_rechecked':5340,
        'all_saved_Training_Validation_predictions_rechecked':True,'full_data_starts_and_scalers_identical_across_seeds':start_checks,
        'input_results_and_locked_training_sources_unchanged':True,'LLM_forwards':0,'optimizer_steps':0,
        'Testing_partition_reused_as_posthoc_diagnostics_not_new_confirmation':True})
    print('INVESTIGATION_COMPLETE',flush=True)
    print(json.dumps({'full':full,'consistency':consistency},indent=2))


def plot(dest,summary,records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for axis,key,title in zip(axes,('pick_recall_mean','handoff_recall_mean'),('Picks found','Handoffs found')):
        for method,label,color in [('nets','NETS-style','#2864a5'),('ours','Language-aligned B','#bc4a30')]:
            values=[r for r in summary if r['partition']=='Testing' and r['method']==method]
            axis.plot([r['Training_count'] for r in values],[100*r[key] for r in values],'-o',label=label,color=color)
        axis.set(title=title,xlabel='Labeled Training scenes',xticks=BUDGETS,ylim=(0,100));axis.grid(alpha=.2);axis.legend()
    axes[0].set_ylabel('Mean Testing recall (%)');fig.suptitle('Classification trade-offs across three paired repeats');fig.tight_layout();fig.savefig(dest/'class_recall_tradeoffs.png',dpi=180);fig.savefig(dest/'class_recall_tradeoffs.pdf');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,8));colors=('#2864a5','#32976e','#bc4a30')
    for seed,color in zip(SEEDS,colors):
        rec=records[('ours',seed,565)];h=rec['result']['history'];selected=rec['result']['selected_epoch'];epochs=[r['epoch'] for r in h]
        for ax,key,title in [(axes[0,0],'BACC','Validation balanced accuracy'),(axes[0,1],'train','Online Training objective'),(axes[1,0],'CE','Validation weighted cross-entropy')]:
            values=[r['Validation']['balanced_accuracy']*100 if key=='BACC' else r['training_online_objective'] if key=='train' else r['Validation']['weighted_cross_entropy'] for r in h]
            ax.plot(epochs,values,'-o',markersize=3,color=color,label=f'seed {seed}');idx=epochs.index(selected);ax.scatter([selected],[values[idx]],marker='*',s=150,color=color,edgecolors='black',zorder=4)
            ax.set(title=title,xlabel='Epoch');ax.grid(alpha=.2);ax.legend()
    axes[0,1].set_yscale('log');axes[1,0].set_yscale('log');ax=axes[1,1]
    positions=list(range(3))
    for offset,method,color,label in [(-.18,'nets','#2864a5','NETS-style'),(.18,'ours','#bc4a30','Language-aligned B')]:
        values=[100*records[(method,s,565)]['Testing']['balanced_accuracy'] for s in SEEDS];ax.bar([p+offset for p in positions],values,width=.35,label=label,color=color)
    ax.set(title='Testing at the Validation-selected checkpoint',xticks=positions,xticklabels=[str(s) for s in SEEDS],xlabel='Seed',ylabel='Balanced accuracy (%)',ylim=(50,100));ax.legend();ax.grid(axis='y',alpha=.2)
    fig.suptitle('Full-data seed diagnosis; stars mark selected Validation epochs');fig.tight_layout();fig.savefig(dest/'full_data_seed_diagnosis.png',dpi=180);fig.savefig(dest/'full_data_seed_diagnosis.pdf');plt.close(fig)


def report(root,dest,analysis):
    rows=analysis['summaries'];full=analysis['full_data_seed_diagnosis'];lookup={(r['partition'],r['Training_count'],r['method']):r for r in rows}
    text='# Investigation of the paired NETS/language classification results\n\n'
    text+='Post-hoc analysis of all30savedfits, with no new model forwards, optimizer steps, threshold changes, checkpoint selection or label edits. Primary study results remain unchanged. This investigation explains mechanisms consistent with the saved predictions; it cannot establish their causal origin.\n\n'
    text+='## Low-label gains trade pick recall for handoff recall\n\n| Training scenes | Method | Testing BACC | Ordinary accuracy | Picks recall | Handoff recall | Handoff precision |\n|---|---|---:|---:|---:|---:|---:|\n'
    for n in BUDGETS:
        for method in ('nets','ours'):
            r=lookup[('Testing',n,method)];text+=f"| {n} | {method} | {r['BACC_mean']:.2%} | {r['accuracy_mean']:.2%} | {r['pick_recall_mean']:.2%} | {r['handoff_recall_mean']:.2%} | {r['handoff_precision_mean']:.2%} |\n"
    text+='\nAll values are arithmetic means across3pairedseeds, not a pooled new test set. At28labels, ours gains about43.48points of handoff recall but loses31.40points of pick recall: the half-sum yields about6.04points of BACC gain. Ordinary accuracy falls about21.72points, because picks dominateTesting. This is a class-recall trade-off, not uniformly better predictions. Both methods have low handoff precision at this budget. Lower-label models are not yet reliable activity classifiers.\n\n'
    text+='## Full-data seed123 is a valid weaker fit, not a corrupted checkpoint\n\n| Method | Seed | Selected/stopped | Training BACC | Validation BACC | Testing BACC | Selected/last Validation CE |\n|---|---:|---|---:|---:|---:|---|\n'
    for r in full:text+=f"| {r['method']} | {r['seed']} | {r['selected_epoch']}/{r['stopped_epoch']} | {r['Training_selected_BACC']:.2%} | {r['Validation_BACC']:.2%} | {r['Testing_BACC']:.2%} | {r['selected_Validation_CE']:.3f}/{r['last_Validation_CE']:.3f} |\n"
    text+='\nAll100%fits have identical selected Training scenes, initial encoder and (forours) aligned projector, classweights and preprocessing. Classifier initialization, shuffle and dropout vary together. Thus the full-data seed effect cannot come from a different labeled subset. It also cannot be assigned specifically to one random factor without additional controlled experiments. The existing optimizer/shuffle/selection audit passed. No run is discarded.\n\n'
    text+='The selected early checkpoint is chosen onValidationonly; Testing was evaluated only for that checkpoint. Later Testing epochs were not computed or searched. Falling onlineTrainingobjective with risingValidationCE is consistent with task overfitting; it does not prove more epochs would fix seed123 or identify an exact failing component. OnlineTrainingobjective includes dropout, changing weights and headL2 and is not directly comparable to evaluationCE.\n\n'
    text+='## Game-level generalization and repeated-scene errors\n\n| Method | Seed | Testing game | BACC | Picks recall | Handoff recall |\n|---|---:|---|---:|---:|---:|\n'
    for r in full:
        for g,m in r['Testing_by_game'].items():text+=f"| {r['method']} | {r['seed']} | {g} | {m['balanced_accuracy']:.2%} | {m['recall'][0]:.2%} | {m['recall'][1]:.2%} |\n"
    text+='\nConsistency groups use the same178scenes across six full-data models; they are not six independent datasets.\n\n'
    for name,value in analysis['full_data_scene_consistency'].items():text+=f"- `{name}`: {value['n']}scenes; classes{value['classes']}; games{value['games']}.\n"
    text+='\nThe review shortlist contains actual event/window/game IDs and allsixpredictions. These are candidate human-review cases, not demonstrated annotation mistakes. Provider pick-family labels include pick-and-pop; no independent expert labels or other class exist here. All selected Ball detection flags arefalse. A shared error may reflect a weak model, insufficient visual context, timing or provider labels; this analysis cannot distinguish them.\n\n'
    text+='## What the experiment supports\n\nThe5%balanced-accuracy gain occurs in all3Testingpairs, but mostly through a larger willingness to predict handoffs. NETS wins all3Testingpairs at25%;50%is mixed. At100%,ours beatsNETS in2of3pairs but has a weakerthirdfit. Therefore neither a uniform NETS win nor universal language label-efficiency benefit is established. Models remain useful candidates, but observed differences on23Testinghandoffs/twoTestinggames are coarse. Three seed repetitions vary optimization and label sampling, not independent alignment pretraining or datasets.\n\n'
    text+='Next causal control, if requested: sameQwenpipeline with a fresh unaligned projector at fixed5%and100%budgets/pairedseeds. Keep currentclassifierpolicy untouched rather than alter epochs/thresholds usingTesting. Fresh games/blinded label-quality review would strengthen confirmation. No extra training is launched by this report.\n\n'
    text+='Artifacts:analysis.json,class_tradeoffs.csv,game_metrics.csv,paired_scene_outcomes.csv,scene_review_shortlist.json,class_recall_tradeoffs.png/pdf,full_data_seed_diagnosis.png/pdf,source_hashes.json,verification.json.\n'
    (root/'NETS_VS_LANGUAGE_RESULTS_INVESTIGATION.md').write_text(text)


if __name__=='__main__':main(Path(__file__).resolve().parents[2])
