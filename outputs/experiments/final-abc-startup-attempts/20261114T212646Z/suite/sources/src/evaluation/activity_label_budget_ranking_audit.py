"""Post-hoc threshold-free ranking and saved-feature drift diagnostics; no refitting."""
import json
from pathlib import Path
import statistics
import torch
from src.data.movement_pairs import file_hash


def ranking_metrics(labels,scores):
    if set(labels.tolist())!={0,1}:raise ValueError('Both classes required')
    if not torch.isfinite(scores).all():raise ValueError('Finite scores required')
    positive=scores[labels==1];negative=scores[labels==0]
    auc=float(((positive[:,None]>negative[None,:]).double()+.5*(positive[:,None]==negative[None,:]).double()).mean())
    order=torch.argsort(scores,descending=True);ordered=scores[order];truth=labels[order]
    tp=0;fp=0;ap=0.;i=0;total=int(labels.sum())
    while i<len(ordered):
        j=i+1
        while j<len(ordered) and ordered[j]==ordered[i]:j+=1
        hits=int(truth[i:j].sum());tp+=hits;fp+=j-i-hits
        ap+=hits/total*tp/(tp+fp);i=j
    return {'ROC_AUC':auc,'average_precision':ap,'positive_prevalence':float(labels.float().mean())}


def run(root):
    root=Path(root);out=root/'outputs/classification/activity-nets-language-label-budget-2026-11-01';dest=out/'diagnostics'
    protocol={'scope':'Posthocextension: saved-logit ROC-AUC/AP and savedfeaturedrift; complementarydiagnostics, not replacement primarymetric',
        'thresholds_changed':False,'models_refitted':False,'Testing_checkpoint_selection':False,
        'score':'handofflogit minus picklogit; tie-awarepairROC_AUC and tie-groupedaverageprecision',
        'reason':'Distinguishranking/discrimination from the fixedargmaxclass-recall operatingtradeoff; no new threshold chosen'}
    (dest/'ranking_addendum_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    saved=root/'outputs/checkpoints/classification/activity-nets-language-label-budget-2026-11-01'
    schedule=json.loads((out/'schedule.json').read_text());values=[];hashes={}
    for spec in schedule:
        p=saved/'fits'/spec['fit_id'];ev=torch.load(p/'evaluation.pt',map_location='cpu',weights_only=True);test=torch.load(p/'Testing.pt',map_location='cpu',weights_only=True)
        for part,data in [('Validation',ev['data']['Validation']),('Testing',test)]:
            score=data['logits'][:,1]-data['logits'][:,0]
            values.append({'fit_id':spec['fit_id'],'method':spec['method'],'seed':spec['seed'],'Training_count':spec['Training_count'],'partition':part,**ranking_metrics(data['labels'],score)})
        for path in [p/'evaluation.pt',p/'Testing.pt']:hashes[str(path.relative_to(root))]=file_hash(path)
    summary=[]
    for part in ('Validation','Testing'):
        for n in (28,58,140,281,565):
            for method in ('nets','ours'):
                rows=[r for r in values if r['partition']==part and r['Training_count']==n and r['method']==method]
                summary.append({'partition':part,'Training_count':n,'method':method,'ROC_AUC_mean':statistics.mean(r['ROC_AUC'] for r in rows),'AP_mean':statistics.mean(r['average_precision'] for r in rows),'values':rows})
    initial_path=saved/'initial_features.pt';initial=torch.load(initial_path,map_location='cpu',weights_only=True)['ours'];hashes[str(initial_path.relative_to(root))]=file_hash(initial_path)
    reference_path=root/'outputs/checkpoints/classification/activity-v2-temporal-team-testing-2026-10-31/B__head_only.pt'
    reference_result=json.loads((root/'outputs/classification/activity-v2-temporal-team-testing-2026-10-31/B__head_only.json').read_text())
    assert file_hash(reference_path)==reference_result['evaluation_sha256'];reference=torch.load(reference_path,map_location='cpu',weights_only=True);hashes[str(reference_path.relative_to(root))]=file_hash(reference_path)
    drift=[]
    for seed in (42,7,123):
        p=saved/'fits'/f'ours-seed{seed}-pct100';ev=torch.load(p/'evaluation.pt',map_location='cpu',weights_only=True);test=torch.load(p/'Testing.pt',map_location='cpu',weights_only=True);row={'seed':seed}
        for part,data,before in [('Training_selected',ev['data']['Training_selected'],initial),('Testing',test,reference['features'])]:
            if part=='Testing':assert data['rows']==reference['selections']
            after=data['features'];std=ev['std'];z=(after-ev['mean'])/std
            row[part]={'standardized_feature_shift_RMS':float(((after-before)/std).square().mean().sqrt()),
                'standardized_mean_shift_RMS':float(z.mean(0).square().mean().sqrt()),'standardized_feature_RMS':float(z.square().mean().sqrt()),
                'raw_feature_shift_RMS':float((after-before).square().mean().sqrt()),
                'absolute_logit_margin_mean':float((data['logits'][:,1]-data['logits'][:,0]).abs().mean())}
        row['head_weight_norm']=float(ev['head_state']['weight'].norm());drift.append(row)
    (dest/'ranking_and_drift.json').write_text(json.dumps({'protocol':protocol,'summary':summary,'feature_drift':drift,'source_hashes':hashes,'new_model_forwards':0,'optimizer_steps':0},indent=2)+'\n')
    text='\n## Additional exploratory ranking audit: no threshold changes\n\nThese diagnostics were added after examining the class-recall trade-off. They complement, and do not replace, the predeclaredbalanced-accuracy results. ROC-AUC measures whether handoffs tend to receive higher scores than picks; averageprecision(AP) summarizes handoff precision-recall ranking. Scores are rawlogitdifferences, not calibrated probabilities. No threshold/epoch/model was chosen usingTesting.\n\n| Training scenes | NETS Testing ROC-AUC | Ours Testing ROC-AUC | NETS handoff AP | Ours handoff AP |\n|---|---:|---:|---:|---:|\n'
    for n in (28,58,140,281,565):
        a=next(r for r in summary if r['partition']=='Testing' and r['Training_count']==n and r['method']=='nets');b=next(r for r in summary if r['partition']=='Testing' and r['Training_count']==n and r['method']=='ours')
        text+=f"| {n} | {a['ROC_AUC_mean']:.3f} | {b['ROC_AUC_mean']:.3f} | {a['AP_mean']:.3f} | {b['AP_mean']:.3f} |\n"
    text+='\nAt5%,ours also has higherROC-AUC in all3Testingpairs, so its gain is not explained solely by predicting handoffs more often; nevertheless its precision ispoor. At50%,ours has higherROC-AUC andAP in all3Testingpairs even though its fixedargmaxbalancedaccuracy is lower onaverage. This indicates useful score ranking combined with a different operatingtradeoff. It does NOT establish that a Validation-only calibration procedure will beatNETS; that requires a separatelylockedexperiment. At25%,NETS ranking andBACC bothlead, so notallgaps are merelythreshold effects.\n\n'
    text+='Featuredrift: seed123 does not have uniquelyexploding standardizedfeatures; its TestingfeatureRMS is1.06 versus1.47/1.13 for42/7. Its mean absolutelogitmargin is2.91 versus8.34/5.56, and its handoffROC-AUC .791 versus .931/.922. The selectedseed123model discriminates less effectively; no normalizationcorruption or unusuallylarge featuredrift is demonstrated. These associations do not identify which jointlytrainedcomponent/randomfactor caused the weakness.\n'
    report=root/'NETS_VS_LANGUAGE_RESULTS_INVESTIGATION.md';base=report.read_text().split('\n## Additional exploratory ranking audit:')[0];report.write_text(base+text)
    for path,h in hashes.items():assert file_hash(root/path)==h,path
    print('RANKING_AND_DRIFT_AUDIT_COMPLETE; no new models/thresholds')


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
