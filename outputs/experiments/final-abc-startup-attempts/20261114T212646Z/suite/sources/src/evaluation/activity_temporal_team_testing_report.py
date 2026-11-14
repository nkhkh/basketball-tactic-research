"""Saved-only Testing report and independent prediction/scaler/checkpoint replay."""
import argparse
import csv
import json
from pathlib import Path
import torch
from src.data.movement_pairs import file_hash
from src.evaluation.embedding_probe import score

NAME='activity-v2-temporal-team-testing-2026-10-31'
MODELS=('A','B','C','original_v2')
BRANCHES=('head_only','mlp_head','encoder_head','joint')


def audit(root):
    root=Path(root);out=root/'outputs/classification'/NAME
    protocol=json.loads((out/'protocol.json').read_text());lock=json.loads((out/'execution_lock.json').read_text())
    assert lock['protocol_sha256']==file_hash(out/'protocol.json')
    assert json.loads((out/'complete.json').read_text())['branches']==16
    selection=json.loads((out/'selection.json').read_text());rows=selection['rows'];n=len(rows)
    for path,h in {**protocol['source_hashes'],**selection['data_hashes']}.items():assert file_hash(root/path)==h,path
    verified=[]
    for entry in protocol['models']:
        r=json.loads((out/(entry['model']+'__'+entry['branch']+'.json')).read_text())
        assert r['checkpoint_sha256']==entry['checkpoint_sha256']==file_hash(root/entry['checkpoint'])
        assert file_hash(root/r['evaluation'])==r['evaluation_sha256']
        state=torch.load(root/entry['checkpoint'],map_location='cpu',weights_only=True)
        data=torch.load(root/r['evaluation'],map_location='cpu',weights_only=True)
        assert torch.equal(data['mean'],state['mean']) and torch.equal(data['std'],state['std'])
        assert all(torch.equal(v,state['head_state'][k]) for k,v in data['head_state'].items())
        assert data['selections']==rows and len(data['labels'])==n
        labels=torch.tensor([protocol['classes'].index(row['kind']) for row in rows]);assert torch.equal(labels,data['labels'])
        logits=((data['features']-data['mean'])/data['std'])@data['head_state']['weight'].T+data['head_state']['bias']
        torch.testing.assert_close(logits,data['logits'],atol=2e-3,rtol=2e-3)
        pred=logits.argmax(1);assert torch.equal(pred,data['predictions'])
        for key,value in score(labels,pred).items():assert value==r['Testing'][key]
        for g,metric in r['Testing']['by_game'].items():
            mask=torch.tensor([row['game_id']==g for row in rows]);assert score(labels[mask],pred[mask])==metric
        assert r['selected_Validation_epoch']==entry['selected_Validation_epoch'] and r['optimizer_steps']==0
        verified.append({'model':entry['model'],'branch':entry['branch'],'Testing_BACC':r['Testing']['balanced_accuracy'],'predictions_replayed':n})
    receipt={'status':'PASS','branches':verified,'verified_branches':16,'Testing_scenes':n,'predictions_replayed':16*n,
             'lock_checkpoints_scalers_heads_and_sources_preserved':True,'all_Testing_data_hashes_preserved':True,
             'saved_logits_predictions_metrics_and_per_game_metrics_replayed':True,'optimizer_steps':0,'new_gpu_forwards':0}
    (out/'completion_verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('TESTING_SAVED_ONLY_AUDIT_PASS',16*n,'predictions')


def render(root):
    root=Path(root);out=root/'outputs/classification'/NAME
    protocol=json.loads((out/'protocol.json').read_text());text='# Held-out Testing: all16 temporal/team classifiers\n\n'
    text+='Explicitly requested Testing evaluation of the16 existing Validation-selected checkpoints. No training, optimizer steps, checkpoint selection, calibration or normalization fitting on Testing. Geometry is excluded. A/B/C and matchedoriginalV2 each have head_only, mlp_head, encoder_head and joint variants.\n\n'
    sp=out/'selection.json'
    if sp.exists():
        s=json.loads(sp.read_text());c=s['counts'];text+=f"Testing contains **{c['selected']}scenes** from {len(c['by_game'])}games: {c['classes']}. The selection is the same fixed earliest-clean-event-per-possession rule, disjoint from all Training/Validation games. Allbranches use identical178scenes and17observed timestamps/threeH10windows/nine scaled team/Ball vectors. Provider picks includes pick-and-pop; no other class. Ball trajectories are provider-supplied; detection flags false.\n\n"
    text+='Balanced accuracy averages pick recall and handoff recall equally. Class order in confusion matrices is picks,handoffs (rows truth, columns prediction). Each percentage is a point estimate from one trained seed; only23handoffs across twoTestinggames make handoff recall coarse (one scene changes recall by4.35points and overallBACC by2.17points). No significance claim.\n\n'
    text+='| Alignment start | Head only | MLP + head | Encoder + head | Joint |\n|---|---:|---:|---:|---:|\n'
    results={};flat=[]
    for model in MODELS:
        cells=[]
        for branch in BRANCHES:
            p=out/(model+'__'+branch+'.json')
            if p.exists():
                r=json.loads(p.read_text());results[(model,branch)]=r;v=r['Testing'];cells.append(f"{v['balanced_accuracy']:.2%}")
                flat.append({'model':model,'branch':branch,'Validation_BACC':r['Validation']['balanced_accuracy'],
                             'Testing_BACC':v['balanced_accuracy'],'Testing_accuracy':v['accuracy'],
                             'Testing_macro_F1':v['macro_f1'],'Testing_picks_recall':v['recall'][0],
                             'Testing_handoffs_recall':v['recall'][1],'selected_Validation_epoch':r['selected_Validation_epoch']})
            else:cells.append('pending')
        text+='| '+model+' | '+' | '.join(cells)+' |\n'
    text+='\n| Alignment / branch | Validation BACC | Testing BACC | Picks recall | Handoff recall | Macro F1 |\n|---|---:|---:|---:|---:|---:|\n'
    for r in flat:
        text+=f"| {r['model']} / {r['branch']} | {r['Validation_BACC']:.2%} | {r['Testing_BACC']:.2%} | {r['Testing_picks_recall']:.2%} | {r['Testing_handoffs_recall']:.2%} | {r['Testing_macro_F1']:.2%} |\n"
    if len(flat)==16:
        b=results[('B','joint')];orig=results[('original_v2','joint')]
        text+='\nThe previously Validation-leading candidate Bjoint scores **%.2f%%TestingBACC**, compared with %.2f%%Validation and %.2f%%Testing for matchedoriginalV2joint (%+.2fpoints). Its Testing confusion matrix is %s. These are observed comparisons, not a new checkpoint-selection rule; all16original selected checkpoints remain fixed.\n\n' % (100*b['Testing']['balanced_accuracy'],100*b['Validation']['balanced_accuracy'],100*orig['Testing']['balanced_accuracy'],100*(b['Testing']['balanced_accuracy']-orig['Testing']['balanced_accuracy']),b['Testing']['confusion_matrix'])
        text+='All16Testing metrics are now disclosed. Later decisions informed by these scores must treat this Testing split as development evidence; it cannot be described as untouched finalTesting for subsequently changed/full-data models. No model is automatically promoted. This comparison does not isolate temporal ordering from pooling/wording/pretraining, and geometry/NETS comparisons remain deferred.\n\n'
    vp=out/'completion_verification.json'
    if vp.exists():text+='Independent saved-only completion audit **PASS**: all2,848Testing predictions, logits/metrics/per-game metrics, fixed selected checkpoints/scalers/heads and source/data hashes replayed; zerooptimizersteps.\n\n'
    text+='Exact checkpoints and their hashes were locked in protocol.json before Testing access. Per-branch raw features/logits/predictions are stored in ignored checkpoint artifacts and hashed from each result. Input selection/quality/source hashes are in selection.json. Existing Validation/training results and original weights are preserved.\n'
    if flat:
        with (out/'comparison.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    return text


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',action='store_true');args=p.parse_args();root=Path(__file__).resolve().parents[2]
    if args.audit:audit(root)
    (root/'V2_TEMPORAL_TEAM_TESTING_RESULTS.md').write_text(render(root))
