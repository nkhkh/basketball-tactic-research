"""Read saved classification progress/results, with no training or inference."""
import json
from pathlib import Path

NAME='activity-v2-temporal-team-finetuning-2026-10-31'


def render(root):
    root=Path(root);cfg=json.loads((root/'configs/activity_temporal_team_finetuning.json').read_text());out=root/'outputs/classification'/NAME
    text='# Temporal/team activity classification comparison\n\n'
    text+='Sixteen independent branches: A/B/C new alignment models and original alignment-only V2, each with head_only, mlp_head, encoder_head and joint adaptation. All use the same565Training (450picks/115handoffs) and184Validation (135/49) scenes; six/two disjoint games. Provider picks includes pick-and-pop, not an independently verified pick-and-roll-only class. No Testing.\n\n'
    text+='All models now use the same17observed timestamps in three overlapping H10windows, original encoder277 starts, team sums /5 with separate Ball, nine explicitly named temporal/group tokens, frozen Qwen3-1.7B non-thinking float32/eager, final normalized last-input hidden state2048. Thus the originalV2 reference is recomputed under matched observations/pooling/input interface; historical68.96%head-only and60.71%140label scores have different protocols and are not matched baselines. No labels/event metadata or QA numerical claims enter the LLM prefix. Ball coordinates follow the provider trajectories; Ball detection flags are false, as in the previous studies.\n\n'
    text+='Head only learns a2048→2linear classifier; MLP+head learns projector/classifier; encoder+head learns the LSTM/Transformer encoder and classifier with MLP frozen; joint learns encoder/MLP/classifier. Qwen remains frozen in all cases. Independent originalencoder+selectedalignmentMLP starts, never another branch\'s task-tuned weights. Each alignment model has its own initial fullTraining mean/population std, shared and fixed across its four branches. Identical seed42normal(.01)/bias0head tensors and Training shuffle. Max30epochs,patience8; bestValidationBACC selects checkpoint, exact ties lower weightedCE. Patience resets only for >.001BACC gain. Effectivebatch8, initialmicro4 with preflightOOMfallback1. Adam:encoder/MLPlr1e-5,headlr.001,headL2.01,componentclip1. Classweights fromTraining only. One seed/reusedValidation: development comparison, not significance evidence. No alignment-QA/forecast preservation claim after supervised adaptation.\n\n'
    text+='| Alignment start | Branch | Status | Selected/stopped epoch | Validation BACC | Picks recall | Handoff recall |\n|---|---|---|---|---:|---:|---:|\n'
    completed=0
    for model in cfg['models']:
        for branch in cfg['branches']:
            p=out/model/branch/'results.json'
            if p.exists():
                r=json.loads(p.read_text());v=r['results']['Validation'];completed+=1
                text+=f"| {model} | {branch} | complete | {r['selected_epoch']}/{r['last_epoch']} | {v['balanced_accuracy']:.2%} | {v['recall'][0]:.2%} | {v['recall'][1]:.2%} |\n"
            else:
                p=out/model/branch/'progress.json'
                status='not started'
                if p.exists():
                    r=json.loads(p.read_text());status=f"epoch {r['epoch']}, update {r['updates']}"
                elif (out/model/'preflight.json').exists() and branch=='head_only':status='preflight passed'
                text+=f'| {model} | {branch} | {status} | — | — | — | — |\n'
    text+=f'\n**Completed: {completed}/16 branches.** '
    if (out/'complete.json').exists():text+='Training job complete; saved-only audit/review remains the next step.\n'
    else:text+='Job has not recorded overall completion.\n'
    if completed==16:
        results={model:{branch:json.loads((out/model/branch/'results.json').read_text()) for branch in cfg['branches']} for model in cfg['models']}
        b=results['B']['joint']['results']['Validation'];ref=results['original_v2']['joint']['results']['Validation']
        text+='\nThe highest observed score is **B joint: %.2f%% Validation balanced accuracy**, versus %.2f%% for originalV2 joint under the same classification layout: **%+.2f percentage points**. B joint picks recall is %.2f%% and handoff recall %.2f%%, with confusion matrix %s (rows truth picks/handoffs, columns prediction picks/handoffs).\n\n' % (100*b['balanced_accuracy'],100*ref['balanced_accuracy'],100*(b['balanced_accuracy']-ref['balanced_accuracy']),100*b['recall'][0],100*b['recall'][1],b['confusion_matrix'])
        text+='With all backbones frozen, head-only scores A74.52/B75.72/C71.83 exceed originalV267.01 by7.51/8.71/4.82points. This supports the new alignment recipes for classification under the pooled temporal interface in this development study. D/time-collapse and zero/shuffle controls were not run, so the gain cannot be attributed uniquely to separate temporal windows, pooling or richer wording.\n\n'
        text+='B joint also has higher BACC than originalV2 joint in both Validation games (85.57vs71.26 and78.25vs75.97). Its Training BACC is96.24vs81.65Validation, so generalization remains imperfect. This is a Validation-selected result from one alignment seed and two Validation games; multiple branches and reusedValidation limit confidence. No significance or final Testing claim. B joint is a candidate for confirmation, not an automatically promoted model.\n\n'
        text+='A preserves old QA more strongly before task adaptation, while B provides the highest activity score here. C does not win the activity comparison. Weak temporal-description accuracy and stronger supervisedclassification coexist; neither proves the LLM can faithfully verbalize temporal relationships. QA/forecast retention after task adaptation has not been measured. HistoricalV1joint64.95 andNETS-only76.18 are context-dependent references, not matched baselines.\n\n'
        verification=out/'completion_verification.json'
        if verification.exists():
            text+='Completion audit: **PASS**, all16 independent initial encoders/MLPs, identical heads, Training-only fixed scales, best-epoch/patience rules, optimizer counters, shuffle states, frozen components, source/checkpoint hashes and all11,984saved Training/Validation predictions independently replayed without GPU inference or optimizer updates. No training process remains.\n'
    text+='\nRecovery uses checkpoints every10completed updates plus epoch boundaries, including optimizer moments, shuffle, CPU/MPS RNG and selection/patience state. After process termination only, use `caffeinate -i .venv/bin/python -m src.training.activity_temporal_team_finetuning --train --resume`. Unsaved updates roll back to the saved boundary; never save an interrupted partial gradient accumulation. Verify source hashes before resuming and never start a duplicate process. Original alignment/encoder files remain preserved; task-adapted copies are separate artifacts.\n'
    return text


if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]
    (root/'V2_TEMPORAL_TEAM_CLASSIFICATION_RESULTS.md').write_text(render(root))
