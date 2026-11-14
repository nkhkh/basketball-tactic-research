"""Reconstruct saved V1 Ball metrics and produce read-only report/figures."""
import argparse
from collections import Counter
import json
from pathlib import Path
import torch
from src.data.alignment_ball_extension import extension_records
from src.data.movement_pairs import file_hash
from src.evaluation.alignment_ball_stage_review import review_player_ball
from src.evaluation.activity_ball_extension_report import verify_and_markdown


def verify_evaluation(rows, evaluation):
    for method in ('choice','generation'):
        for mode in ('matched','zero','contrasting'):
            entry=evaluation[method][mode]
            pred=entry['predictions']
            assert entry['sample_ids']==[r['sample_id'] for r in rows]
            correct=[r['target']==p for r,p in zip(rows,pred)]
            assert entry['count']==len(rows) and entry['correct']==sum(correct)
            assert abs(entry['accuracy']-sum(correct)/len(rows))<1e-12
            for grouping,field in (('by_family','kind'),('by_question','key'),('by_game','game_id')):
                for key,m in entry[grouping].items():
                    ix=[i for i,r in enumerate(rows) if r[field]==key]
                    assert m['count']==len(ix) and m['correct']==sum(correct[i] for i in ix)
                    assert abs(m['accuracy']-m['correct']/m['count'])<1e-12
            if method=='choice':
                scores=evaluation[method]['zero' if mode=='zero' else 'matched']['option_scores']
                for i,r in enumerate(rows):
                    donor=rows[r['swap_index']] if mode=='contrasting' else r
                    values=scores[donor['sample_id']]
                    assert pred[i]==max(values,key=lambda a:values[a]['log_likelihood'])
            else:
                texts=evaluation[method]['zero' if mode=='zero' else 'matched']['raw_outputs']
                for i,r in enumerate(rows):
                    donor=rows[r['swap_index']] if mode=='contrasting' else r
                    assert pred[i]==texts[donor['sample_id']].lower().rstrip('.').strip()


def run(root):
    plan=json.loads((root/'configs/alignment_v1_ball_old_interface_plan.json').read_text())
    base=root/'outputs/alignment'/plan['experiment_name']
    lines=['# V1 cumulative Ball alignment extension — 28 October 2026', '',
        'Original epoch-277 encoder and Qwen3-0.6B stay frozen. Only a separate original-V1 MLP copy learns. '
        'The original non-thinking interface and word answers are retained. All earlier questions remain in each stage.', '',
        'Four fixed epochs per stage, 1,200 updates, AdamW lr 1e-5, weight decay 0.01, clip 1, seed 42. '
        'Every Training example occurs once per epoch, with two questions per family in each effective batch. Microbatch is one. '
        'Checkpoint selection is the final fourth epoch; Validation does not select an epoch.', '']
    summaries=[]
    for stage in (1,2):
        out=base/f'stage{stage}'
        if not (out/'preflight.json').exists():continue
        preflight=json.loads((out/'preflight.json').read_text())
        selection=json.loads((out/'selection.json').read_text())['records']
        assert selection==extension_records(root,stage)
        rows=selection['Validation']
        example=next(r for r in selection['Training'] if r['kind']==('ball_movement' if stage==1 else 'player_ball'))
        result_path=out/'results.json'
        lines += [f'## Stage {stage}: '+('Ball x/y' if stage==1 else 'player–Ball distance change'), '',
            f"{len(selection['Training'])} Training / {len(rows)} Validation QA. Non-training preflight passed; "
            f"{preflight['audited_targets_and_source_histories']} histories/targets matched prepared source coordinates, including float32 labels.", '']
        lines += ['The encoder sees ten observed frames (1.08 seconds). The same MLP maps each queried object separately; '
            'Ball questions use its one vector, while player–Ball questions use two separately named vectors. '
            'Coordinate numbers calculate targets outside Qwen and are never inserted into embedding prompts.', '',
            f"Example Training question (`{example['sample_id']}`): {example['question']} Target: **{example['target']}**.", '']
        lines += [f"Its recorded endpoint measurement is {example['evidence']['start']:.3f} → {example['evidence']['end']:.3f} feet. "
            'These numbers appear in this explanatory report, not in the embedding prompt.', '']
        if not (out/'baseline.json').exists():
            lines += ['Initial Validation evaluation is in progress. No completed training results yet.', '']
            continue
        baseline=json.loads((out/'baseline.json').read_text())
        verify_evaluation(rows,baseline)
        evaluations=[('initial',baseline)]
        for epoch in range(1,5):
            p=out/f'epoch{epoch}_evaluation.json'
            if p.exists():
                value=json.loads(p.read_text());verify_evaluation(rows,value)
                evaluations.append((f'epoch{epoch}',value))
        final=evaluations[-1][1]
        if (out/'progress.json').exists():
            progress=json.loads((out/'progress.json').read_text())
            lines += ['| Completed epoch | Updates | Online Training answer-token NLL |', '|---|---:|---:|']
            lines += [f"| {p['epoch']} | {p['updates']} | {p['online_training_token_nll']:.5f} |" for p in progress]
            lines += ['', 'Training NLL averages losses encountered during updates; it is not a frozen final-checkpoint Training evaluation.', '']
        lines += ['| Family | Initial generation | Latest generation | Initial choice | Latest choice | Latest zero generation | Latest contrasting generation |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        fmt=lambda m:f"{m['correct']}/{m['count']} ({100*m['accuracy']:.2f}%)"
        for family in sorted({r['kind'] for r in rows}):
            values=[baseline['generation']['matched'],final['generation']['matched'],baseline['choice']['matched'],final['choice']['matched'],final['generation']['zero'],final['generation']['contrasting']]
            lines.append('| '+family+' | '+' | '.join(fmt(v['by_family'][family]) for v in values)+' |')
        lines += ['',f"Latest saved evaluation: **{evaluations[-1][0]}**. Choice means summed answer-plus-EOS log probability; generation is greedy with at most eight new tokens. These are separate metrics.",'']
        lines += ['| New question | Initial generation | Latest generation | Latest choice |', '|---|---:|---:|---:|']
        for key in sorted({r['key'] for r in rows if r['kind'] in ('ball_movement','player_ball')}):
            lines.append('| '+key+' | '+' | '.join(fmt(e[m]['matched']['by_question'][key]) for e,m in
                ((baseline,'generation'),(final,'generation'),(final,'choice')))+' |')
        lines += ['', 'All class recalls, confusion counts, paired old-answer losses/gains and per-game scores are saved in each stage’s `metric_details.json` and evaluation JSON files.', '']
        supplement={}
        for method in ('choice','generation'):
            pred=final[method]['matched']['predictions']
            initial_pred=baseline[method]['matched']['predictions']
            recall={};confusion={};retention={};by_game_family={}
            for family in sorted({r['kind'] for r in rows}):
                ix=[i for i,r in enumerate(rows) if r['kind']==family]
                labels=next(r['options'] for r in rows if r['kind']==family)
                recall[family]={a:{'correct':sum(pred[i]==a for i in ix if rows[i]['target']==a),
                    'count':sum(rows[i]['target']==a for i in ix)} for a in labels}
                confusion[family]={a:dict(Counter(pred[i] for i in ix if rows[i]['target']==a)) for a in labels}
                retention[family]={'retained_correct':sum(initial_pred[i]==rows[i]['target'] and pred[i]==rows[i]['target'] for i in ix),
                    'lost_correct':sum(initial_pred[i]==rows[i]['target'] and pred[i]!=rows[i]['target'] for i in ix),
                    'new_correct':sum(initial_pred[i]!=rows[i]['target'] and pred[i]==rows[i]['target'] for i in ix)}
                by_game_family[family]={g:{'correct':sum(pred[i]==rows[i]['target'] for i in ix if rows[i]['game_id']==g),
                    'count':sum(rows[i]['game_id']==g for i in ix)} for g in sorted({rows[i]['game_id'] for i in ix})}
            supplement[method]={'class_recall':recall,'confusion':confusion,'paired_correctness':retention,'by_game_family':by_game_family,
                'outside_answer_vocabulary':{family:sum(p not in r['options'] for r,p in zip(rows,pred) if r['kind']==family) for family in recall}}
        nll={}
        for phase,e in (('initial',baseline),('latest',final)):
            scores=e['choice']['matched']['option_scores']
            nll[phase]={}
            for family in sorted({r['kind'] for r in rows}):
                values=[scores[r['sample_id']][r['target']] for r in rows if r['kind']==family]
                nll[phase][family]=-sum(v['log_likelihood'] for v in values)/sum(v['tokens'] for v in values)
        supplement['choice']['answer_token_nll_by_family']=nll
        (out/'metric_details.json').write_text(json.dumps(supplement,indent=2)+'\n')
        lines += ['| Family | Generation recall by target word |', '|---|---|']
        for family,counts in supplement['generation']['class_recall'].items():
            lines.append('| '+family+' | '+'; '.join(f"{a}: {m['correct']}/{m['count']}" for a,m in counts.items())+' |')
        lines += ['', '| Old family | Previously correct retained | Previously correct lost | New correct |', '|---|---:|---:|---:|']
        for family,m in supplement['generation']['paired_correctness'].items():
            if family in ('x_direction','y_direction','separation') or (stage==2 and family=='ball_movement'):
                lines.append(f"| {family} | {m['retained_correct']} | {m['lost_correct']} | {m['new_correct']} |")
        lines += ['']
        if result_path.exists():
            result=json.loads(result_path.read_text())
            assert result['updates']==1200 and result['baseline']==baseline and result['final']==final
            checkpoint=root/result['checkpoint']
            assert file_hash(checkpoint)==result['checkpoint_sha256']
            state=torch.load(checkpoint,map_location='cpu',weights_only=True)
            assert state['epoch']==4 and state['updates']==1200
            assert len(state['optimizer_state']['state'])==4
            assert all(int(v['step'])==1200 for v in state['optimizer_state']['state'].values())
            assert len(state['optimizer_state']['param_groups'])==1
            group=state['optimizer_state']['param_groups'][0]
            assert group['lr']==1e-5 and group['weight_decay']==.01 and len(group['params'])==4
            assert file_hash(root/plan['initialization']['mlp'])==plan['initialization']['mlp_sha256']
            assert file_hash(root/plan['initialization']['encoder'])==plan['initialization']['encoder_sha256']
            hashes=json.loads((out/'source_hashes.json').read_text())
            for p,h in hashes.items():assert file_hash(root/p)==h,(p,'changed')
            lines += [f"Completed in {result['duration_seconds']/60:.1f} minutes, 1,200 updates. Source originals and frozen backbones passed preservation checks. Final checkpoint SHA256: `{result['checkpoint_sha256']}`.",'']
            lines += ['Elapsed time includes feature extraction, preflight, initial and per-epoch evaluations. '
                'Saved AdamW state has exactly 1,200 steps for each of the four MLP tensors, confirming the per-stage optimizer budget.', '']
            if stage==1:
                lines += [f"Stage-1 review: **{'PASS' if result['review']['heuristics_pass'] else 'FAIL'}**.", '',
                    result['review']['next_action']+'.', '',
                    'Review requires old-family declines no greater than 5 percentage points, new gain of 10 points '
                    '(with the specified high-initial-score exception), and 10 points above both input controls, for generation and choice. '
                    'These are development heuristics.', '']
                for method in ('generation','choice'):
                    m=result['review']['details'][method+'/new']
                    lines += [f"{method.capitalize()} Ball: {100*m['initial']:.2f}% → {100*m['final']:.2f}%; "
                        f"gain {m['gain_pp']:+.2f} points; zero {100*m['zero']:.2f}%, contrasting {100*m['contrasting']:.2f}%.",'']
            else:
                review=review_player_ball(baseline,final)
                (out/'review.json').write_text(json.dumps(review,indent=2)+'\n')
                lines += [f"Stage-2 review: **{'PASS' if review['heuristics_pass'] else 'FAIL'}**. "
                    'The same retention, new-gain and input-control criteria are applied to the added player–Ball family, '
                    'including retention of Ball movement. See `stage2/review.json` for each criterion.', '']
                for method,m in review['details'].items():
                    lines += [f"{method.capitalize()} player–Ball: {100*m['initial']:.2f}% → {100*m['final']:.2f}%; "
                        f"gain {m['gain_pp']:+.2f} points; zero {100*m['zero']:.2f}%, contrasting {100*m['contrasting']:.2f}%. "
                        f"Old-family retention passed: {m['old_retention_pass']}.", '']
            summaries.append({'stage':stage,'verified':True,'checkpoint_sha256':result['checkpoint_sha256'],
                'review':result['review'] if stage==1 else review})
        else:
            lines += ['Training/evaluation is still in progress. No final stage decision has been made.', '']
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        families=sorted({r['kind'] for r in rows})
        fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
        for ax,method in zip(axes,('generation','choice')):
            for family in families:
                ax.plot(range(len(evaluations)),[100*e[1][method]['matched']['by_family'][family]['accuracy'] for e in evaluations],marker='o',label=family)
            ax.set_xticks(range(len(evaluations)),[e[0] for e in evaluations]);ax.set_ylim(0,100)
            ax.set_ylabel('Validation accuracy (%)');ax.set_title(method.capitalize());ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.savefig(out/'validation_curve.png',dpi=160);plt.close(fig)
        lines += [f'![Validation curves](outputs/alignment/{plan["experiment_name"]}/stage{stage}/validation_curve.png)', '']
    lines += verify_and_markdown(root,plan['experiment_name'])
    activity_path=root/'outputs/classification'/plan['experiment_name']/'results.json'
    full_activity_path=root/'outputs/classification'/(plan['experiment_name']+'-with-stage2')/'results.json'
    if full_activity_path.exists():activity_path=full_activity_path
    if activity_path.exists():
        activity=json.loads(activity_path.read_text())
        original=activity['summary']['original_v1']['Qwen_last']['mean_balanced_accuracy']
        ball=activity['summary']['stage1']['Qwen_last']['mean_balanced_accuracy']
        lines[2:2]=['**Outcome:** stage 1 improved Ball QA by 20 percentage points and passed the declared QA review. '
            'Stage 2 retained earlier skills but its player–Ball gains did not pass the declared gain/input-control criteria. '
            f'The stage-1 activity comparison did not improve mean Validation balanced accuracy: {100*original:.2f}% → {100*ball:.2f}% '
            f'({100*(ball-original):+.2f} points). Better Ball QA did not establish downstream benefit.', '']
        if 'stage2' in activity['summary']:
            relation=activity['summary']['stage2']['Qwen_last']['mean_balanced_accuracy']
            lines[3:3]=[f'Stage 2 is now included by explicit user request: mean activity balanced accuracy '
                f'{100*relation:.2f}% ({100*(relation-ball):+.2f} points vs stage 1; '
                f'{100*(relation-original):+.2f} vs original V1 with the same Ball input). '
                'It improves over stage 1 but does not exceed the original V1 mean. Its earlier QA review is unchanged.', '']
        lines += ['## Decision', '',
            'Preserve original V1 as the research reference. Keep stage 1 as a Ball-QA candidate and stage 2 as a recorded '
            'partial relationship-learning result; neither replaces the original model. '
            +('Stage 2 was directly evaluated at the user’s request despite its QA heuristic failure. '
              if 'stage2' in activity['summary'] else 'Stage 2 was excluded from the initial conditional activity comparison because it did not pass QA review. ')
            +'No extra alignment epochs, Validation-selected '
            'checkpoint, larger model, or V2 training was launched. The separate fresh-MLP V2 plan remains for later review.', '']
    lines += ['## Interpretation and limits', '',
        'This evaluates coordinate-derived questions over the ten observed frames. Ball coordinates may be extrapolated. '
        'Each selected encoder context vector can contain information from the whole observed scene. '
        'Nearest-player or distance changes do not establish possession, a pass, or a handoff. '
        'No activity labels or future frames occur in QA. No Testing, downloads, thinking branch, or model promotion was used.', '',
        'Validation is reused development data, with one MLP seed. Improved QA does not establish improved activity recognition. '
        'Additional QA and additional optimization change together, so this does not isolate the effect of Ball question content. '
        'The planned frozen-head classification comparison is conditional on accepted alignment stages and uses the existing '
        '140-label subsets (42/7/123), matched explicit Ball access/order, and movement+ball/geometry controls. '
        'No classification result should be inferred from QA accuracy.', '']
    target=root/'V1_BALL_EXTENSION_RESULTS.md'
    target.write_text('\n'.join(lines))
    (base/'verification.json').write_text(json.dumps({'verified_completed_stages':summaries,'no_new_model_inference_or_fitting':True},indent=2)+'\n')
    print(target)

if __name__=='__main__':
    run(Path(__file__).resolve().parents[2])
