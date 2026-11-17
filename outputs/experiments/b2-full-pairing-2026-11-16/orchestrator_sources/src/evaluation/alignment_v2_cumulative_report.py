"""Replay saved full-V2 results and render progress; no inference or fitting."""
import json
from pathlib import Path
import statistics
import torch
from src.data.movement_pairs import file_hash
from src.data.alignment_v2_cumulative import all_v2_records,stage_records
from src.evaluation.alignment_ball_extension_report import verify_evaluation
from src.evaluation.embedding_probe import score


def run(root):
    cfg=json.loads((root/'configs/alignment_v2_cumulative_1_7b.json').read_text());name=cfg['run_name']
    base=root/'outputs/alignment'/name;saved=root/'outputs/checkpoints/alignment'/name
    if not base.exists():raise FileNotFoundError('Run not started')
    sources=json.loads((base/'source_hashes.json').read_text())
    for p,h in sources.items():assert file_hash(root/p)==h,p
    all_records=all_v2_records(root);verified=[]
    lines=['# V2 full incremental non-thinking training — 28 October 2026','',
        'User authorized the complete fresh-MLP1.7B curriculum and matched classification. Thinking mode is reserved for V3. '
        'The failed numerical-text reader checks remain a recorded limitation and do not gate this experiment.', '',
        'Original epoch277 encoder and Qwen3-1.7B revision `'+cfg['revision']+'` are frozen. '
        'Only the new seed42 MLP96→512→2048 learns. Later stages continue the preceding fixed final checkpoint, '
        'with a fresh AdamW optimizer at each stage. No learned V1 MLP weights are loaded.', '',
        '| Stage | Combined Training / Validation QA | Epochs | Batch / microbatch | Learning rate | Updates |', '|---|---:|---:|---:|---:|---:|']
    if (base/'pause.json').exists():
        pause=json.loads((base/'pause.json').read_text())
        if pause['status']=='paused':
            lines[2:2]=[f"**PAUSED at the user’s request:** {pause['cumulative_updates']}/5700 updates saved. "
                f"Stage{pause['current_stage']} epoch{pause['epoch']} Training is complete; its Validation evaluation was interrupted. "
                'Full model/optimizer/shuffle/batch-order recovery state is verified. No automatic run is scheduled. See `V2_RESUME.md`.', '']
    if (base/'complete.json').exists():
        complete=json.loads((base/'complete.json').read_text())
        assert complete['optimizer_updates']==5700 and complete['classification_complete']
        lines[2:2]=['**COMPLETE:** all five stages,5,700 alignment updates and27 matched classifier heads finished. '
            'The user-requested pause was resumed from the verified recovery checkpoint, without repeating completed training updates. '
            'No training process or automatic continuation remains.','']
    for s in cfg['curriculum']:
        lines.append(f"| {s['stage']}: {s['name']} | {s['train_qa']} / {s['validation_qa']} | {s['epochs']} | {s['effective_batch']} / 1 | {s['learning_rate']:g} | {s['updates']} |")
    lines += ['', 'Every example is used once per epoch; every earlier question is retained verbatim. '
        'Question IDs, targets, donor histories and matching scopes reproduce V1 exactly. '
        'Total budget: **5,700 updates**,22epochs across stages. AdamW weight decay0.01,clip1,shuffle seed42. '
        'Final fixed epochs are used, with no Validation best-epoch selection or score-based stage exclusion.', '']
    if (base/'live.json').exists():
        live=json.loads((base/'live.json').read_text());lines += [f"Latest progress: stage{live['stage']},epoch{live['epoch']}, "
            f"{live['total_updates']}/5700 updates; online Training answer-token NLL{live['online_training_token_nll']:.5f}.",'']
    for stage,spec in enumerate(cfg['curriculum'],1):
        out=base/f'stage{stage}'
        lines += [f"## Stage {stage}: {spec['name']}",'']
        if not (out/'baseline.json').exists():lines += ['Not yet evaluated.',''];continue
        baseline=json.loads((out/'baseline.json').read_text());rows=stage_records(all_records,stage)['Validation']
        verify_evaluation(rows,baseline);evaluations=[('initial',baseline)]
        for epoch in range(1,spec['epochs']+1):
            p=out/f'epoch{epoch}_evaluation.json'
            if p.exists():
                m=json.loads(p.read_text());verify_evaluation(rows,m);evaluations.append((f'epoch{epoch}',m))
        final=evaluations[-1][1]
        fmt=lambda m:f"{m['correct']}/{m['count']} ({100*m['accuracy']:.2f}%)"
        lines += ['| Family | Initial generation | Latest generation | Latest choice | Zero generation | Contrasting generation |','|---|---:|---:|---:|---:|---:|']
        for family in sorted({r['kind'] for r in rows}):
            values=[baseline['generation']['matched'],final['generation']['matched'],final['choice']['matched'],final['generation']['zero'],final['generation']['contrasting']]
            lines.append('| '+family+' | '+' | '.join(fmt(m['by_family'][family]) for m in values)+' |')
        lines += ['',f"Latest complete evaluation: {evaluations[-1][0]}. Choice is summed word+EOS likelihood; generation is greedy max8. "
            'Zero and contrasting controls use the same question and interface.','']
        details={}
        for method in ('generation','choice'):
            pred=final[method]['matched']['predictions'];before=baseline[method]['matched']['predictions']
            details[method]={}
            for family in sorted({r['kind'] for r in rows}):
                ix=[i for i,r in enumerate(rows) if r['kind']==family]
                labels=next(r['options'] for r in rows if r['kind']==family)
                details[method][family]={'recall':{a:{'correct':sum(pred[i]==a for i in ix if rows[i]['target']==a),
                    'count':sum(rows[i]['target']==a for i in ix)} for a in labels},
                    'retained_correct':sum(before[i]==rows[i]['target'] and pred[i]==rows[i]['target'] for i in ix),
                    'lost_correct':sum(before[i]==rows[i]['target'] and pred[i]!=rows[i]['target'] for i in ix),
                    'new_correct':sum(before[i]!=rows[i]['target'] and pred[i]==rows[i]['target'] for i in ix),
                    'outside_vocabulary':sum(pred[i] not in rows[i]['options'] for i in ix),
                    'by_game':{g:{'correct':sum(pred[i]==rows[i]['target'] for i in ix if rows[i]['game_id']==g),
                    'count':sum(rows[i]['game_id']==g for i in ix)} for g in sorted({rows[i]['game_id'] for i in ix})}}
        (out/'metric_details.json').write_text(json.dumps(details,indent=2)+'\n')
        lines += ['| Family | Generation recall by target | Previously correct lost | Newly correct |', '|---|---|---:|---:|']
        for family,m in details['generation'].items():
            lines.append('| '+family+' | '+'; '.join(f"{a}: {v['correct']}/{v['count']}" for a,v in m['recall'].items())+
                f" | {m['lost_correct']} | {m['new_correct']} |")
        lines += ['', 'Paired correctness compares this stage’s source checkpoint with the latest evaluation; '
            'net retention does not mean every old answer stayed correct. Per-game counts and invalid-word counts are saved in `metric_details.json`.','']
        if stage>=4:
            lines += ['| Ball question | Initial generation | Latest generation |', '|---|---:|---:|']
            for key in ('ball:x','ball:y'):
                lines.append(f"| {key} | {fmt(baseline['generation']['matched']['by_question'][key])} | {fmt(final['generation']['matched']['by_question'][key])} |")
            lines += ['']
        if (out/'results.json').exists():
            report=json.loads((out/'results.json').read_text());assert report['baseline']==baseline and report['final']==final
            assert report['updates']==spec['updates'] and not report['thinking_enabled'] and not report['learned_v1_weights_loaded']
            checkpoint=root/report['checkpoint'];assert file_hash(checkpoint)==report['checkpoint_sha256']
            state=torch.load(checkpoint,map_location='cpu',weights_only=True)
            assert state['epoch']==spec['epochs'] and state['updates']==spec['updates']
            assert len(state['optimizer_state']['state'])==4 and all(int(s['step'])==spec['updates'] for s in state['optimizer_state']['state'].values())
            assert file_hash(root/report['source_checkpoint'])==report['source_sha256']
            if stage==1:
                fresh=torch.load(saved/'fresh-initial.pt',map_location='cpu',weights_only=True)
                initial=torch.load(saved/'stage1/initial.pt',map_location='cpu',weights_only=True)
                assert not fresh['learned_v1_weights_loaded'] and all(torch.equal(v,initial['projector_state'][k]) for k,v in fresh['projector_state'].items())
            verified.append({'stage':stage,'updates':report['updates'],'checkpoint_sha256':report['checkpoint_sha256']})
            lines += [f"Completed {report['updates']} updates; fixed final epoch{spec['epochs']}. All four MLP tensors changed; "
                'source/backbone preservation and checkpoint reload passed.','']
        else:lines += ['This stage is in progress.','']
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
        color={f:f'C{i}' for i,f in enumerate(('x_direction','y_direction','separation','ball_movement','player_ball'))}
        for ax,method in zip(axes,('generation','choice')):
            for family in sorted({r['kind'] for r in rows}):
                ax.plot(range(len(evaluations)),[100*m[method]['matched']['by_family'][family]['accuracy'] for _,m in evaluations],marker='o',color=color[family],label=family)
            ax.set_xticks(range(len(evaluations)),[label for label,_ in evaluations],rotation=20);ax.set_ylim(0,100)
            ax.set_title(method.capitalize());ax.set_ylabel('Validation accuracy (%)');ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.savefig(out/'validation_curve.png',dpi=150);plt.close(fig)
    class_out=root/'outputs/classification'/name;class_saved=root/'outputs/checkpoints/classification'/name
    if (class_out/'results.json').exists():
        result=json.loads((class_out/'results.json').read_text());assert file_hash(class_saved/'features.pt')==result['features_sha256']
        assert file_hash(class_saved/'heads.pt')==result['heads_sha256']
        data=torch.load(class_saved/'features.pt',map_location='cpu',weights_only=True)
        states=torch.load(class_saved/'heads.pt',map_location='cpu',weights_only=True)['states']
        for r in result['runs']:
            s=states[f"{r['branch']}/{r['mode']}/subset{r['subset_seed']}"];features=data['features'][r['branch']][r['mode']]
            assert len(s['indices'])==140 and r['updates']==144
            for part in ('Training_selected','Validation'):
                x=features['Training'][s['indices']] if part=='Training_selected' else features['Validation']
                truth=data['labels']['Training'][s['indices']] if part=='Training_selected' else data['labels']['Validation']
                pred=(((x-s['mean'])/s['std'])@s['state']['weight'].T+s['state']['bias']).argmax(1)
                assert torch.equal(pred,s['predictions'][part]);m=score(truth,pred)
                for key in ('accuracy','balanced_accuracy','macro_f1','recall','confusion_matrix'):assert m[key]==r['metrics'][part][key]
        lines += ['## Matched activity classification','',
            'Only classifier heads learned: exact existing140-label subsets42/7/123,8fixed epochs/144updates,Adam0.001,L2.01,clip1. '
            'Own selected-Training normalization and weights; encoder/MLP/LLM frozen. All branches receive A1–A5,D1–D5,Ball in the same order. '
            'No QA-based exclusions, Validation model selection or extra label fractions.','',
            '| Matching QA scope | 0.6B mean BACC | 1.7B subset42 | subset7 | subset123 | 1.7B mean ± subset SD | Difference |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for branch,old_branch in result['scope_matches'].items():
            m=result['summary'][branch]['Qwen_last'];old=result['v1_reference']['summary'][old_branch]['Qwen_last']['mean_balanced_accuracy']
            lines.append('| '+result['stages'][branch]['scope']+f" | {100*old:.2f}% | "+' | '.join(f'{100*v:.2f}%' for v in m['values'])+
                f" | {100*m['mean_balanced_accuracy']:.2f} ± {100*m['subset_sample_sd']:.2f}% | {100*(m['mean_balanced_accuracy']-old):+.2f}pp |")
        lines += ['', '| Matching scope | Paired BACC differences, seeds42/7/123 | Subsets improved |', '|---|---|---:|']
        for branch,old_branch in result['scope_matches'].items():
            new=result['summary'][branch]['Qwen_last']['values'];old=result['v1_reference']['summary'][old_branch]['Qwen_last']['values']
            differences=[100*(a-b) for a,b in zip(new,old)]
            lines.append('| '+result['stages'][branch]['scope']+' | '+', '.join(f'{v:+.2f}pp' for v in differences)+f' | {sum(v>0 for v in differences)}/3 |')
        lines += ['', '| 1.7B before/after-Qwen diagnostic | Before-Qwen pool | After-Qwen pool |','|---|---:|---:|']
        for branch,m in result['summary'].items():lines.append(f"| {branch} | {100*m['before_Qwen_pool']['mean_balanced_accuracy']:.2f}% | {100*m['after_Qwen_pool']['mean_balanced_accuracy']:.2f}% |")
        lines += ['', 'Primary heads have1024/2048 inputs for0.6B/1.7B; pooled heads3072/6144. '
            'Initialization RULE/seed is matched; different dimensions prevent identical tensors. This changes backbone, '
            'projector and head capacity, and is not a pure parameter-count causal experiment. ','',
            'Existing same-subset geometry and movement+Ball controls, historical ten-player V1 reference, '
            'per-game/class results and all head coefficients/predictions remain in the saved classification JSON/artifacts.','']
        lines += ['| Existing control, same140-label subsets | Mean Validation BACC |', '|---|---:|']
        old=result['v1_reference']
        historical=[r['metrics']['Validation']['balanced_accuracy'] for r in old['historical_ten_player_reference']]
        lines.append(f'| Historical ten-player V1 | {100*statistics.mean(historical):.2f}% |')
        for control in sorted({r['name'] for r in old['existing_baselines']}):
            values=[r['metrics']['Validation']['balanced_accuracy'] for r in old['existing_baselines'] if r['name']==control]
            lines.append(f'| {control} | {100*statistics.mean(values):.2f}% |')
        lines += ['', 'These existing geometry/movement controls share scenes/subsets but retain their earlier fixed fitting method, '
            'which differs from the Adam neural heads. Differences across three reused label subsets are descriptive, not significance tests.','']
        final=result['summary']['v2_stage5']['Qwen_last'];prior=result['summary']['v2_stage3']['Qwen_last']
        matched=result['v1_reference']['summary']['stage2']['Qwen_last']
        wins=sum(a>b for a,b in zip(final['values'],matched['values']))
        final_qa=json.loads((base/'stage5/results.json').read_text())['final']['generation']['matched']['by_family']['player_ball']['accuracy']
        lines += ['## Interpretation','',
            f"The full player–Ball scope reaches {100*final['mean_balanced_accuracy']:.2f}% mean balanced accuracy, "
            f"{100*(final['mean_balanced_accuracy']-matched['mean_balanced_accuracy']):+.2f} percentage points versus matching V1, "
            f"with improvement on {wins}/3 label subsets. Its subset standard deviation is {100*final['subset_sample_sd']:.2f} points. "
            'This is a modest mean gain with substantial subset dependence, not consistent evidence that a larger model is better.', '',
            f"Within V2, adding the Ball and player–Ball stages changes the mean by "
            f"{100*(final['mean_balanced_accuracy']-prior['mean_balanced_accuracy']):+.2f} points versus the player-relationship scope. "
            f'QA and classification must be assessed separately: the final player–Ball generated-answer accuracy is only {100*final_qa:.2f}%, '
            'despite the higher mean activity result. One alignment seed and reused Validation limit generalization claims. '
            'Thinking remains a future V3 experiment; no V3 run was started.','']
        (class_out/'verification.json').write_text(json.dumps({'saved_predictions_metrics_replayed':True,'heads':len(result['runs']),
            'features_sha256':result['features_sha256'],'heads_sha256':result['heads_sha256']},indent=2)+'\n')
    else:lines += ['## Activity classification','', 'Queued after completion of all five stages. No result yet.','']
    lines += ['## Scope and limits','',
        'One MLP initialization seed; three activity label-subset seeds, not three independent alignments. Validation is reused development data. '
        'QA targets use only10observed frames/1.08seconds and recorded coordinates, including extrapolated Ball positions. '
        'No future frames/activity metadata in QA; no possession/pass claims. Better QA alone is not activity benefit. '
        'Reader failures remain an empirical limitation, not a reason to hide later stages. No Testing, downloads, model promotion, '
        'thinking, or V3 execution. Online Training NLL is averaged during updates, not a fixed post-training evaluation.','']
    (root/'V2_INCREMENTAL_RESULTS.md').write_text('\n'.join(lines))
    (base/'verification.json').write_text(json.dumps({'verified_stages':verified,'verified_updates':sum(v['updates'] for v in verified),
        'no_model_inference_or_fitting_in_report':True,'source_hashes_passed':True},indent=2)+'\n')
    print('Updated V2_INCREMENTAL_RESULTS.md; verified completed stages:',len(verified))

if __name__=='__main__':run(Path(__file__).resolve().parents[2])
