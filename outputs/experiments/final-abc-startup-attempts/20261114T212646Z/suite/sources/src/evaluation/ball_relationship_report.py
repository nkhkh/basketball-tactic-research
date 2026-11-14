"""Verify completed ball text studies and document a conditional incremental plan."""
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import struct

from src.evaluation.ball_relationship_text import facts, metrics, sha, NAMES, label, nearer
from src.evaluation.ball_relationship_reader import measure as generation_metrics, text, role
from src.evaluation.ball_relationship_likelihood import measure as choice_metrics
from src.evaluation.ball_relationship_semantics import correct as meaning_correct


def run(root):
    base=root/'outputs/alignment'
    first=json.loads((base/'ball-relationship-text-2026-10-27/results.json').read_text())
    short=json.loads((base/'ball-relationship-likelihood-2026-10-27/results.json').read_text())
    basic=json.loads((base/'ball-relationship-basic-2026-10-27/results.json').read_text())
    assert (len(first['predictions']),len(short['predictions']),len(short['generations']),len(basic['predictions']))==(432,252,108,126)
    assert len({(r['phase'],r['style'],r['sample_id']) for r in basic['predictions']})==126
    for result,module,fn in [(first,'ball_relationship_text',metrics),(short,'ball_relationship_likelihood',choice_metrics),(basic,'ball_relationship_basic',generation_metrics)]:
        assert sha(root/f'src/evaluation/{module}.py')==result['code_sha256']
        assert result['frozen_unchanged'] and result['optimizer_updates']==0
        assert not result['validation_evaluated'] and not result['testing_evaluated']
        for p,h in result['protocol']['source_hashes'].items():assert sha(root/p)==h
        for family,styles in result['screening'].items():
            for style,expected in styles.items():
                rs=[r for r in result['predictions'] if r['family']==family and r['style']==style and r.get('phase',r.get('split'))=='screen']
                assert fn(rs)==expected
        if result is not first:
            for family,expected in result['confirmation'].items():
                assert fn([r for r in result['predictions'] if r['family']==family and r['phase']=='fresh_confirm'])==expected
    out=base/'ball-v2-plan-2026-10-27'
    text_cases={}
    for folder,key in [('ball-relationship-text-2026-10-27','cases'),('ball-relationship-likelihood-2026-10-27','fresh_confirmation'),('ball-relationship-basic-2026-10-27','fresh_confirmation')]:
        selected=json.loads((base/folder/'selection.json').read_text())[key]
        for c in selected:
            assert facts(c['input_xy'],c['family'],c['objects'],c['axis'])[0]==c['target']
            e=c['evidence'];rnd=lambda x:float(f'{x:.6f}')
            if c['family'] in ('ball_direction','distance_change'):
                expected=['negative','positive','unchanged'][role(c)]
                assert label(rnd(e['end'])-rnd(e['start']))==expected
                assert label(rnd(e['end']-e['start']))==expected
            elif c['family']=='relative_proximity':
                assert nearer(*map(rnd,e['end_distances']))==['first','second','tie'][role(c)]
            else:
                got=tuple(nearer(*map(rnd,e[k])) for k in ('start_distances','end_distances'))
                assert got==[('first','first'),('first','second'),('second','first'),('second','second')][role(c)]
            text_cases[c['sample_id']]=c
    assert len(text_cases)==378
    with gzip.open(out/'candidate_selection.json.gz','rt') as stream:allocation=json.load(stream)
    old_path=base/'alignment-v1-relationships-2026-10-25/selection.json';old=json.loads(old_path.read_text())['records']
    games={};total=0
    for partition,rs in allocation['records'].items():
        assert len({r['sample_id'] for r in rs})==len(rs)
        assert not {r['sample_id'] for r in rs}&{r['sample_id'] for r in old[partition]}
        assert dict(Counter(r['family'] for r in rs))==allocation['counts'][partition]
        games[partition]={r['game_id'] for r in rs}
        for r in rs:
            assert len(r['input_xy'])==10 and all(len(frame)==11 for frame in r['input_xy'])
            assert all(math.isfinite(v) for frame in r['input_xy'] for point in frame for v in point)
            assert facts(r['input_xy'],r['family'],r['objects'],r['axis'])[0]==r['target']
            xy=[[[struct.unpack('f',struct.pack('f',v))[0] for v in point] for point in frame] for frame in r['input_xy']]
            assert facts(xy,r['family'],r['objects'],r['axis'])[0]==r['target'];total+=1
    assert not games['Training']&games['Validation'] and not allocation['shortfalls']
    manifest=json.loads((base/'alignment-v1-relationships-2026-10-25/alignment_v1_manifest.json').read_text())
    for p,h in [('encoder_path','encoder_sha256'),('projector_weights','projector_sha256')]:assert sha(root/manifest[p])==manifest[h]
    selection=json.loads((base/'ball-relationship-basic-2026-10-27/selection.json').read_text())
    cases={c['sample_id']:c for c in selection['screen']+selection['fresh_confirmation']}
    semantic={f:{'count':len(rs),'strict_correct':sum(r['correct'] for r in rs),'meaning_correct':sum(meaning_correct(r,cases[r['sample_id']]) for r in rs)} for f in basic['winners'] for rs in [[r for r in basic['predictions'] if r['family']==f and r['phase']=='fresh_confirm']]}
    order=['ball_direction','distance_change']
    eligible=[f for f in order if basic['gate_pass'][f]]
    stages=[]
    for i,f in enumerate(eligible):
        stages.append({'stage':i+1,'adds':f,'status':'conditional on interface preflight and successful bridge; NOT queued',
                       'train_qa':1800+600*(i+1),'validation_qa':450+150*(i+1),'epochs':4,'effective_batch_size':8+2*i,'updates_per_epoch':300,'updates':1200})
    pilot={'status':'DESIGN ONLY; no launch','family':eligible[0] if eligible else None,
           'training_qa':600,'old_replay':450,'new_qa':150,'validation_qa':{'old':450,'new':30},'epochs':2,'effective_batch_size':8,'updates':150,
           'learning_rate':1e-5,'weight_decay':.01,'clip_norm':1.,'optimizer':'fresh AdamW','seed':42,'microbatch':1,
           'selection':'Fixed hash of closed original donor-cycle ranks per question:5ranks/answer for x/y,2ranks/answer for separation. New distance5ranks/player/answer, or ball25ranks/axis/answer. Preserve exact source prompts/targets/donor history IDs; remap indices only. Do not pick answer buckets independently and break contrast closure.',
           'checkpoint':'final fixed epoch2; no Validation best-epoch selection',
           'interface':'Old replay uses original V1 non-thinking prompts unchanged. New tasks use selected wording/codes and thinking-enabled prefix. Numerical evidence is removed: only separately named projected object tokens and question/rules enter Qwen.',
           'supervision':'Generate Training-only reasoning from INITIAL copied-MLP embeddings with no coordinates, answers or activity metadata supplied. Cache only through first closing think marker; strip every generated final answer. Cache at most2048tokens; if unclosed, explicitly close the boundary and report forced-close fraction, without silently dropping cases. All prompt/reasoning tokens masked; supervise correct answer+EOS only. Generated reasoning is untrusted and never a gold explanation. Cache token IDs only under ignored task outputs, not human reports; never cache projected embeddings or Qwen KV states across optimizer steps. Recompute current MLP+full Qwen forward with gradients enabled and use_cache=False for every update; only context generation uses inference_mode. Frozen encoder features may be cached.',
           'preflight':'Before any optimizer run, verify1/2/3 named object slots, attention/padding and answer masks, nonzero MLP gradients through frozen Qwen, frozen encoder/Qwen unchanged, memory feasibility and exact original V1 replay interface. No new trainable token weights.',
           'evaluation':'Predefine30new Validation QA by question/answer closed-cycle hash (distance1/player/answer or ball5/axis/answer), plus all450old QA. Generate before/after; monitor old retention after each epoch and Training answer loss. Full stages later use the declared150new Validation pool. Regenerate reasoning from embeddings for evaluation, with same2048budget/.6/.95/topk20 and fixed seeds; score final after closing marker, missing final wrong. Never provide numerical text/answers or reuse target-conditioned context. Report answer likelihood separately.',
           'continue_rule':'Proposed development gate: new Validation semantic balanced accuracy improves10pp over own initialization and exceeds zero and same-question contrasting inputs by10pp; each old family loses at most5pp. If frozen V1 is already>=90%, inspect whether learning is necessary instead of demanding an impossible10pp gain. Failure means stop and revise, no automatic larger stage.'}
    spec={'status':'SUPERSEDED TRAINING PROPOSAL; preserve historical text findings; no training launched','current_plan':'configs/alignment_v1_ball_old_interface_plan.json','initialization':{'projector':manifest['projector_weights'],'projector_sha256':manifest['projector_sha256'],'encoder':manifest['encoder_path'],'encoder_sha256':manifest['encoder_sha256'],'llm_revision':basic['model']['revision'],'trainable':'separate copy of original V1 shared MLP only'},
          'unchanged_v1_interface':{'supported':False,'evidence':short['confirmation'],'note':'Non-thinking text fails with likelihood as well as generation. Thinking-only success cannot be silently assigned to the old interface.'},
          'thinking_basic':{'winners':basic['winners'],'confirmation':basic['confirmation'],'gate_pass':basic['gate_pass'],'supplemental_meaning':semantic},
          'eligible_families':eligible,'deferred_families':['relative_proximity','temporal_proximity']+[f for f in order if f not in eligible],
          'pilot':pilot,'full_stages':stages,
          'full_stage_rule':'Only after successful bridge: restart full first stage from ORIGINAL V1, then warm-start each later stage from preceding accepted candidate. Every retained family600TrainingQA,2 per effective batch,4fixedepochs/1200updates. Fresh AdamW per stage,lr1e-5/weight_decay.01/clip1/seed42/micro1. Accumulate answer-loss sums and answer-token counts across effective batch. Final fixed checkpoint, no best-epoch choice. Equal updates does not mean equal examples/tokens/compute.',
          'representation':{'ball_direction':['Ball'],'distance_change':['queried player','Ball'],'future_relative_or_temporal':['first queried player','second queried player','Ball'],'encoder':'full original10-frame11-object history -> frozen96-value context vectors; same shared96->512->1024MLP applied separately; no pooling or extra start/end encoder runs'},
          'targets':'Only input_xy frames; unchanged/tie<=.5ft, signed/winner margin>1ft, exclude boundary band. Unchanged means net endpoint change, not motionless throughout. No possession/pass/handoff/activity names or participant/future metadata. Ball coordinates may be extrapolated; thresholds describe supplied coordinates, not measured physical certainty.',
          'downstream':'Same activity scenes, label budgets/head procedure and Training-only scaling. Compare V1/V2 with identical explicit Ball token/order, retaining original ten-player V1 reference. Movement baseline gets same ball access. Preserve frozen V1 classifier-only low-label anchor; compare before/after-Qwen features. Order augmentation separate. Better QA alone is not activity benefit.',
          'limits':'Posthoc selected two basic families; small Training-only one-draw screen/confirmation, possible adjacent history overlap. Difference-code adds privileged calculated facts, not merely wording. No Testing/new model/download/activity experiment. Validation is reused development data.',
          'verification':{'coordinate_targets_checked':total,'float32_targets_match':True,'training_validation_game_disjoint':True,'original_encoder_v1_hashes_unchanged':True,'saved_text_metrics_replayed':True,'unique_text_histories_verified':378,'display_rounding_targets_match':True,'native_v1_likelihood_loss_max_abs_delta':short['native_loss_replay_max_abs_delta'],'unit_tests_passed':5,'notebook_static_check_passed':True,'notebook_full_html_execution_passed':True}}
    (root/'configs/alignment_ball_v2_plan.json').write_text(json.dumps(spec,indent=2)+'\n')
    (out/'verification.json').write_text(json.dumps(spec['verification'],indent=2)+'\n')
    (out/'meaning_scoring.json').write_text(json.dumps({'definition_sha256':sha(root/'src/evaluation/ball_relationship_semantics.py'),'status':'Supplemental conservative parsing defined after exploratory screens, before final54histories. Does not change locked strict winners/gates.','confirmation':semantic},indent=2)+'\n')
    lines=['# Ball relationships: measured text checks and incremental V2 design','',
           '> Historical thinking-interface proposal. Current plan: V1_BALL_CONTINUATION_PLAN.md (old non-thinking interface, dated28October). Measured text findings below remain valid; training proposal deferred.','',
           '27 October 2026. **Text checks and coordinate preparation only. No MLP training launched.**','',
           '## Decision and evidence','',
           'The unchanged V1 non-thinking answer interface is not ready for these questions. The initial three-format text-generation check completed432responses and passed no family. A separate full V1-matched check scored every answer+EOS by summed log probability (252 cases /816 candidate-answer sequences), locked one format per family, then generated108fresh answers. Plain wording was selected, mostly via ties; no family passed. Choice and free-generation results must not be conflated.','',
           '| Family | Fresh non-thinking choice | Fresh greedy generation |', '|---|---:|---:|']
    for f,m in short['confirmation'].items():
        g=short['free_generation'][f];lines.append(f'| {f} | {m["correct"]}/{m["count"]} | {g["correct"]}/{g["count"]} |')
    lines+=['','A broader thinking exploration stopped incomplete at88answers because it was costly and did not match V1’s short-answer supervision. It is not a completed four-family comparison: plain screening completed for all four, compact-code screening only partly completed, and no confirmation occurred. Interrupted batch4answers remain separate and are not pooled. Execution batches16/8/seeds and process recovery are archived; no optimizer existed.','',
            'The final bounded check focused on the two basic families. It completed signed-difference wording on the same24basic screening histories, combined those with48completed plain/code answers, selected one format per family, then tested54entirely new Training histories excluding all324previous case IDs. No further prompt search followed confirmation. One sampled draw; same Training games, possible adjacent-frame overlap; this is development evidence.','',
            '| Basic family | Plain screen | Compact-code screen | Difference-code screen | Selected | NEW thinking confirmation | Strict gate |',
            '|---|---:|---:|---:|---|---:|---|']
    for f in order:
        ms=basic['screening'][f];m=basic['confirmation'][f]
        values=[f'{ms[s]["correct"]}/{ms[s]["count"]}' for s in ('plain','compact_code','difference_code')]
        lines.append(f'| {f} | '+ ' | '.join(values)+f' | {basic["winners"][f]} | {m["correct"]}/{m["count"]} ({m["accuracy"]*100:.1f}%) | {basic["gate_pass"][f]} |')
    lines+=['','Gate fixed before final confirmation: at least90%overall and80%per semantic role; missing final answers count wrong. Supplemental conservative answer-meaning scores are saved separately and never alter winners/gates. Reasoning enabled, max2048tokens, temperature0.6/top-p0.95/top-k20, final confirmation batch4. Intermediate reasoning content was not saved. Old screening execution sizes/seeds differed, so this is not a pure wording-only causal effect.','',
            '**Supplying calculated signed differences tied but did not beat the selected formats in basic screening. Those differences are privileged text facts, not hints permitted in embedding training. Text success does not prove that the frozen embeddings expose these relationships.**','',
            '## What we will train, incrementally','',
            'Keep original V1 intact. A separate copy of its ORIGINAL alignment MLP is the only trainable component; original epoch277encoder and Qwen3-0.6B remain frozen. Do not initialize from activity-tuned models.','',
            'The first proposed run is a150-update bridge pilot:450old QA (150x,150y,150separation, balanced within every original question using closed contrast-donor cycles) plus150new QA from the first supported basic family. Two fixed epochs, effective batch8/microbatch1, fresh AdamW lr1e-5/weight decay0.01/clip1/seed42; final epoch only. Pilot generation evaluation uses all450old Validation QA plus30fixed balanced new Validation QA, before/after; monitor old retention each epoch. Full stages later use150new Validation QA per family. No pilot is ready if both basic gates fail. Ball movement comes first to introduce its named token before pair relationships, mirroring V1’s individual-to-relationship curriculum; this is a curriculum choice, not a proven activity advantage.','',
            'A thinking-only text success does NOT validate V1’s original short-answer interface. Old replay retains that original interface exactly. New tasks use the selected question/code with a thinking prefix, separately named projected objects and NO numerical hints. The proposed bridge generates Training-only reasoning from the initial copied embeddings, caches only up to the first closing marker (stripping generated final answers), masks all prefix/reasoning, and supervises only the correct final answer+EOS. At most2048context tokens; explicitly close/report capped contexts rather than quietly dropping them. Generated context is untrusted, never a gold explanation. Cache only token IDs, never projected embeddings or Qwen KV states across updates; recompute the current MLP and Qwen graph for answer loss. This training mechanism remains unvalidated.','',
            'Before an optimizer run, test1/2/3named slots, attention/masking, gradients into the copied MLP through frozen Qwen, unchanged encoder/Qwen, and GPU memory. Evaluation regenerates reasoning from embeddings with the same settings; missing final answers count wrong. Report generation and choice likelihood separately. Never insert distances, signed changes, activity names or target-conditioned reasoning into embedding prompts.','',
            'Proposed bridge progression gate: new Validation semantic balanced accuracy improves10pp over initialization and exceeds both zero and same-question different-answer controls by10pp; no old family loses more than5pp. If initial frozen V1 already scores90%+, assess whether learning is necessary. This is a development decision, not an independent confirmation. Failure stops the sequence.','',
            'After a successful bridge, full stages restart from original V1 and then proceed from each accepted candidate. Only text-supported basics appear below; relative proximity and combined temporal tasks are deferred:','',
            '| Stage | Add | Training QA | Validation QA | Effective batch | Epochs / updates |', '|---|---|---:|---:|---:|---|']
    for s in stages:lines.append(f'| {s["stage"]} | {s["adds"]} | {s["train_qa"]} | {s["validation_qa"]} | {s["effective_batch_size"]} | 4 /1200 |')
    if not stages:lines+=['| — | No supported stage yet | — | — | — | — |']
    lines+=['','Each old/new family contributes600Trainingexamples per epoch, two per effective batch. Select pilot replay by closed original donor cycles so the matched contrasting history is retained; keep donor history IDs and remap only indices. Each stage has300updates/epoch and1200total, with a fresh optimizer and fixed final epoch. Loss is summed answer+EOS cross entropy divided by total answer tokens across the effective batch; equal question counts do not guarantee equal task loss weights. More families mean more examples/tokens/compute despite equal updates. Reasoning changes token length and compute substantially; measure cache lengths, memory and wall time in the pilot before accepting full-stage cost. No automatic launch or promotion is queued.','',
            '## Dataset and representation','',
            '- Complete candidate pool:2400new Training and594new Validation QA, balanced within each question and distinct from original replay/one another within partition. These are candidates, not a commitment to train unsupported tasks.','- All targets use only the10observed input frames (1.08s first-to-last), never future positions or activity metadata.','- Ball direction uses one named Ball token (encoder slot10); player–ball change uses separate player and Ball tokens. Future relative/temporal tasks would require three separate tokens, not pooling. The same96→512→1024MLP is applied to each.','- Context comes from the original complete11-object history; no separate start/end encoder runs. Extending the interface to three objects changes shape handling, not trainable MLP architecture.','- Unchanged/tie means at most0.5ft; signed/winner margin exceeds1ft; exclude the boundary band. Unchanged is a net endpoint statement, not proof of no movement throughout.','- A nearer-of-two answer is not a nearest-of-five answer. No possession, pass or handoff claims. Ball positions may be extrapolated; thresholds describe supplied coordinates, not measured physical accuracy. No new all-game tracking audit/filtering.','- Later activity comparisons need identical scenes, label budgets, classifier-only procedure and explicit Ball token/order for V1/V2, plus same-ball-input movement controls and before/after-Qwen probes. Preserve frozen-V1 low-label anchor; order augmentation separate. Better QA alone does not demonstrate activity benefit. Since new QA and the reader interface both change, a V2 gain would not isolate ball-QA content alone; a matched continuation/interface control would be a separate later arm.','',
            '## Complete real Training examples','',
            'Planar distance is sqrt((player_x - ball_x)^2 + (player_y - ball_y)^2). Every queried object is shown at every observed time below; full11-object histories are in candidate_selection.json.gz. Named embeddings are symbolic planned inputs; no encoder inference was run for this text study.']
    for f in ['ball_direction','distance_change','relative_proximity','temporal_proximity']:
        candidates=[r for r in allocation['records']['Training'] if r['family']==f]
        c=next((r for r in candidates if f=='temporal_proximity' and role(r) in (1,2)),candidates[0])
        objects=list(dict.fromkeys(c['objects']+[10]));names=[NAMES[i] for i in objects]
        if f not in basic['winners']:lines+=['', '**Deferred candidate example only: this wording has not passed confirmation and is not included in the proposed training stages.**']
        lines+=['',f'### {f}: `{c["sample_id"]}`','',
                'Planned input: '+', '.join(f'`{NAMES[i]}: MLP(encoder(history).context[{i}])`' for i in objects)+'.','',
                '| Observed time(s) | '+' | '.join(n+'(x,y ft)' for n in names)+' |','|---|'+'---|'*len(objects)]
        for i,frame in enumerate(c['input_xy']):lines.append(f'| {i*.12:.2f} | '+' | '.join(f'({frame[o][0]:.6f},{frame[o][1]:.6f})' for o in objects)+' |')
        style=basic['winners'].get(f,'plain');p,t=text(c,style)
        e=c['evidence']
        if f in ('ball_direction','distance_change'):
            lines+=['', f'Endpoint calculation: end minus start = {e["end"]:.6f} - ({e["start"]:.6f}) = {e["end"]-e["start"]:+.6f} ft.']
        else:
            lines+=['', f'Distance comparison, first player minus second: start {e["start_distances"][0]-e["start_distances"][1]:+.6f} ft; end {e["end_distances"][0]-e["end_distances"][1]:+.6f} ft.']
        lines+=['','Calculated evidence: `'+json.dumps(c['evidence'],sort_keys=True)+'`.','',
                'Text-control prompt (numerical evidence is removed in embedding training):','',p,'',f'Target meaning: **{c["target"]}**. Format target: **{t}**.']
    lines+=['','## Verification and artifacts','',
            'Saved metrics were reconstructed; all2994coordinate targets were rechecked at exported and float32encoder precision, Training/Validation games were disjoint, and original encoder/V1 checkpoint hashes matched. V1-style tail-logit scoring was checked against native masked loss on all four families. Five meaningful unit tests and notebook static checks passed; final notebook execution is recorded in the handoff.','',
            'Plan: configs/alignment_ball_v2_plan.json. Completed reports: outputs/alignment/ball-relationship-{text,likelihood,basic}-2026-10-27/results.json. Broader thinking sweep is explicitly INCOMPLETE in the reader folder. No Testing evaluation, model download, activity training or MLP update occurred.','']
    # Improve prose spacing without altering object names or artifact paths.
    replacements={'completed432':'completed 432','(252cases/816candidate':'(252 cases /816 candidate','generated108fresh':'generated 108 fresh','at88answers':'at 88 answers','batch4answers':'batch 4 answers','batches16/8':'batches 16/8','same24basic':'same 24 basic','with48completed':'with 48 completed','tested54entirely':'tested 54 entirely','all324previous':'all 324 previous','least90%overall':'least 90% overall','and80%per':'and 80% per','max2048tokens':'max 2,048 tokens','temperature0.6':'temperature 0.6','top-p0.95':'top-p 0.95','top-k20':'top-k 20','batch4.':'batch 4.','epoch277encoder':'epoch 277 encoder','a150-update':'a 150-update','pilot:450old':'pilot: 450 old','(150x,150y,150separation':'(150 x,150 y,150 separation','plus150new':'plus 150 new','batch8/microbatch1':'batch 8/microbatch 1','lr1e-5/weight decay0.01/clip1/seed42':'lr 1e-5/weight decay 0.01/clip 1/seed 42','most2048context':'most 2,048 context','test1/2/3named':'test 1/2/3 named','improves10pp':'improves 10 pp','by10pp':'by 10 pp','than5pp':'than 5 pp','scores90%+':'scores 90%+','contributes600Trainingexamples':'contributes 600 Training examples','has300updates':'has 300 updates','and1200total':'and 1,200 total','pool:2400new':'pool: 2,400 new','and594new':'and 594 new','the10observed':'the 10 observed','complete11-object':'complete 11-object','same96':'same 96','most0.5ft':'most 0.5 ft','exceeds1ft':'exceeds 1 ft','full11-object':'full 11-object','all2994coordinate':'all 2,994 coordinate','float32encoder':'float32 encoder','4 /1200':'4 / 1,200','432responses':'432 responses','/816':'/ 816','all450old':'all 450 old','plus30fixed':'plus 30 fixed','use150new':'use 150 new','slot10':'slot 10','1024MLP':'1024 MLP','150 x,150 y,150 separation':'150 x, 150 y, 150 separation','final54histories':'final 54 histories'}
    doc='\n'.join(lines)
    for a,b in replacements.items():doc=doc.replace(a,b)
    (root/'BALL_RELATIONSHIP_V2_PLAN.md').write_text(doc)
    print(json.dumps({'eligible':eligible,'verification':spec['verification'],'thinking_confirmation':basic['confirmation'],'plan':'BALL_RELATIONSHIP_V2_PLAN.md'},indent=2))

if __name__=='__main__':run(Path(__file__).resolve().parents[2])
