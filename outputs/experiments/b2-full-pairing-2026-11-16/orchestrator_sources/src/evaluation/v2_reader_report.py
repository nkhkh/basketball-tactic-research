"""Replay saved V2 reader/preflight metrics and document the training hold."""
import json
from pathlib import Path
import shutil
import torch
from src.data.movement_pairs import file_hash
from src.evaluation.v2_reader_preflight import summarize
from src.evaluation.v2_reader_review import score_rows


def run(root):
    base=root/'outputs/alignment'
    initial_folder=base/'alignment-v2-qwen1.7b-reader-2026-10-28'
    review_folder=base/'alignment-v2-qwen1.7b-reader-review-2026-10-28'
    delta_folder=base/'alignment-v2-qwen1.7b-reader-delta-2026-10-28'
    gradient_folder=base/'alignment-v2-qwen1.7b-gradient-preflight-2026-10-28'
    initial=json.loads((initial_folder/'results.json').read_text())
    review=json.loads((review_folder/'results.json').read_text())
    gradient=json.loads((gradient_folder/'results.json').read_text())
    delta=json.loads((delta_folder/'results.json').read_text()) if (delta_folder/'results.json').exists() else None
    ids={r['sample_id'] for r in initial['answers']}
    assert len(initial['answers'])==len(ids)==144
    assert not {r['sample_id'] for r in initial['answers'] if r['split']=='screen'}&{r['sample_id'] for r in initial['answers'] if r['split']=='confirm'}
    assert all(r['partition']=='Training' for r in initial['answers'])
    for split,key in [('screen','screen'),('confirm','confirmation')]:
        values=[r for r in initial['answers'] if r['split']==split]
        for r in values:assert r['strict_correct']==(r['generated'].lower().rstrip('.').strip()==r['target'])
        assert summarize(values)==initial[key]
    for key in ('echo','simple_integer','generation32'):
        assert score_rows(review[key]['answers'])==review[key]['metrics']
    for r in review['choice']['answers']:
        assert r['prediction']==max(r['scores'],key=lambda a:r['scores'][a]['log_likelihood'])
        assert r['correct']==(r['prediction']==r['target'])
    for family,m in review['choice']['metrics'].items():
        values=[r for r in review['choice']['answers'] if r['family']==family]
        assert m['correct']==sum(r['correct'] for r in values) and m['count']==len(values)
    assert gradient['status']=='passed' and gradient['optimizer_steps']==0 and not gradient['learned_v1_weights_loaded']
    state=torch.load(root/'outputs/checkpoints/alignment/alignment-v2-qwen1.7b-gradient-preflight-2026-10-28/fresh-initial.pt',map_location='cpu',weights_only=True)
    assert state['optimizer_steps']==0 and not state['learned_weights_loaded']
    assert sum(v.numel() for v in state['projector_state'].values())==gradient['projector_parameters']
    setup=json.loads((root/'outputs/llm_setup/qwen3-1.7b-2026-10-28/setup.json').read_text())
    for p,h in setup['original_hashes_unchanged'].items():assert file_hash(root/p)==h
    lines=['# V2 Qwen3-1.7B reader review — 28 October 2026','',
        '**Status: MLP training remains on hold.** User initially authorized training, then chose “Review the reader first” '
        'after the fixed reader check failed. No optimizer step, new model download, Validation/Testing evaluation, or activity run occurred.', '',
        'The installed 1.7B model loads and supports gradients through a fresh MLP. The tested non-thinking word-answer reader '
        'does not yet meet the planned reliability heuristic. This is not proof that an MLP could not learn, or that other '
        'prompts/decoding/thinking configurations would fail. V1 already showed some embedding learning despite weak numerical-text reading.', '',
        '## Fixed reader check', '',
        '54 screen and 90 disjoint confirmation histories from the existing six Training games. '
        'Same observed H10 facts and question definitions; one locked prompt, greedy non-thinking max8, float32/eager. '
        'Balanced target words, with Ball also balanced by x/y. No prompt selection or Validation/Testing access. '
        'Gate: each family at least90% strict and each target at least80%; a development heuristic.', '',
        '| Family | Correct / confirmation | Strict accuracy | 32-token accuracy, same cases | Word+EOS choice accuracy |',
        '|---|---:|---:|---:|---:|']
    for f,m in initial['confirmation'].items():
        long=review['generation32']['metrics'][f];choice=review['choice']['metrics'][f]
        lines.append(f"| {f} | {m['correct']}/{m['count']} | {100*m['accuracy']:.2f}% | {100*long['strict_accuracy']:.2f}% | {100*choice['accuracy']:.2f}% |")
    lines += ['', 'Increasing the generation budget to32 did not improve strict accuracy. '
        'The two distance families often echo numerical facts or continue calculations instead of returning a word. '
        'At32 tokens, distance-family cap counts were '
        f"{review['generation32']['metrics']['separation']['cap_hits']}/15 player-pair and "
        f"{review['generation32']['metrics']['player_ball']['cap_hits']}/15 player–Ball. "
        'Likelihood scoring removes free-generation formatting as a requirement but still falls below the gate. '
        'The keyword-based “meaning” diagnostic is only a unique-answer-word mention check, not a full semantic judge.', '',
        'Examples below are from the original confirmation set; numeric facts are privileged reader inputs, not embedding hints.', '',
        '| Family | Initial → final feet | Expected | Generated |', '|---|---|---|---|']
    for family in ('x_direction','y_direction','ball_movement','player_ball'):
        example=next(r for r in initial['answers'] if r['split']=='confirm' and r['family']==family and r['target']=='unchanged')
        e=example['numeric_facts'];text=example['generated'].replace('|','/').replace('\n',' ')
        lines.append(f"| {family} | {e['initial']:.6f} → {e['final']:.6f} | {example['target']} | {text} |")
    lines += ['',
        '## Diagnostic controls', '',
        f"All7 requested answer words were copied exactly: {review['echo']['metrics']['word_copy']['strict_correct']}/7. "
        'Official chat-template tokenization also matched its rendered-text tokenization exactly. '
        'This rules out a general inability to emit these words and found no template/tokenization mismatch.', '',
        '| Same questions, simple synthetic values10→7/13/10 | Correct / count |', '|---|---:|']
    for f,m in review['simple_integer']['metrics'].items():lines.append(f"| {f} | {m['strict_correct']}/{m['count']} |")
    lines += ['', 'Synthetic controls are tiny diagnostics, not independent performance estimates. '
        'Several failures remain even with simple values, so difficult decimal subtraction alone does not explain everything.', '']
    if delta:
        new_ids={r['sample_id'] for r in delta['answers']}
        assert len(new_ids)==90 and not new_ids&ids and len(delta['answers'])==180
        assert {r['format'] for r in delta['answers']}=={'endpoint','delta'}
        for style in ('endpoint','delta'):
            assert score_rows([r for r in delta['answers'] if r['format']==style])==delta['metrics'][style]
        lines += ['## Paired endpoint versus calculated-change diagnostic', '',
            'One additional format was fixed before running90 NEW Training histories, excluding all earlier144 IDs. '
            'Each history received both endpoint facts and its calculated end-minus-start value, with the same question, '
            'system, greedy non-thinking decoding and32-token budget. There was no further prompt search.', '',
            '| Family | Endpoint facts | Calculated change |', '|---|---:|---:|']
        for f,m in delta['metrics']['endpoint'].items():
            other=delta['metrics']['delta'][f]
            lines.append(f"| {f} | {m['strict_correct']}/{m['count']} ({100*m['strict_accuracy']:.2f}%) | {other['strict_correct']}/{other['count']} ({100*other['strict_accuracy']:.2f}%) |")
        lines += ['',f"Whole-curriculum heuristic passed: endpoint={delta['gate']['endpoint']}, calculated-change={delta['gate']['delta']}.", '',
            'Calculated change is privileged numerical text evidence derived only from observed frames. '
            'It is not an answer label, but it removes the arithmetic step. It will not be inserted into embedding prompts. '
            'Success here would not prove that projected movement embeddings or activity classification improve.', '']
    max_driver=max(c[k]['driver_allocated_bytes'] for c in gradient['checks'] for k in ('memory_before','memory_after_forward','memory_after_backward'))
    native=next(c for c in gradient['checks'] if c['native_loss_delta'] is not None)
    lines += ['## Non-training gradient/memory preflight', '',
        f"Fresh seed42 MLP96→512→2048 ({gradient['projector_parameters']:,} parameters), no learned V1 weights. "
        'Real one-player and separate player/Ball inputs produced nonzero gradients into the MLP and each queried vector '
        'through frozen Qwen. The original encoder/Qwen remained frozen, all original hashes were preserved, '
        'and the fresh initial MLP tensors remained unchanged.', '',
        f"Answer-token-only vocabulary logits matched native masked causal loss within {native['native_loss_delta']:.3g}; "
        'all four MLP parameter gradients matched within the predeclared tolerance. A padded mixed1/2-object CPU unit check also passed. '
        f'Sampled maximum driver allocation was {max_driver/1e9:.2f}GB; this is not a continuous peak measurement. '
        'Microbatch1 is feasible in these tests.', '',
        '## Prepared training, not executed', '',
        '`configs/alignment_v2_player_x_1_7b.json` specifies the first stage: exact600Training/150Validation xQA, '
        'fresh seed42 MLP,6fixed epochs/900updates,batch4/micro1,AdamWlr1e-4,wd.01,clip1. '
        'No training runner/optimizer was launched; full stage execution remains deferred pending reader/interface review. '
        'No two-epoch pilot or reduced-data training took place.', '',
        '## Interpretation', '',
        'The current fixed short-answer interface fails the planned reader heuristic. Formatting contributes to distance-generation errors, '
        'but poor answer-choice scores and systematic direction/unchanged errors show that formatting is not the only issue. '
        'This review is limited to the stated non-thinking greedy protocols; it is not a broad model capability benchmark or a pure model-size comparison. '
        'The long-thinking branch, recommended sampling configurations, and4B-Instruct have not been tested here. '
        'Further prompt/interface work needs its own fixed protocol and fresh confirmation. Do not begin the prepared MLP run automatically.', '']
    (root/'V2_READER_PREFLIGHT.md').write_text('\n'.join(lines))
    receipt={'initial_reader_metric_replay_passed':True,'review_metric_replay_passed':True,
        'paired_delta_metric_replay_passed':bool(delta),'gradient_preflight_passed':True,'optimizer_steps':0,
        'originals_preserved':True,'model_inference_during_report':False,
        'artifact_sha256':{str(p.relative_to(root)):file_hash(p) for p in [initial_folder/'results.json',review_folder/'results.json',gradient_folder/'results.json']+([delta_folder/'results.json'] if delta else [])}}
    (review_folder/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('Saved-reader metrics and fresh-MLP preflight verified; training remains on hold')

if __name__=='__main__':run(Path(__file__).resolve().parents[2])
