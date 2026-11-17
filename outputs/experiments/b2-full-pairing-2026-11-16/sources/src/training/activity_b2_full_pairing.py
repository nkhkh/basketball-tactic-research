"""B2 activity classification: six frozen-head + six joint fits from the final B2 projector.

Protocol: FINAL_B2_FULL_PAIRING_PLAN_2026_11_15.md section 6-8 and the design-dated
configs/alignment_b2_full_pairing_2026_11_15_plan.json (never edited; the authorized run
names come from src.training.b2_preparation and are documented in the runbook).

Every fit starts from the ORIGINAL encoder277 plus B2's own fixed-final stage-6 projector
(outputs/checkpoints/alignment/<B2 run>/stage6/epoch4.pt). Qwen is frozen throughout.

* frozen mode: encoder/projector/Qwen frozen; only a new 6144->2 head learns, exactly the
  reference ``alignment_only-three_ball`` head-only policy (cached features, CPU head).
* joint mode: encoder/projector/head learn with frozen Qwen, exactly the reference
  ``three-ball`` joint policy (activity-three-ball-joint-label-budget-2026-11-01).

Selection is the original maximum Validation balanced accuracy (exact ties: lower weighted
Validation CE); F1 is a reporting focus only. All twelve selections are locked before any
new Testing inference. Primary Testing = original 178 scenes for all twelve; the locked C83
secondary panel only for the three 565-label joint fits. Inputs for both panels come from the
existing final-ABC robustness panel (no regeneration).

``run(root)`` without flags only describes the plan and writes nothing.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import torch
from torch import nn

from src.data.movement_pairs import file_hash
from src.training import b2_preparation as prep

ACTIVITY_RUN = prep.ACTIVITY_RUN_NAME
ALIGNMENT_RUN = prep.RUN_NAME
FINAL_PROJECTOR = f'outputs/checkpoints/alignment/{ALIGNMENT_RUN}/stage6/epoch4.pt'
ALIGNMENT_COMPLETE = f'outputs/alignment/{ALIGNMENT_RUN}/complete.json'
# Accepted spellings for the final-checkpoint hash in the QA runner's complete.json.
ALIGNMENT_HASH_KEYS = ('final_checkpoint_sha256', 'stage6_checkpoint_sha256', 'checkpoint_sha256')
ENCODER = 'outputs/checkpoints/encoders/movement-epoch-277-v1/encoder.pt'
ENCODER_SHA256 = '134329d275eec9ff872a0a9b648f64c410d543087f3348e7da3aebcf522b784a'
CORRECT_GROUP = 'outputs/checkpoints/alignment/alignment-v2-temporal-team-mixed-2026-10-30/B/epoch4.pt'
NETS_STUDY = 'activity-nets-language-label-budget-2026-11-01'
JOINT_STUDY = prep.JOINT_STUDY
FROZEN_STUDY = prep.FROZEN_STUDY
ABC_STUDY = prep.ABC_STUDY
DATA_MANIFEST = 'data/processed/two_second_v1/manifest.json'
ABC_PANEL = f'outputs/classification/{ABC_STUDY}/robustness/panel.json'
FROZEN_REFERENCE_TRAINING_FEATURES = (f'outputs/checkpoints/classification/{NETS_STUDY}/'
                                      'embedding_token_readouts/original_alignment__features.pt')
JOINT_REFERENCE_INITIAL_FEATURES = f'outputs/checkpoints/classification/{JOINT_STUDY}/initial_features.pt'
FROZEN_REFERENCE_TESTING_FEATURES = f'outputs/checkpoints/classification/{FROZEN_STUDY}/Testing_features.pt'
MODES = ('frozen', 'joint')
BUDGETS = {140: 25, 565: 100}
SEEDS = (42, 7, 123)
OFFSETS = list(range(0, 49, 3))
PERMUTATION = [1, 2, 3, 4, 0, 6, 7, 8, 9, 5, 10]
NAMES = [f'{w} {g}' for w in ('Earlier', 'Middle', 'Later') for g in ('Offense', 'Defense', 'Ball')]
BALL_POSITIONS = (2, 5, 8)
WIDTH = 6144
PROJECTED_TOLERANCE = 1e-4
QWEN_TOLERANCE = 2e-3
PRIMARY_COUNT, PRIMARY_HANDOFFS, SECONDARY_COUNT, SECONDARY_HANDOFFS = 178, 23, 83, 18


# ----------------------------------------------------------------------------- pure helpers
def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    prep.write(path, value)


def write_once(path, value):
    return prep.write_once(path, value)


def paths(root):
    """Every path this activity stage reads or writes. Pure; creates nothing."""
    root = Path(root)
    out = root / 'outputs/classification' / ACTIVITY_RUN
    saved = root / 'outputs/checkpoints/classification' / ACTIVITY_RUN
    return {'root': root, 'out': out, 'saved': saved, 'fits_out': out / 'fits', 'fits_saved': saved / 'fits',
            'protocol': out / 'protocol.json', 'schedule': out / 'schedule.json', 'subsets': out / 'subsets.json',
            'runtime_hashes': out / 'runtime_hashes.json', 'preflight': out / 'preflight.json',
            'execution_lock': out / 'execution_lock.json', 'testing_lock': out / 'testing_lock.json',
            'testing_inputs': out / 'Testing_inputs.json', 'replay': out / 'reference_replay.json',
            'complete': out / 'complete.json', 'live': out / 'live.json', 'pause': out / 'pause.json',
            'features': saved / 'features.pt', 'testing_frozen_features': saved / 'Testing_frozen_features.pt',
            'reports': out / 'reports', 'completion_verification': out / 'completion_verification.json',
            'results_md': root / 'B2_FULL_PAIRING_RESULTS.md',
            'final_projector': root / FINAL_PROJECTOR, 'alignment_complete': root / ALIGNMENT_COMPLETE}


def fit_id(mode, seed, pct):
    return f'b2_{mode}-three_ball-seed{seed}-pct{pct:03d}'


def reference_fit(mode, seed, pct):
    """Correct-pair reference fit (study, fit id) for a B2 fit. Frozen: alignment_only head; joint: three-ball."""
    if mode == 'frozen':
        return FROZEN_STUDY, f'alignment_only-three_ball-seed{seed}-pct{pct:03d}'
    if mode == 'joint':
        return JOINT_STUDY, f'three-ball-seed{seed}-pct{pct:03d}'
    raise ValueError(mode)


def schedule():
    """Twelve fits: frozen first (cheap CPU heads), then joint. Fixed before any fit."""
    specs = []
    for mode in MODES:
        for seed in SEEDS:
            for count, pct in BUDGETS.items():
                study, reference = reference_fit(mode, seed, pct)
                specs.append({'fit_id': fit_id(mode, seed, pct), 'mode': mode, 'readout': 'three_ball',
                              'seed': seed, 'pct': pct, 'subset_key': f'seed{seed}-pct{pct:03d}',
                              'Training_count': count, 'Validation_count': 184, 'max_epochs': 30,
                              'reference_study': study, 'reference_fit_id': reference,
                              'trainable': ['head'] if mode == 'frozen' else ['encoder', 'projector', 'head'],
                              'frozen': ['encoder', 'projector', 'Qwen'] if mode == 'frozen' else ['Qwen'],
                              'start': 'original encoder277 + B2 fixed-final stage6 projector',
                              'activity_tuned_start': False})
    return specs


def activity_config(plan):
    """Classifier policy copied from the reference studies; asserted against the B2 plan."""
    c = plan['classification']
    cfg = {'batch_size': 8, 'microbatch': 4, 'preflight_fallback_microbatch': 1, 'encoder_lr': 1e-5,
           'projector_lr': 1e-5, 'head_lr': 1e-3, 'head_l2': .01, 'clip_each_component': 1., 'max_epochs': 30,
           'patience': 8, 'meaningful_BACC_delta': .001, 'recovery_every_updates': 10,
           'frozen_feature_batch': 4, 'joint_feature_batch': 8, 'frozen_evaluation_chunk': 64}
    expected = {'batch': cfg['batch_size'], 'microbatch': cfg['microbatch'], 'encoder_lr_joint': cfg['encoder_lr'],
                'projector_lr_joint': cfg['projector_lr'], 'head_lr': cfg['head_lr'],
                'clip_each_component': cfg['clip_each_component'], 'max_epochs': cfg['max_epochs'],
                'patience': cfg['patience'], 'meaningful_balanced_accuracy_delta': cfg['meaningful_BACC_delta'],
                'budgets': list(BUDGETS), 'seeds': list(SEEDS), 'new_fits': 12, 'validation_scenes': 184}
    bad = {k: (c.get(k), v) for k, v in expected.items() if c.get(k) != v}
    if bad or plan['integrity']['activity_recovery_updates'] != cfg['recovery_every_updates']:
        raise RuntimeError(f'B2 plan classification policy differs from the reference policy: {bad}')
    if plan['integrity']['projected_permutation_tolerance'] != PROJECTED_TOLERANCE or \
            plan['integrity']['existing_post_Qwen_feature_parity_tolerance'] != QWEN_TOLERANCE:
        raise RuntimeError('B2 numerical gates differ from the fixed tolerances')
    return cfg


def head_for(seed):
    """Reference rule: 6144->2 linear, normal(std=.01) weights, zero bias under the paired seed."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head = nn.Linear(WIDTH, 2)
        nn.init.normal_(head.weight, std=.01)
        nn.init.zeros_(head.bias)
    return head


def training_scaling(features):
    """Selected-Training-only mean/population std (float64), std<1e-6 -> 1; identical to the reference rule."""
    x = features.double()
    mean, std = x.mean(0), x.std(0, unbiased=False)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    return mean.float(), std.float()


def class_weights(labels):
    return len(labels) / (2 * torch.bincount(labels, minlength=2).float())


def head_penalty(head, coefficient):
    return coefficient * sum(layer.weight.square().sum() for layer in head.modules() if isinstance(layer, nn.Linear)) / 2


def improved(candidate, best):
    if best is None:
        return True
    return (candidate['balanced_accuracy'] > best['balanced_accuracy'] or
            (candidate['balanced_accuracy'] == best['balanced_accuracy']
             and candidate['weighted_cross_entropy'] < best['weighted_cross_entropy']))


def selection_from_history(history, delta):
    """Replay best/patience state from saved per-epoch Validation metrics."""
    best = best_epoch = None
    meaningful, bad = -1., 0
    for entry in history:
        metric = entry['Validation']
        if improved(metric, best):
            best, best_epoch = metric, entry['epoch']
        if metric['balanced_accuracy'] > meaningful + delta:
            meaningful, bad = metric['balanced_accuracy'], 0
        else:
            bad += 1
    return {'best': best, 'best_epoch': best_epoch, 'meaningful': meaningful, 'bad': bad}


def stopping_valid(history, max_epochs, patience):
    """Fit stops exactly at max_epochs or the first epoch at which patience is exhausted."""
    if not history or [h['epoch'] for h in history] != list(range(1, len(history) + 1)):
        return False
    used = [h['patience_used'] for h in history]
    if any(value >= patience for value in used[:-1]):
        return False
    return len(history) == max_epochs or used[-1] >= patience


def validate_recovery(state, count, cfg):
    """Recovery consistency: counters/order/position/Adam steps/history-derived patience/finite weights."""
    position, epoch, updates = (state[key] for key in ('position', 'epoch', 'updates'))
    per_epoch = math.ceil(count / cfg['batch_size'])
    assert 1 <= epoch <= cfg['max_epochs'] + 1, 'epoch out of range'
    assert 0 <= position <= count, 'position out of range'
    assert position == count or position % cfg['batch_size'] == 0, 'position not on a batch boundary'
    assert updates == (epoch - 1) * per_epoch + math.ceil(position / cfg['batch_size']), 'update counter inconsistent'
    if state['order'] is None:
        assert position == 0, 'position without order'
    else:
        assert sorted(state['order'].tolist()) == list(range(count)), 'order is not a permutation'
    steps = [int(value['step']) for value in state['optimizer_state']['state'].values()]
    assert all(step == updates for step in steps), f'Adam steps {set(steps)} differ from updates {updates}'
    if updates:
        assert steps, 'missing Adam state after updates'
    assert len(state['history']) == epoch - 1, 'history length differs from completed epochs'
    replay = selection_from_history(state['history'], cfg['meaningful_BACC_delta'])
    assert replay['best_epoch'] == state['best_epoch'] and replay['best'] == state['best'], 'best selection differs'
    assert replay['bad'] == state['bad'] and replay['meaningful'] == state['meaningful'], 'patience state differs'
    for key in ('encoder_state', 'projector_state', 'head_state'):
        if state.get(key) is not None:
            assert all(torch.isfinite(v).all() for v in state[key].values() if v.is_floating_point()), f'nonfinite {key}'
    return True


def adam_steps(optimizer_state):
    return sorted({int(value['step']) for value in optimizer_state['state'].values()})


def cpu_state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def atomic_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def mps_available():
    return torch.backends.mps.is_available()


def rng_snapshot():
    return {'cpu_rng': torch.get_rng_state(), 'mps_rng': torch.mps.get_rng_state() if mps_available() else None}


def restore_rng(state):
    torch.set_rng_state(state['cpu_rng'])
    if state.get('mps_rng') is not None and mps_available():
        torch.mps.set_rng_state(state['mps_rng'])


def score(labels, predictions):
    """Same binary metric dictionary as the reference studies (src.evaluation.embedding_probe.score)."""
    from src.evaluation.embedding_probe import score as reference_score
    return reference_score(labels, predictions)


def metric_bundle(truth, logits, rows, weights):
    predictions = logits.argmax(1)
    metric = score(truth, predictions)
    metric['weighted_cross_entropy'] = float(nn.functional.cross_entropy(logits, truth, weight=weights, reduction='sum')
                                             / weights[truth].sum())
    metric['by_game'] = {g: score(truth[mask], predictions[mask]) for g in sorted({r['game_id'] for r in rows})
                         for mask in [torch.tensor([r['game_id'] == g for r in rows])]}
    return metric, predictions


def verify_permutation_parity(reference, permuted, projected_reference, projected_permuted):
    """Within-team order invariance: projected vectors 1e-4, post-Qwen features 2e-3 (fixed gates)."""
    torch.testing.assert_close(projected_permuted, projected_reference, atol=PROJECTED_TOLERANCE, rtol=PROJECTED_TOLERANCE)
    torch.testing.assert_close(permuted, reference, atol=QWEN_TOLERANCE, rtol=QWEN_TOLERANCE)
    return {'projected_atol_rtol': PROJECTED_TOLERANCE, 'feature_atol_rtol': QWEN_TOLERANCE,
            'maximum_projected_delta': float((projected_permuted - projected_reference).abs().max()),
            'maximum_feature_delta': float((permuted - reference).abs().max())}


def verify_prediction_replay(current, historical, tolerance=QWEN_TOLERANCE):
    """Exact original-scene prediction replay; features/logits within the disclosed 2e-3 tolerance."""
    assert [r['window_id'] for r in current['rows']] == [r['window_id'] for r in historical['rows']]
    assert torch.equal(current['labels'], historical['labels'])
    keys = [k for k in ('features', 'logits') if k in current and k in historical]
    for key in keys:
        torch.testing.assert_close(current[key], historical[key], atol=tolerance, rtol=tolerance)
    different = current['predictions'] != historical['predictions']
    if different.any():
        raise RuntimeError(f'Reference prediction replay differs on {int(different.sum())} scenes; investigate, do not continue')
    return {'status': 'passed', 'compared': keys, 'atol': tolerance, 'rtol': tolerance,
            'maximum_logit_delta': float((current['logits'] - historical['logits']).abs().max())}


def id_digest(rows):
    return hashlib.sha256(json.dumps([r['window_id'] for r in rows], separators=(',', ':')).encode()).hexdigest()


def describe(root):
    return {'status': 'PLAN_ONLY_NO_SIDE_EFFECTS', 'activity_run_name': ACTIVITY_RUN, 'alignment_run_name': ALIGNMENT_RUN,
            'start_projector': FINAL_PROJECTOR, 'fits': [s['fit_id'] for s in schedule()], 'new_fits': 12,
            'modes': {'frozen': 'head only; encoder/projector/Qwen frozen', 'joint': 'encoder/projector/head; Qwen frozen'},
            'selection': 'max Validation balanced accuracy; exact ties lower weighted CE',
            'Testing': 'after all12 selections locked: original178 for all12; locked C83 for the three 565-label joint fits',
            'commands': {'train': '.venv/bin/python -u -m src.training.activity_b2_full_pairing --train',
                         'resume': '.venv/bin/python -u -m src.training.activity_b2_full_pairing --train --resume',
                         'preflight_only': '.venv/bin/python -u -m src.training.activity_b2_full_pairing --preflight'},
            'writes': False}


# ----------------------------------------------------------------------------- provenance / metadata
def verify_alignment_complete(root):
    """B2 QA must be complete and its fixed-final stage-6 projector hash-matched before any activity work."""
    p = paths(root)
    if not p['alignment_complete'].exists():
        raise FileNotFoundError(f'{ALIGNMENT_COMPLETE} missing: B2 QA alignment is not complete')
    complete = read(p['alignment_complete'])
    if str(complete.get('status', '')).lower() not in ('complete', 'pass', 'passed'):
        raise RuntimeError(f'B2 QA alignment not complete: {complete.get("status")}')
    expected = next((complete[k] for k in ALIGNMENT_HASH_KEYS if k in complete), None)
    if expected is None:
        raise RuntimeError(f'B2 QA complete.json lacks a final-checkpoint hash ({ALIGNMENT_HASH_KEYS}); integrate before running')
    actual = file_hash(p['final_projector'])
    if actual != expected:
        raise RuntimeError('B2 final stage-6 projector hash differs from QA complete.json')
    if 'final_checkpoint' in complete and complete['final_checkpoint'] != FINAL_PROJECTOR:
        raise RuntimeError(f'B2 QA final checkpoint is {complete["final_checkpoint"]}, expected {FINAL_PROJECTOR}')
    for key in ('optimizer_updates', 'total_updates'):
        if key in complete and complete[key] != 7700:
            raise RuntimeError(f'B2 QA {key}={complete[key]}, expected 7700')
    state = torch.load(p['final_projector'], map_location='cpu', weights_only=True)
    if 'projector_state' not in state:
        raise RuntimeError('B2 final checkpoint lacks projector_state')
    if 'stage' in state and state['stage'] != 6:
        raise RuntimeError(f'B2 final checkpoint stage={state["stage"]}, expected 6')
    if 'updates' in state and state['updates'] != 2000:
        raise RuntimeError(f'B2 final checkpoint stage updates={state["updates"]}, expected 2000')
    if 'optimizer_state' in state and state['optimizer_state']['state'] and adam_steps(state['optimizer_state']) != [2000]:
        raise RuntimeError('B2 final checkpoint Adam steps differ from 2000 stage-6 updates')
    return {'checkpoint': FINAL_PROJECTOR, 'sha256': actual, 'complete_sha256': file_hash(p['alignment_complete'])}


def suite_gate(root, include_large=False):
    """Shared B2 gates via the preparation module: source lock, donor/reference preparation, suite execution lock."""
    prep.verify_source_lock(root, include_large=include_large)
    prep.verify_preparation(root)
    prep.verify_execution_lock(root)
    prep.check_deadline(root)
    return True


def interface(root):
    root = Path(root)
    value = {**read(root / 'configs/activity_v1.json'), **read(root / 'configs/activity_temporal_team_finetuning.json')['temporal_interface']}
    joint = read(root / 'outputs/classification' / JOINT_STUDY / 'execution_protocol.json')['interface']
    frozen = read(root / 'outputs/classification' / NETS_STUDY / 'execution_protocol.json')['interface']
    if value != joint or value != frozen or value['classes'] != ['picks', 'handoffs']:
        raise RuntimeError('Activity interface differs from the reference studies')
    return value


def activity_metadata(root, alignment):
    """Protocol/schedule/subsets/runtime hashes (pure apart from file reads)."""
    root = Path(root)
    plan = read(root / prep.PLAN)
    cfg = activity_config(plan)
    joint_out = root / 'outputs/classification' / JOINT_STUDY
    data_prep = read(joint_out / 'preparation.json')
    specs = schedule()
    all_subsets = {r['key']: r for r in read(joint_out / 'subsets.json')}
    subsets = [all_subsets[key] for key in sorted({s['subset_key'] for s in specs})]
    for row in subsets:
        assert len(row['indices']) == {25: 140, 100: 565}[round(row['fraction'] * 100)]
    hashed = [prep.PLAN, prep.PROTOCOL_DOC, ENCODER, FINAL_PROJECTOR, ALIGNMENT_COMPLETE, CORRECT_GROUP,
              data_prep['data_cache'], DATA_MANIFEST, ABC_PANEL, 'configs/activity_v1.json',
              'configs/activity_temporal_team_finetuning.json', prep.LANGUAGE_CONFIG,
              f'outputs/classification/{JOINT_STUDY}/preparation.json', f'outputs/classification/{JOINT_STUDY}/subsets.json',
              f'outputs/classification/{JOINT_STUDY}/execution_protocol.json',
              f'outputs/classification/{JOINT_STUDY}/Testing_selection.json',
              f'outputs/classification/{FROZEN_STUDY}/protocol.json', f'outputs/classification/{NETS_STUDY}/execution_protocol.json',
              FROZEN_REFERENCE_TRAINING_FEATURES, JOINT_REFERENCE_INITIAL_FEATURES, FROZEN_REFERENCE_TESTING_FEATURES,
              'src/training/activity_b2_full_pairing.py', 'src/evaluation/b2_full_pairing_report.py']
    for spec in specs:
        study, reference = spec['reference_study'], spec['reference_fit_id']
        for name in ('results.json', 'Testing.json'):
            hashed.append(f'outputs/classification/{study}/fits/{reference}/{name}')
        for name in ('best.pt', 'Testing.pt', 'initial.pt'):
            hashed.append(f'outputs/checkpoints/classification/{study}/fits/{reference}/{name}')
        if spec['mode'] == 'joint' and spec['pct'] == 100:
            for name in ('original', 'secondary83'):
                hashed.append(f'outputs/classification/{ABC_STUDY}/robustness/{reference}/{name}.json')
                hashed.append(f'outputs/checkpoints/classification/{ABC_STUDY}/robustness/{reference}/{name}.pt')
    hashes = {path: file_hash(root / path) for path in sorted(set(hashed))}
    assert hashes[ENCODER] == ENCODER_SHA256 == plan['models']['encoder_sha256']
    assert hashes[data_prep['data_cache']] == data_prep['data_cache_sha256']
    assert hashes[CORRECT_GROUP] == prep.CORRECT_GROUP_SHA256
    assert hashes[FINAL_PROJECTOR] == alignment['sha256']
    protocol = {'status': 'AUTHORIZED_B2_ACTIVITY_12_FITS', 'activity_run_name': ACTIVITY_RUN,
                'alignment_run_name': ALIGNMENT_RUN, 'plan': prep.PLAN, 'plan_sha256': hashes[prep.PLAN],
                'protocol_doc_sha256': hashes[prep.PROTOCOL_DOC],
                'name_override': 'Authorized execution date 2026-11-16; design-dated plan file unchanged (runbook)',
                'config': cfg, 'interface': interface(root), 'data_cache': data_prep['data_cache'],
                'start': {'encoder': ENCODER, 'encoder_sha256': ENCODER_SHA256,
                          'projector': FINAL_PROJECTOR, 'projector_sha256': alignment['sha256']},
                'frozen_feature_route': 'CPU encoder/projector eval -> MPS frozen Qwen, batch4 (reference head-only route)',
                'joint_feature_route': 'MPS encoder/projector/Qwen, batch8, eval for initial scaling (reference joint route)',
                'selection': 'Maximum Validation balanced accuracy; exact ties lower weighted Validation CE; patience8 on >.001',
                'Testing': {'after': 'all twelve Validation selections locked', 'primary': '178 original scenes, all twelve fits',
                            'secondary': '83 locked C events, three 565-label joint fits only',
                            'source': ABC_PANEL, 'secondary_id_sha256': plan['evaluation']['secondary_id_sha256'],
                            'disclosure': 'Development-informed panels from two Testing games; not fresh confirmation'},
                'no_new_conditions': True, 'no_threshold_tuning': True, 'no_test_time_augmentation': True}
    return {'protocol': protocol, 'schedule': specs, 'subsets': subsets, 'hashes': hashes, 'config': cfg}


def write_metadata(root, metadata):
    p = paths(root)
    write_once(p['protocol'], metadata['protocol'])
    write_once(p['schedule'], metadata['schedule'])
    write_once(p['subsets'], metadata['subsets'])
    write_once(p['runtime_hashes'], metadata['hashes'])


def verify_runtime_hashes(root, include_large=True):
    root = Path(root)
    for path, expected in read(paths(root)['runtime_hashes']).items():
        if not include_large and (root / path).stat().st_size > prep.LARGE_FILE_BYTES:
            continue
        if file_hash(root / path) != expected:
            raise RuntimeError(f'B2 activity locked input changed: {path}')


# ----------------------------------------------------------------------------- feature routes (MPS at run time)
def projected_tokens(encoder, projector, x):
    from src.models.activity_final_abc import projected_features
    return projected_features(encoder, projector, x)


def frozen_route(encoder, projector, llm, tokenizer, x, interface_value, batch=4, check=None):
    """Reference head-only route: CPU encoder/projector, then MPS frozen Qwen; Earlier/Middle/Later Ball outputs."""
    from src.evaluation.activity_readouts import named_prefix
    values = []
    with torch.no_grad():
        for start in range(0, len(x), batch):
            if check is not None:
                check()
            projected = projected_tokens(encoder, projector, x[start:start + batch].cpu())
            prefix, positions = named_prefix(tokenizer, llm, projected.to(llm.device), NAMES, interface_value)
            hidden = llm.model(**prefix, use_cache=False, return_dict=True).last_hidden_state
            values.append(hidden[:, [positions[i] for i in BALL_POSITIONS]].flatten(1).cpu())
    return torch.cat(values)


def joint_route(encoder, projector, llm, tokenizer, x, interface_value):
    from src.models.activity_three_ball import three_ball_features
    return three_ball_features(encoder, projector, llm, tokenizer, x, interface_value)


# ----------------------------------------------------------------------------- frozen-head fit
def frozen_evaluate(head, features, truth, rows, mean, std, weights, chunk=64):
    with torch.no_grad():
        logits = torch.cat([head((part - mean) / std) for part in features.split(chunk)])
    metric, predictions = metric_bundle(truth, logits, rows, weights)
    return metric, {'logits': logits, 'predictions': predictions, 'labels': truth, 'rows': rows}


def frozen_update(head, optimizer, x, y, weights, cfg):
    optimizer.zero_grad(set_to_none=True)
    denominator = weights[y].sum()
    objective = 0.
    for begin in range(0, len(x), cfg['microbatch']):
        loss = nn.functional.cross_entropy(head(x[begin:begin + cfg['microbatch']]), y[begin:begin + cfg['microbatch']],
                                           weight=weights, reduction='sum') / denominator
        assert torch.isfinite(loss)
        loss.backward()
        objective += float(loss.detach())
    penalty = head_penalty(head, cfg['head_l2'])
    penalty.backward()
    objective += float(penalty.detach())
    norm = torch.nn.utils.clip_grad_norm_(head.parameters(), cfg['clip_each_component'], foreach=False)
    assert torch.isfinite(norm)
    optimizer.step()
    return objective


def fit_frozen(ctx, spec):
    """Reference head-only loop on cached frozen features (CPU). Recovery every 10 updates + epoch end."""
    cfg = ctx.cfg
    fo, fs = ctx.out / 'fits' / spec['fit_id'], ctx.saved / 'fits' / spec['fit_id']
    fo.mkdir(parents=True, exist_ok=True)
    fs.mkdir(parents=True, exist_ok=True)
    if (fo / 'results.json').exists():
        result = read(fo / 'results.json')
        assert file_hash(fs / 'best.pt') == result['best_checkpoint_sha256']
        return result
    ids = torch.tensor(ctx.subsets[spec['subset_key']]['indices'])
    train_features, validation_features = ctx.features['Training'], ctx.features['Validation']
    y = ctx.labels['Training'][ids]
    rows = [ctx.rows['Training'][i] for i in ids.tolist()]
    mean, std = training_scaling(train_features[ids])
    x = (train_features[ids] - mean) / std
    weights = class_weights(y)
    head = head_for(spec['seed'])
    initial = cpu_state(head)
    optimizer = torch.optim.Adam(head.parameters(), lr=cfg['head_lr'], foreach=False)
    rng = torch.Generator().manual_seed(spec['seed'])
    s = SimpleNamespace(epoch=1, position=0, order=None, updates=0, history=[], best=None, best_epoch=None,
                        meaningful=-1., bad=0, online=0., batches=0)

    def state():
        return {'head_state': cpu_state(head), 'optimizer_state': optimizer.state_dict(), 'mean': mean, 'std': std,
                'class_weights': weights, 'indices': ids, **vars(s), 'shuffle_state': rng.get_state(), **rng_snapshot(),
                'fit_spec': spec, 'execution_lock_sha256': ctx.lock_sha256}
    last = fs / 'last.pt'
    if last.exists():
        if not ctx.resume:
            raise FileExistsError(f'Partial fit {spec["fit_id"]} requires --resume')
        st = torch.load(last, map_location='cpu', weights_only=True)
        assert st['execution_lock_sha256'] == ctx.lock_sha256 and st['fit_spec'] == spec
        assert torch.equal(ids, st['indices']) and torch.equal(mean, st['mean']) and torch.equal(std, st['std'])
        validate_recovery(st, len(ids), cfg)
        head.load_state_dict(st['head_state'])
        optimizer.load_state_dict(st['optimizer_state'])
        rng.set_state(st['shuffle_state'])
        restore_rng(st)
        for key in list(vars(s)):
            setattr(s, key, st[key])
    else:
        atomic_save(fs / 'initial.pt', state())
        atomic_save(last, state())
    while s.epoch <= cfg['max_epochs'] and s.bad < cfg['patience']:
        if s.order is None:
            s.order, s.position, s.online, s.batches = torch.randperm(len(x), generator=rng), 0, 0., 0
        while s.position < len(x):
            ctx.check()
            chosen = s.order[s.position:s.position + cfg['batch_size']]
            s.online += frozen_update(head, optimizer, x[chosen], y[chosen], weights, cfg)
            s.updates += 1
            s.position += len(chosen)
            s.batches += 1
            if s.updates % cfg['recovery_every_updates'] == 0:
                atomic_save(last, state())
        metric, _ = frozen_evaluate(head, validation_features, ctx.labels['Validation'], ctx.rows['Validation'],
                                    mean, std, weights, cfg['frozen_evaluation_chunk'])
        if improved(metric, s.best):
            s.best, s.best_epoch = metric, s.epoch
            atomic_save(fs / 'best.pt', state())
        if metric['balanced_accuracy'] > s.meaningful + cfg['meaningful_BACC_delta']:
            s.meaningful, s.bad = metric['balanced_accuracy'], 0
        else:
            s.bad += 1
        s.history.append({'epoch': s.epoch, 'updates': s.updates, 'online_objective': s.online / s.batches,
                          'Validation': metric, 'best_epoch': s.best_epoch, 'patience_used': s.bad})
        write(fo / 'history.json', s.history)
        s.epoch, s.position, s.order = s.epoch + 1, 0, None
        atomic_save(last, state())
        ctx.live({'status': 'training', 'fit_id': spec['fit_id'], 'mode': 'frozen', 'epoch_completed': s.epoch - 1,
                  'updates': s.updates})
    selected = torch.load(fs / 'best.pt', map_location='cpu', weights_only=True)
    head.load_state_dict(selected['head_state'])
    evaluations, metrics = {}, {}
    for part, features, truth, part_rows in (('Training_selected', train_features[ids], y, rows),
                                             ('Validation', validation_features, ctx.labels['Validation'], ctx.rows['Validation'])):
        metrics[part], evaluations[part] = frozen_evaluate(head, features, truth, part_rows, mean, std, weights,
                                                           cfg['frozen_evaluation_chunk'])
    assert metrics['Validation'] == s.best
    assert any(not torch.equal(initial[k], v) for k, v in head.state_dict().items())
    assert adam_steps(selected['optimizer_state']) == [selected['updates']]
    atomic_save(fs / 'evaluation.pt', {'data': evaluations, 'mean': mean, 'std': std, 'class_weights': weights,
                                       'head_state': cpu_state(head), 'fit_spec': spec})
    result = {'status': 'complete', 'fit_spec': spec, 'selected_epoch': selected['epoch'], 'stopped_epoch': s.history[-1]['epoch'],
              'updates': s.updates, 'selected_updates': selected['updates'], 'history': s.history, 'metrics': metrics,
              'upstream_updates': 0, 'Qwen_frozen': True, 'encoder_projector_frozen': True,
              'best_checkpoint': str((fs / 'best.pt').relative_to(ctx.root)), 'best_checkpoint_sha256': file_hash(fs / 'best.pt'),
              'evaluation': str((fs / 'evaluation.pt').relative_to(ctx.root)), 'evaluation_sha256': file_hash(fs / 'evaluation.pt')}
    write(fo / 'results.json', result)
    print('B2_ACTIVITY_FIT_COMPLETE', spec['fit_id'], 'ValidationBACC', metrics['Validation']['balanced_accuracy'], flush=True)
    return result


# ----------------------------------------------------------------------------- joint fit
def joint_evaluate(ctx, modules, array, truth, rows, mean, std, weights):
    for module in modules.values():
        module.eval()
    features, values = [], []
    with torch.no_grad():
        for chunk in array.split(8):
            ctx.check()
            batch = ctx.feature(modules, chunk.to(ctx.device))
            features.append(batch.cpu())
            values.append(modules['head']((batch - mean) / std).cpu())
    features, logits = torch.cat(features), torch.cat(values)
    metric, predictions = metric_bundle(truth, logits, rows, weights)
    return metric, {'features': features, 'logits': logits, 'predictions': predictions, 'labels': truth, 'rows': rows}


def fit_joint(ctx, spec):
    """Reference joint loop (encoder/projector/head learn, Qwen frozen). Recovery every 10 updates + epoch end."""
    cfg = ctx.cfg
    fo, fs = ctx.out / 'fits' / spec['fit_id'], ctx.saved / 'fits' / spec['fit_id']
    fo.mkdir(parents=True, exist_ok=True)
    fs.mkdir(parents=True, exist_ok=True)
    if (fo / 'results.json').exists():
        result = read(fo / 'results.json')
        assert file_hash(fs / 'best.pt') == result['best_checkpoint_sha256']
        return result
    seed, ids = spec['seed'], torch.tensor(ctx.subsets[spec['subset_key']]['indices'])
    x, y, n = ctx.inputs['Training'][ids], ctx.labels['Training'][ids], len(ids)
    mean, std = training_scaling(ctx.initial[ids])
    weights = class_weights(y)
    modules = ctx.make_modules(seed)
    assert list(modules) == ['encoder', 'head', 'projector']
    originals = {k: cpu_state(v) for k, v in modules.items()}
    rates = {'encoder': cfg['encoder_lr'], 'projector': cfg['projector_lr'], 'head': cfg['head_lr']}
    optimizer = torch.optim.Adam([{'params': m.parameters(), 'lr': rates[k]} for k, m in modules.items()], foreach=False)
    rng = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    s = SimpleNamespace(epoch=1, position=0, order=None, updates=0, online=0., batches=0, history=[], best=None,
                        best_epoch=None, meaningful=-1., bad=0, first_gradients=None)
    device = ctx.device
    m, sd, w = mean.to(device), std.to(device), weights.to(device)

    def checkpoint(path):
        atomic_save(path, {**{k + '_state': cpu_state(v) for k, v in modules.items()}, 'optimizer_state': optimizer.state_dict(),
                           'mean': mean, 'std': std, 'class_weights': weights, 'indices': ids, **vars(s),
                           'shuffle_state': rng.get_state(), **rng_snapshot(), 'fit_spec': spec,
                           'runtime_hashes_sha256': ctx.hashes_sha256, 'execution_lock_sha256': ctx.lock_sha256})
    last = fs / 'last.pt'
    if last.exists():
        if not ctx.resume:
            raise FileExistsError(f'Partial fit {spec["fit_id"]} requires --resume')
        st = torch.load(last, map_location='cpu', weights_only=True)
        assert st['runtime_hashes_sha256'] == ctx.hashes_sha256 and st['fit_spec'] == spec
        assert st['execution_lock_sha256'] == ctx.lock_sha256
        assert torch.equal(st['indices'], ids) and torch.equal(st['mean'], mean) and torch.equal(st['std'], std)
        validate_recovery(st, n, cfg)
        for key, module in modules.items():
            module.load_state_dict(st[key + '_state'])
        optimizer.load_state_dict(st['optimizer_state'])
        rng.set_state(st['shuffle_state'])
        restore_rng(st)
        for key in list(vars(s)):
            setattr(s, key, st[key])
    else:
        checkpoint(fs / 'initial.pt')
        checkpoint(last)
    ctx.live({'status': 'training', 'fit_id': spec['fit_id'], 'mode': 'joint', 'epoch': s.epoch, 'updates': s.updates})
    print('B2_ACTIVITY_FIT_START', spec['fit_id'], n, flush=True)
    while s.epoch <= cfg['max_epochs'] and s.bad < cfg['patience']:
        for module in modules.values():
            module.train()
        if s.order is None:
            s.order, s.position, s.online, s.batches = torch.randperm(n, generator=rng), 0, 0., 0
        while s.position < n:
            ctx.check()
            chosen = s.order[s.position:s.position + cfg['batch_size']]
            denominator = weights[y[chosen]].sum().to(device)
            optimizer.zero_grad(set_to_none=True)
            objective = 0.
            for offset in range(0, len(chosen), ctx.micro):
                selected = chosen[offset:offset + ctx.micro]
                logits = modules['head']((ctx.feature(modules, x[selected].to(device)) - m) / sd)
                loss = nn.functional.cross_entropy(logits, y[selected].to(device), weight=w, reduction='sum') / denominator
                assert torch.isfinite(loss)
                loss.backward()
                objective += float(loss.detach())
            penalty = head_penalty(modules['head'], cfg['head_l2'])
            penalty.backward()
            objective += float(penalty.detach())
            for module in modules.values():
                assert torch.isfinite(torch.nn.utils.clip_grad_norm_(module.parameters(), cfg['clip_each_component'], foreach=False))
            if s.first_gradients is None:
                s.first_gradients = {k: {name: float(p.grad.norm()) if p.grad is not None else None
                                         for name, p in module.named_parameters()} for k, module in modules.items()}
                assert all(v is not None and v > 0 and math.isfinite(v) for values in s.first_gradients.values() for v in values.values())
            optimizer.step()
            s.updates += 1
            s.position += len(chosen)
            s.online += objective
            s.batches += 1
            if s.updates % cfg['recovery_every_updates'] == 0:
                checkpoint(last)
                ctx.frozen_check()
                ctx.live({'status': 'training', 'fit_id': spec['fit_id'], 'mode': 'joint', 'epoch': s.epoch, 'updates': s.updates})
        metric, _ = joint_evaluate(ctx, modules, ctx.inputs['Validation'], ctx.labels['Validation'], ctx.rows['Validation'], m, sd, weights)
        ctx.frozen_check()
        if improved(metric, s.best):
            s.best, s.best_epoch = metric, s.epoch
            checkpoint(fs / 'best.pt')
        if metric['balanced_accuracy'] > s.meaningful + cfg['meaningful_BACC_delta']:
            s.meaningful, s.bad = metric['balanced_accuracy'], 0
        else:
            s.bad += 1
        s.history.append({'epoch': s.epoch, 'updates': s.updates, 'training_online_objective': s.online / s.batches,
                          'Validation': metric, 'best_epoch': s.best_epoch, 'patience_used': s.bad})
        write(fo / 'history.json', s.history)
        print('B2_ACTIVITY_EPOCH', spec['fit_id'], s.epoch, 'BACC', metric['balanced_accuracy'], 'best', s.best_epoch,
              'patience', s.bad, flush=True)
        s.epoch, s.position, s.order = s.epoch + 1, 0, None
        checkpoint(last)
    selected = torch.load(fs / 'best.pt', map_location='cpu', weights_only=True)
    for key, module in modules.items():
        module.load_state_dict(selected[key + '_state'])
    evaluations, metrics = {}, {}
    for part, array, truth, part_rows in (('Training_selected', x, y, [ctx.rows['Training'][i] for i in ids.tolist()]),
                                          ('Validation', ctx.inputs['Validation'], ctx.labels['Validation'], ctx.rows['Validation'])):
        metrics[part], evaluations[part] = joint_evaluate(ctx, modules, array, truth, part_rows, m, sd, weights)
    for key, value in selected['best'].items():
        if key == 'weighted_cross_entropy':
            assert abs(metrics['Validation'][key] - value) < 1e-5
        else:
            assert metrics['Validation'][key] == value, key
    changes = {k: {name: float((v - originals[k][name]).norm()) for name, v in cpu_state(module).items() if v.is_floating_point()}
               for k, module in modules.items()}
    for k, module in modules.items():
        assert all(changes[k][name] > 0 for name, _ in module.named_parameters()), f'{k} parameter unchanged'
    assert adam_steps(selected['optimizer_state']) == [selected['updates']]
    ctx.frozen_check(True)
    atomic_save(fs / 'evaluation.pt', {'data': evaluations, 'mean': mean, 'std': std, 'class_weights': weights,
                                       'head_state': cpu_state(modules['head']), 'fit_spec': spec})
    result = {'status': 'complete', 'fit_spec': spec, 'selected_epoch': selected['epoch'], 'stopped_epoch': s.history[-1]['epoch'],
              'updates': s.updates, 'selected_updates': selected['updates'], 'metrics': metrics, 'history': s.history,
              'first_gradients': s.first_gradients, 'parameter_changes': changes, 'Qwen_frozen': True,
              'best_checkpoint': str((fs / 'best.pt').relative_to(ctx.root)), 'best_checkpoint_sha256': file_hash(fs / 'best.pt'),
              'evaluation': str((fs / 'evaluation.pt').relative_to(ctx.root)), 'evaluation_sha256': file_hash(fs / 'evaluation.pt')}
    write(fo / 'results.json', result)
    print('B2_ACTIVITY_FIT_COMPLETE', spec['fit_id'], 'ValidationBACC', metrics['Validation']['balanced_accuracy'], flush=True)
    return result


# ----------------------------------------------------------------------------- selections and Testing inputs
def selection_lock(root, specs):
    """All twelve Validation-selected checkpoints, locked together before any new Testing."""
    root = Path(root)
    entries = []
    for spec in specs:
        fo = paths(root)['fits_out'] / spec['fit_id']
        result = read(fo / 'results.json')
        assert result['status'] == 'complete' and result['fit_spec'] == spec
        for key in ('best_checkpoint', 'evaluation'):
            assert file_hash(root / result[key]) == result[key + '_sha256']
        entries.append({'fit_id': spec['fit_id'], 'mode': spec['mode'], 'selected_epoch': result['selected_epoch'],
                        'checkpoint': result['best_checkpoint'], 'checkpoint_sha256': result['best_checkpoint_sha256'],
                        'evaluation': result['evaluation'], 'evaluation_sha256': result['evaluation_sha256'],
                        'result': str((fo / 'results.json').relative_to(root)), 'result_sha256': file_hash(fo / 'results.json')})
    assert len(entries) == 12 and len({e['fit_id'] for e in entries}) == 12
    return {'status': 'ALL_TWELVE_VALIDATION_SELECTIONS_LOCKED_BEFORE_TESTING', 'fits': entries}


def verify_selection_lock(root):
    root = Path(root)
    lock = read(paths(root)['testing_lock'])
    assert len(lock['fits']) == 12
    for entry in lock['fits']:
        for key in ('checkpoint', 'evaluation', 'result'):
            assert file_hash(root / entry[key]) == entry[key + '_sha256'], entry['fit_id']
    return lock


def testing_panel(root, plan):
    """Exact existing primary178/C83 selections from the final-ABC panel (no regeneration). JSON reads only."""
    root = Path(root)
    panel = read(root / ABC_PANEL)
    primary, secondary = panel['primary'], panel['secondary']
    reference = read(root / 'outputs/classification' / JOINT_STUDY / 'Testing_selection.json')
    assert primary == reference['rows'], 'ABC primary panel differs from the reference Testing selection'
    assert len(primary) == PRIMARY_COUNT and sum(r['kind'] == 'handoffs' for r in primary) == PRIMARY_HANDOFFS
    assert len(secondary) == SECONDARY_COUNT and sum(r['kind'] == 'handoffs' for r in secondary) == SECONDARY_HANDOFFS
    assert id_digest(secondary) == plan['evaluation']['secondary_id_sha256'] == prep.SECONDARY_ID_SHA256
    assert not {r['window_id'] for r in primary} & {r['window_id'] for r in secondary}
    assert not ({r['possession_id'] for r in secondary} - {r['possession_id'] for r in primary})
    assert all(r['partition'] == 'Testing' for r in primary + secondary)
    for path, expected in panel['raw_hashes'].items():
        assert file_hash(root / path) == expected, path
    return {'primary': primary, 'secondary': secondary, 'raw_hashes': panel['raw_hashes'],
            'panel': ABC_PANEL, 'panel_sha256': file_hash(root / ABC_PANEL),
            'primary_id_sha256': id_digest(primary), 'secondary_id_sha256': id_digest(secondary)}


def testing_arrays(root, panel):
    """Observed 17-timestamp inputs for both panels; primary also checked bit-exact against load_partition."""
    from src.data.final_abc_evaluation import load_raw
    from src.data.activity import load_partition
    root = Path(root)
    manifest = read(root / DATA_MANIFEST)
    arrays = {}
    for name in ('primary', 'secondary'):
        raw, hashes = load_raw(root, manifest, panel[name])
        assert hashes == {k: v for k, v in panel['raw_hashes'].items() if k in hashes}
        arrays[name] = raw[:, OFFSETS]
    rows, _, legacy, _, _ = load_partition(root, manifest, 'Testing', OFFSETS)
    assert rows == panel['primary'] and torch.equal(legacy, arrays['primary']), 'Primary inputs differ from reference loader'
    labels = {name: torch.tensor([['picks', 'handoffs'].index(r['kind']) for r in panel[name]]) for name in arrays}
    return arrays, labels


# ----------------------------------------------------------------------------- run
def run(root, train=False, resume=False, preflight=False):
    """Default: describe only, no writes. ``train`` runs the full stage; ``preflight`` stops before any optimizer."""
    root = Path(root)
    if resume and not train:
        raise ValueError('--resume requires --train')
    if not train and not preflight:
        return describe(root)
    p = paths(root)
    with prep.process_lock(p['out']):
        return _run(root, resume, preflight_only=preflight and not train)


def _run(root, resume, preflight_only):
    from src.models.activity_finetuning import load_trainable_encoder
    from src.models.temporal_team_language import TemporalTeamProjector
    from src.models.language_v2 import load_frozen_v2_language
    p = paths(root)
    if p['complete'].exists():
        raise FileExistsError('B2 activity complete; do not retrain (run the report audit)')
    if p['execution_lock'].exists() and not resume and not preflight_only:
        raise FileExistsError('Partial B2 activity execution requires --resume; never duplicate')
    suite_gate(root, include_large=True)
    alignment = verify_alignment_complete(root)
    metadata = activity_metadata(root, alignment)
    cfg = metadata['config']
    plan = read(root / prep.PLAN)
    if not mps_available():
        raise RuntimeError('MPS required; do not silently change device or precision')
    torch.set_num_threads(2)
    started = time.perf_counter()
    write_metadata(root, metadata)
    verify_runtime_hashes(root)
    hashes_sha256 = file_hash(p['runtime_hashes'])
    protocol = read(p['protocol'])
    interface_value = protocol['interface']
    data = torch.load(root / protocol['data_cache'], map_location='cpu', weights_only=True)
    inputs, labels, rows = data['inputs'], data['labels'], data['rows']
    assert data['observed_offsets'] == OFFSETS and len(inputs['Training']) == 565 and len(inputs['Validation']) == 184
    subsets = {r['key']: r for r in read(p['subsets'])}
    specs = read(p['schedule'])
    assert specs == schedule()
    tokenizer, llm, language = load_frozen_v2_language(root, 'mps')
    assert language['revision'] == plan['models']['qwen_revision']
    versions = [parameter._version for parameter in llm.parameters()]
    b2_state = torch.load(root / FINAL_PROJECTOR, map_location='cpu', weights_only=True)['projector_state']
    correct_state = torch.load(root / CORRECT_GROUP, map_location='cpu', weights_only=True)['projector_state']

    def frozen_check(hash_check=False):
        assert versions == [parameter._version for parameter in llm.parameters()]
        assert not llm.training and all(not q.requires_grad and q.grad is None for q in llm.parameters())
        if hash_check:
            prep.verify_source_lock(root, include_large=False)
            verify_runtime_hashes(root, include_large=False)

    def frozen_modules(state):
        encoder = load_trainable_encoder(root / ENCODER, 'cpu').eval().requires_grad_(False)
        projector = TemporalTeamProjector(2048, input_dim=96, hidden_dim=512)
        projector.load_state_dict(state)
        return encoder, projector.eval().requires_grad_(False)

    def joint_modules(seed, state=b2_state, device='mps'):
        encoder = load_trainable_encoder(root / ENCODER, device)
        projector = TemporalTeamProjector(2048, input_dim=96, hidden_dim=512).to(device)
        projector.load_state_dict(state)
        return {'encoder': encoder, 'head': head_for(seed).to(device), 'projector': projector}

    def joint_feature(modules, x):
        return joint_route(modules['encoder'], modules['projector'], llm, tokenizer, x, interface_value)

    def live(value):
        write(p['live'], {**value, 'completed_fits': sum((p['fits_out'] / s['fit_id'] / 'results.json').exists() for s in specs),
                          'planned_fits': 12, 'elapsed_seconds': time.perf_counter() - started})

    # ---------------------------------------------------------------- features + Training-only preflight
    if p['preflight'].exists():
        preflight = read(p['preflight'])
        assert preflight['status'] == 'passed' and preflight['runtime_hashes_sha256'] == hashes_sha256
        cache = torch.load(p['features'], map_location='cpu', weights_only=True)
        assert cache['runtime_hashes_sha256'] == hashes_sha256 and file_hash(p['features']) == preflight['features_sha256']
    else:
        preflight = {'status': 'running', 'optimizer_steps': 0, 'Training_only': True, 'Testing_opened': False}
        sample = inputs['Training'][:8]
        # Route parity on the correct-pair projector against saved reference features (Training only).
        enc, proj = frozen_modules(correct_state)
        reference_frozen = torch.load(root / FROZEN_REFERENCE_TRAINING_FEATURES, map_location='cpu', weights_only=True)
        current = frozen_route(enc, proj, llm, tokenizer, sample, interface_value, cfg['frozen_feature_batch'])
        expected = reference_frozen['three_ball_hidden_concat']['Training'][:8]
        torch.testing.assert_close(current, expected, atol=QWEN_TOLERANCE, rtol=QWEN_TOLERANCE)
        preflight['frozen_route_reference_parity_max_delta'] = float((current - expected).abs().max())
        del reference_frozen
        modules = joint_modules(42, correct_state)
        for module in modules.values():
            module.eval()
        with torch.no_grad():
            current = joint_feature(modules, sample.to('mps')).cpu()
        expected = torch.load(root / JOINT_REFERENCE_INITIAL_FEATURES, map_location='cpu', weights_only=True)['three_ball'][:8]
        torch.testing.assert_close(current, expected, atol=QWEN_TOLERANCE, rtol=QWEN_TOLERANCE)
        preflight['joint_route_reference_parity_max_delta'] = float((current - expected).abs().max())
        del modules, enc, proj
        torch.mps.empty_cache()
        frozen_check()
        # B2 frozen features (Training+Validation) and joint initial features (Training) from the same start.
        enc, proj = frozen_modules(b2_state)
        assert all(torch.equal(v, b2_state[k]) for k, v in proj.state_dict().items())
        frozen_features = {part: frozen_route(enc, proj, llm, tokenizer, inputs[part], interface_value, cfg['frozen_feature_batch'],
                                              lambda: prep.check_deadline(root)) for part in ('Training', 'Validation')}
        frozen_check()
        modules = joint_modules(42)
        for module in modules.values():
            module.eval()
        with torch.no_grad():
            initial = torch.cat([joint_feature(modules, chunk.to('mps')).cpu() for chunk in inputs['Training'].split(cfg['joint_feature_batch'])])
        for name, value in (('frozen_Training', frozen_features['Training']), ('frozen_Validation', frozen_features['Validation']),
                            ('joint_initial_Training', initial)):
            assert value.shape[1] == WIDTH and torch.isfinite(value).all(), name
        preflight['frozen_preflight'] = frozen_preflight(enc, proj, llm, tokenizer, inputs, labels, subsets, frozen_features,
                                                         interface_value, cfg)
        frozen_check()
        joint_report, micro = joint_preflight(joint_modules, joint_feature, inputs, labels, subsets, initial, cfg)
        preflight['joint_preflight'] = joint_report
        preflight['common_microbatch'] = micro
        frozen_check()
        atomic_save(p['features'], {'runtime_hashes_sha256': hashes_sha256, 'projector_sha256': alignment['sha256'],
                                    'frozen': frozen_features, 'joint_initial_Training': initial,
                                    'rows': {part: rows[part] for part in ('Training', 'Validation')}})
        preflight.update(status='passed', runtime_hashes_sha256=hashes_sha256, features_sha256=file_hash(p['features']))
        write(p['preflight'], preflight)
        cache = torch.load(p['features'], map_location='cpu', weights_only=True)
        del modules, enc, proj
        torch.mps.empty_cache()
        print('B2_ACTIVITY_PREFLIGHT_PASSED microbatch', micro, flush=True)
    if preflight_only:
        return {'status': 'preflight_passed_no_optimizer', 'preflight': str(p['preflight'])}
    lock_value = {'status': 'LOCKED_BEFORE_ACTIVITY_OPTIMIZER', 'protocol_sha256': file_hash(p['protocol']),
                  'schedule_sha256': file_hash(p['schedule']), 'subsets_sha256': file_hash(p['subsets']),
                  'runtime_hashes_sha256': hashes_sha256, 'preflight_sha256': file_hash(p['preflight']),
                  'features_sha256': file_hash(p['features']), 'source_lock_sha256': file_hash(prep.paths(root)['source_lock']),
                  'common_microbatch': preflight['common_microbatch'], 'planned_fits': 12, 'Testing_after_all_twelve': True}
    write_once(p['execution_lock'], lock_value)
    lock_sha256 = file_hash(p['execution_lock'])
    frozen_check(True)
    base = dict(root=root, out=p['out'], saved=p['saved'], cfg=cfg, subsets=subsets, labels=labels, rows=rows, resume=resume,
                lock_sha256=lock_sha256, hashes_sha256=hashes_sha256, check=lambda: prep.check_deadline(root), live=live)
    active = None
    try:
        frozen_ctx = SimpleNamespace(**base, features=cache['frozen'])
        joint_ctx = SimpleNamespace(**base, inputs=inputs, initial=cache['joint_initial_Training'], device='mps',
                                    micro=preflight['common_microbatch'], make_modules=joint_modules, feature=joint_feature,
                                    frozen_check=frozen_check)
        for spec in specs:
            active = spec['fit_id']
            if spec['mode'] == 'frozen':
                fit_frozen(frozen_ctx, spec)
            else:
                fit_joint(joint_ctx, spec)
                torch.mps.empty_cache()
            frozen_check()
        # ------------------------------------------------------------ lock all twelve, then Testing
        write_once(p['testing_lock'], selection_lock(root, specs))
        verify_selection_lock(root)
        suite_gate(root, include_large=True)
        verify_runtime_hashes(root)
        panel = testing_panel(root, plan)
        write_once(p['testing_inputs'], {**panel, 'selection_lock_sha256': file_hash(p['testing_lock'])})
        arrays, testing_labels = testing_arrays(root, panel)
        active = 'reference_replay'
        if not p['replay'].exists():
            write(p['replay'], reference_replay(root, panel, arrays, testing_labels, frozen_modules, joint_modules,
                                                joint_feature, llm, tokenizer, interface_value, correct_state, cfg))
        frozen_check()
        active = 'testing'
        testing_inference(root, specs, panel, arrays, testing_labels, frozen_modules, joint_modules, joint_feature, llm,
                          tokenizer, interface_value, b2_state, cfg, live)
        frozen_check(True)
        prep.verify_source_lock(root, include_large=True)
        verify_runtime_hashes(root)
        verify_selection_lock(root)
        write(p['complete'], {'status': 'training_and_testing_complete_audit_pending', 'training_fits': 12,
                              'primary_Testing_fits': 12, 'secondary_Testing_fits': 3, 'Testing_used_for_selection': False,
                              'testing_lock_sha256': file_hash(p['testing_lock']), 'final_marker': False,
                              'audit': 'python -m src.evaluation.b2_full_pairing_report --audit'})
        live({'status': 'inference_complete_audit_pending'})
        print('B2_ACTIVITY_TRAIN_VALIDATION_TESTING_COMPLETE_AUDIT_PENDING', flush=True)
        return {'status': 'complete_audit_pending'}
    except KeyboardInterrupt:
        write(p['pause'], {'status': 'paused', 'active': active,
                           'recovery': 'Restore last.pt (Adam/order/position/patience/CPU+MPS RNG); partial accumulation and '
                                       'unsaved updates roll back; --train --resume; deadline never reset'})
        raise


# ----------------------------------------------------------------------------- preflight helpers
def frozen_preflight(encoder, projector, llm, tokenizer, inputs, labels, subsets, features, interface_value, cfg):
    """Frozen mode: no encoder/projector/Qwen gradients; head grads on all three readout blocks; parity gates."""
    sample = inputs['Training'][:8]
    full = features['Training'][:8]
    single = frozen_route(encoder, projector, llm, tokenizer, sample[:1], interface_value, 1)
    torch.testing.assert_close(single, full[:1], atol=QWEN_TOLERANCE, rtol=QWEN_TOLERANCE)
    with torch.no_grad():
        projected = projected_tokens(encoder, projector, sample[:4])
        projected_permuted = projected_tokens(encoder, projector, sample[:4, :, PERMUTATION])
    permuted = frozen_route(encoder, projector, llm, tokenizer, sample[:4, :, PERMUTATION], interface_value, cfg['frozen_feature_batch'])
    permutation = verify_permutation_parity(full[:4], permuted, projected, projected_permuted)
    vector_norms = projected.norm(dim=(0, 2)).tolist()
    assert len(vector_norms) == 9 and all(v > 0 and math.isfinite(v) for v in vector_norms)
    ids = torch.tensor(subsets['seed42-pct025']['indices'])
    mean, std = training_scaling(features['Training'][ids])
    x, y = ((features['Training'][ids[:8]] - mean) / std), labels['Training'][ids[:8]]
    weights = class_weights(labels['Training'][ids])
    head, copy = head_for(42), head_for(42)
    nn.functional.cross_entropy(head(x), y, weight=weights).backward()
    for offset in range(0, len(x), cfg['microbatch']):
        (nn.functional.cross_entropy(copy(x[offset:offset + cfg['microbatch']]), y[offset:offset + cfg['microbatch']],
                                     weight=weights, reduction='sum') / weights[y].sum()).backward()
    for a, b in zip(head.parameters(), copy.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=2e-5, rtol=2e-4)
    blocks = head.weight.grad.reshape(2, 3, 2048).norm(dim=(0, 2)).tolist()
    assert all(v > 0 and math.isfinite(v) for v in blocks)
    for module in (encoder, projector):
        assert all(not q.requires_grad and q.grad is None for q in module.parameters())
    return {'batch_vs_single_max_delta': float((single - full[:1]).abs().max()), 'permutation': permutation,
            'nine_projected_vector_norms': vector_norms, 'three_readout_head_gradient_norms': blocks,
            'weighted_microbatch_gradient_matches_full_batch': True, 'upstream_trainable_parameters': 0,
            'optimizer_steps': 0}


def joint_preflight(make_modules, feature, inputs, labels, subsets, initial, cfg):
    """Joint mode: gradients to every encoder/projector/head parameter, all 3 readouts and all 9 inputs; parity gates."""
    from src.models.activity_final_abc import projected_features
    modules = make_modules(42)
    originals = {k: cpu_state(v) for k, v in modules.items()}
    for module in modules.values():
        module.eval()
    sample = inputs['Training'][:8]
    with torch.no_grad():
        single = feature(modules, sample[:1].to('mps')).cpu()
        reference = feature(modules, sample[:4].to('mps')).cpu()
        permuted = feature(modules, sample[:4, :, PERMUTATION].to('mps')).cpu()
        projected = projected_features(modules['encoder'], modules['projector'], sample[:4].to('mps')).cpu()
        projected_permuted = projected_features(modules['encoder'], modules['projector'], sample[:4, :, PERMUTATION].to('mps')).cpu()
    torch.testing.assert_close(single, initial[:1], atol=QWEN_TOLERANCE, rtol=QWEN_TOLERANCE)
    permutation = verify_permutation_parity(reference, permuted, projected, projected_permuted)
    ids = torch.tensor(subsets['seed42-pct025']['indices'])
    mean, std = training_scaling(initial[ids])
    micro = cfg['microbatch']
    torch.manual_seed(42)
    captured = {}

    def retain(module, args, output):
        if output.requires_grad:
            output.retain_grad()
            captured['value'] = output
    handle = modules['projector'].register_forward_hook(retain)
    while True:
        try:
            for module in modules.values():
                module.train()
                module.zero_grad(set_to_none=True)
            chosen = ids[:micro]
            tick = time.perf_counter()
            current = feature(modules, inputs['Training'][chosen].to('mps'))
            assert current.shape == (len(chosen), WIDTH)
            current.retain_grad()
            logits = modules['head']((current - mean.to('mps')) / std.to('mps'))
            nn.functional.cross_entropy(logits, labels['Training'][chosen].to('mps')).backward()
            torch.mps.synchronize()
            elapsed = time.perf_counter() - tick
            readout = current.grad.reshape(len(chosen), 3, 2048).norm(dim=(0, 2)).cpu().tolist()
            inputs_nine = captured['value'].grad.norm(dim=(0, 2)).cpu().tolist()
            norms = {k: {n: float(q.grad.norm()) if q.grad is not None else None for n, q in m.named_parameters()}
                     for k, m in modules.items()}
            break
        except RuntimeError as error:
            if 'out of memory' not in str(error).lower() or micro == cfg['preflight_fallback_microbatch']:
                raise
            micro = cfg['preflight_fallback_microbatch']
            torch.mps.empty_cache()
    handle.remove()
    assert len(readout) == 3 and all(v > 0 and math.isfinite(v) for v in readout)
    assert len(inputs_nine) == 9 and all(v > 0 and math.isfinite(v) for v in inputs_nine)
    assert all(v is not None and v > 0 and math.isfinite(v) for values in norms.values() for v in values.values())
    for key, module in modules.items():
        assert all(torch.equal(v, originals[key][n]) for n, v in cpu_state(module).items()), f'{key} changed in preflight'
    report = {'microbatch': micro, 'batch_vs_single_max_delta': float((single - initial[:1]).abs().max()),
              'permutation': permutation, 'three_readout_gradient_norms': readout, 'nine_input_gradient_norms': inputs_nine,
              'gradient_norms': norms, 'parameters_unchanged': True, 'optimizer_steps': 0,
              'sample_microbatch_forward_backward_seconds': elapsed,
              'trainable_parameters': {k: sum(q.numel() for q in m.parameters()) for k, m in modules.items()},
              'driver_allocation_sample_bytes': torch.mps.driver_allocated_memory()}
    del modules, captured, current, logits
    torch.mps.empty_cache()
    return report, micro


# ----------------------------------------------------------------------------- Testing (after selection lock)
def reference_replay(root, panel, arrays, testing_labels, frozen_modules, joint_modules, joint_feature, llm, tokenizer,
                     interface_value, correct_state, cfg):
    """Pipeline check only: our inference path must replay saved correct-pair Testing predictions exactly."""
    root = Path(root)
    report = {}
    encoder, projector = frozen_modules(correct_state)
    features = frozen_route(encoder, projector, llm, tokenizer, arrays['primary'], interface_value, cfg['frozen_feature_batch'])
    saved = torch.load(root / FROZEN_REFERENCE_TESTING_FEATURES, map_location='cpu', weights_only=True)
    assert [r['window_id'] for r in saved['rows']] == [r['window_id'] for r in panel['primary']]
    expected = saved['features']['original']['three_ball']
    torch.testing.assert_close(features, expected, atol=QWEN_TOLERANCE, rtol=QWEN_TOLERANCE)
    report['frozen_feature_max_delta'] = float((features - expected).abs().max())
    for seed in SEEDS:
        for pct in BUDGETS.values():
            study, reference = reference_fit('frozen', seed, pct)
            state = torch.load(root / 'outputs/checkpoints/classification' / study / 'fits' / reference / 'best.pt',
                               map_location='cpu', weights_only=True)
            head = head_for(seed)
            head.load_state_dict(state['head_state'])
            with torch.no_grad():
                logits = torch.cat([head((chunk - state['mean']) / state['std']) for chunk in features.split(64)])
            historical = torch.load(root / 'outputs/checkpoints/classification' / study / 'fits' / reference / 'Testing.pt',
                                    map_location='cpu', weights_only=True)
            report[reference] = verify_prediction_replay({'rows': panel['primary'], 'labels': testing_labels['primary'],
                                                          'logits': logits, 'predictions': logits.argmax(1)}, historical)
    study, reference = reference_fit('joint', 42, 100)
    state = torch.load(root / 'outputs/checkpoints/classification' / study / 'fits' / reference / 'best.pt',
                       map_location='cpu', weights_only=True)
    modules = joint_modules(42, state['projector_state'])
    for key, module in modules.items():
        module.load_state_dict(state[key + '_state'])
        module.requires_grad_(False).eval()
    values, logits = [], []
    with torch.no_grad():
        for chunk in arrays['primary'].split(8):
            vector = joint_feature(modules, chunk.to('mps'))
            values.append(vector.cpu())
            logits.append(modules['head']((vector - state['mean'].to('mps')) / state['std'].to('mps')).cpu())
    logits = torch.cat(logits)
    historical = torch.load(root / 'outputs/checkpoints/classification' / study / 'fits' / reference / 'Testing.pt',
                            map_location='cpu', weights_only=True)
    report[reference] = verify_prediction_replay({'rows': panel['primary'], 'labels': testing_labels['primary'],
                                                  'features': torch.cat(values), 'logits': logits,
                                                  'predictions': logits.argmax(1)}, historical)
    del modules
    torch.mps.empty_cache()
    return {'status': 'passed', 'purpose': 'Inference-path check; reference fits are not retrained or rescored',
            'optimizer_steps': 0, 'checks': report}


def testing_inference(root, specs, panel, arrays, testing_labels, frozen_modules, joint_modules, joint_feature, llm,
                      tokenizer, interface_value, b2_state, cfg, live, device='mps'):
    root = Path(root)
    p = paths(root)
    lock_sha = file_hash(p['testing_lock'])
    if p['testing_frozen_features'].exists():
        frozen_bundle = torch.load(p['testing_frozen_features'], map_location='cpu', weights_only=True)
        assert frozen_bundle['selection_lock_sha256'] == lock_sha
    else:
        encoder, projector = frozen_modules(b2_state)
        frozen_bundle = {'features': frozen_route(encoder, projector, llm, tokenizer, arrays['primary'], interface_value,
                                                  cfg['frozen_feature_batch']),
                         'rows': panel['primary'], 'labels': testing_labels['primary'], 'selection_lock_sha256': lock_sha}
        atomic_save(p['testing_frozen_features'], frozen_bundle)
    for spec in specs:
        fo, fs = p['fits_out'] / spec['fit_id'], p['fits_saved'] / spec['fit_id']
        result = read(fo / 'results.json')
        assert file_hash(root / result['best_checkpoint']) == result['best_checkpoint_sha256']
        state = torch.load(root / result['best_checkpoint'], map_location='cpu', weights_only=True)
        panels = [('primary', 'Testing')] + ([('secondary', 'secondary83')] if spec['mode'] == 'joint' and spec['pct'] == 100 else [])
        modules = None
        for panel_name, name in panels:
            if (fo / f'{name}.json').exists():
                done = read(fo / f'{name}.json')
                assert file_hash(fs / f'{name}.pt') == done['tensor_sha256'] and done['selected_checkpoint_sha256'] == result['best_checkpoint_sha256']
                continue
            rows, truth = panel[panel_name], testing_labels[panel_name]
            if spec['mode'] == 'frozen':
                head = head_for(spec['seed'])
                head.load_state_dict(state['head_state'])
                features = frozen_bundle['features']
                with torch.no_grad():
                    logits = torch.cat([head((chunk - state['mean']) / state['std']) for chunk in features.split(64)])
            else:
                if modules is None:
                    modules = joint_modules(spec['seed'])
                    for key, module in modules.items():
                        module.load_state_dict(state[key + '_state'])
                        module.requires_grad_(False).eval()
                values, logit_list = [], []
                with torch.no_grad():
                    for chunk in arrays[panel_name].split(8):
                        prep.check_deadline(root)
                        vector = joint_feature(modules, chunk.to(device))
                        if not torch.isfinite(vector).all():
                            raise RuntimeError('Nonfinite Testing features')
                        values.append(vector.cpu())
                        logit_list.append(modules['head']((vector - state['mean'].to(device)) / state['std'].to(device)).cpu())
                features, logits = torch.cat(values), torch.cat(logit_list)
                for key, module in modules.items():
                    assert all(torch.equal(v, state[key + '_state'][n]) for n, v in cpu_state(module).items())
            predictions = logits.argmax(1)
            metric = score(truth, predictions)
            metric['by_game'] = {g: score(truth[mask], predictions[mask]) for g in sorted({r['game_id'] for r in rows})
                                 for mask in [torch.tensor([r['game_id'] == g for r in rows])]}
            atomic_save(fs / f'{name}.pt', {'features': features, 'logits': logits, 'predictions': predictions, 'labels': truth,
                                            'rows': rows, 'mean': state['mean'], 'std': state['std'],
                                            'head_state': state['head_state'], 'fit_spec': spec})
            write(fo / f'{name}.json', {'status': 'complete', 'fit_spec': spec, 'panel': panel_name, name: metric,
                                        'selected_epoch': result['selected_epoch'],
                                        'selected_checkpoint_sha256': result['best_checkpoint_sha256'],
                                        'selection_lock_sha256': lock_sha, 'optimizer_steps': 0,
                                        'tensor': str((fs / f'{name}.pt').relative_to(root)), 'tensor_sha256': file_hash(fs / f'{name}.pt')})
            live({'status': 'Testing_inference', 'fit_id': spec['fit_id'], 'panel': panel_name})
            print('B2_ACTIVITY_TESTING', spec['fit_id'], name, 'macroF1', metric['macro_f1'], flush=True)
        del modules
        if mps_available():
            torch.mps.empty_cache()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true', help='Explicit full activity stage (fits, locks, Testing)')
    parser.add_argument('--preflight', action='store_true', help='Feature extraction + Training-only preflight, no optimizer')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.resume and not args.train:
        parser.error('--resume requires --train')
    result = run(Path(__file__).resolve().parents[2], train=args.train, resume=args.resume, preflight=args.preflight)
    print(json.dumps(result, indent=2, default=str))


if __name__ == '__main__':
    main()
