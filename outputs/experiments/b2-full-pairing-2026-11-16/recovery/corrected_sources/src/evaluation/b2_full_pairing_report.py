"""Independent CPU audit and report for the B2 full-history pairing study.

``report(root)`` only describes and writes nothing. ``report(root, execute=True)``
(CLI ``--audit``) re-verifies on CPU, without any model inference:

* shared source lock, donor/reference preparation, activity runtime hashes and selection lock;
* the B2 QA stage (delegated to the QA runner's ``audit(root)`` when it exists, otherwise its
  saved PASS verification) and an independent re-check of both donor maps;
* every one of the twelve new fits: start tensors, head initialization, selected-Training-only
  scaler/class weights, Adam step counts, finite weights, recovery counters, history-replayed
  selection/patience/stopping, saved logits re-derived from saved features/heads, Testing and
  secondary-panel predictions;
* every correct-pair reference prediction file (and the final-ABC replay of the joint ones).

Metrics are recomputed by a separate confusion-matrix implementation (not the training metric
function) and must agree with the saved training-time metrics. All twelve fits and all seeds
are reported; nothing is selected or excluded by outcome. ``completion_verification.json``
(status PASS) is written last, only after every check passed; the results markdown
``B2_FULL_PAIRING_RESULTS.md`` is written by the same authorized audit.
"""
import argparse
import csv
import importlib
import io
import json
import math
from pathlib import Path
import statistics

import torch
from torch import nn

from src.data.movement_pairs import file_hash
from src.training import b2_preparation as prep
from src.training import activity_b2_full_pairing as activity

METRIC_KEYS = ('macro_f1', 'balanced_accuracy', 'accuracy', 'picks_precision', 'picks_recall', 'picks_f1',
               'handoffs_precision', 'handoffs_recall', 'handoffs_f1')
CLASSES = ('picks', 'handoffs')
LOGIT_TOLERANCE_CPU = 1e-6
LOGIT_TOLERANCE_MPS = 1e-4
PASS = ('PASS', 'passed', 'complete', 'PASS_ALL_CHECKS')


# ----------------------------------------------------------------------------- independent metrics
def confusion(labels, predictions):
    matrix = [[0, 0], [0, 0]]
    for truth, guess in zip([int(v) for v in labels], [int(v) for v in predictions]):
        matrix[truth][guess] += 1
    return matrix


def metrics_from_confusion(matrix):
    total = sum(map(sum, matrix))
    precision, recall, f1 = [], [], []
    for c in range(2):
        tp = matrix[c][c]
        predicted = matrix[0][c] + matrix[1][c]
        actual = matrix[c][0] + matrix[c][1]
        precision.append(tp / predicted if predicted else 0.)
        recall.append(tp / actual if actual else 0.)
        f1.append(2 * tp / (predicted + actual) if predicted + actual else 0.)
    return {'samples': total, 'accuracy': (matrix[0][0] + matrix[1][1]) / total if total else 0.,
            'balanced_accuracy': sum(recall) / 2, 'macro_f1': sum(f1) / 2, 'precision': precision, 'recall': recall,
            'f1': f1, 'confusion_matrix': matrix}


def evaluate(labels, predictions, rows):
    result = metrics_from_confusion(confusion(labels, predictions))
    games = sorted({r['game_id'] for r in rows})
    result['by_game'] = {}
    for game in games:
        keep = [i for i, r in enumerate(rows) if r['game_id'] == game]
        result['by_game'][game] = metrics_from_confusion(confusion([int(labels[i]) for i in keep],
                                                                   [int(predictions[i]) for i in keep]))
    return result


def flat(metric):
    values = {'macro_f1': metric['macro_f1'], 'balanced_accuracy': metric['balanced_accuracy'], 'accuracy': metric['accuracy']}
    for c, name in enumerate(CLASSES):
        for key in ('precision', 'recall', 'f1'):
            values[f'{name}_{key}'] = metric[key][c]
    return values


def same_metric(ours, saved, label, tolerance=1e-12):
    """Our confusion-based metrics must equal the training-time metric dictionary."""
    if ours['confusion_matrix'] != saved['confusion_matrix'] or ours['samples'] != saved['samples']:
        raise AssertionError(f'{label}: confusion differs')
    for key in ('accuracy', 'balanced_accuracy', 'macro_f1'):
        if abs(ours[key] - saved[key]) > tolerance:
            raise AssertionError(f'{label}: {key} differs')
    for key in ('precision', 'recall', 'f1'):
        if any(abs(a - b) > tolerance for a, b in zip(ours[key], saved[key])):
            raise AssertionError(f'{label}: {key} differs')
    if 'by_game' in saved:
        assert set(ours['by_game']) == set(saved['by_game']), f'{label}: games differ'
        for game in saved['by_game']:
            same_metric(ours['by_game'][game], saved['by_game'][game], f'{label}/{game}', tolerance)
    return True


def weighted_ce(logits, labels, weights):
    losses = nn.functional.cross_entropy(logits.double(), labels, reduction='none')
    w = weights.double()[labels]
    return float((losses * w).sum() / w.sum())


def mean_sd(values):
    values = list(values)
    return {'mean': statistics.fmean(values), 'sd': statistics.stdev(values) if len(values) > 1 else 0., 'n': len(values),
            'values': values}


# ----------------------------------------------------------------------------- independent re-derivations
def seeded_head(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head = nn.Linear(activity.WIDTH, 2)
        nn.init.normal_(head.weight, std=.01)
        nn.init.zeros_(head.bias)
    return {k: v.detach().clone() for k, v in head.state_dict().items()}


def scaler(features):
    x = features.double()
    mean = x.mean(0)
    std = (x - mean).square().mean(0).sqrt()
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    return mean.float(), std.float()


def apply_head(head_state, features, mean, std, chunk=64):
    head = nn.Linear(activity.WIDTH, 2)
    head.load_state_dict(head_state)
    with torch.no_grad():
        return torch.cat([head((part - mean) / std) for part in features.split(chunk)])


def replay_selection(history, delta, patience, max_epochs):
    best = best_epoch = None
    meaningful, bad = -1., 0
    for index, entry in enumerate(history):
        assert entry['epoch'] == index + 1
        metric = entry['Validation']
        if best is None or metric['balanced_accuracy'] > best['balanced_accuracy'] or (
                metric['balanced_accuracy'] == best['balanced_accuracy']
                and metric['weighted_cross_entropy'] < best['weighted_cross_entropy']):
            best, best_epoch = metric, entry['epoch']
        if metric['balanced_accuracy'] > meaningful + delta:
            meaningful, bad = metric['balanced_accuracy'], 0
        else:
            bad += 1
        assert entry['best_epoch'] == best_epoch and entry['patience_used'] == bad, f'epoch {entry["epoch"]} selection state'
        if index < len(history) - 1:
            assert bad < patience, 'training continued after patience was exhausted'
    assert len(history) == max_epochs or bad >= patience, 'stopped before max epochs without exhausted patience'
    return best_epoch, best


def steps(optimizer_state):
    return sorted({int(v['step']) for v in optimizer_state['state'].values()})


def finite(state):
    return all(torch.isfinite(v).all() for v in state.values() if torch.is_tensor(v) and v.is_floating_point())


def states_equal(a, b):
    return sorted(a) == sorted(b) and all(torch.equal(a[k], b[k]) for k in a)


# ----------------------------------------------------------------------------- audits
def qa_audit(root):
    """Delegate to the QA runner's audit(root); otherwise require its saved PASS verification."""
    alignment = activity.verify_alignment_complete(root)
    try:
        module = importlib.import_module('src.training.alignment_b2_full_pairing')
    except ModuleNotFoundError:
        module = None
    if module is not None and hasattr(module, 'audit'):
        result = module.audit(root)
        status = result.get('status') if isinstance(result, dict) else result
        if status not in PASS and status is not True:
            raise AssertionError(f'B2 QA audit did not pass: {status}')
        return {'method': 'src.training.alignment_b2_full_pairing.audit', 'status': 'PASS', 'alignment': alignment,
                'summary': result if isinstance(result, dict) else None}
    path = Path(root) / 'outputs/alignment' / activity.ALIGNMENT_RUN / 'completion_verification.json'
    if not path.exists():
        raise AssertionError('No B2 QA audit API or saved QA completion verification; QA unaudited')
    verification = json.loads(path.read_text())
    if verification.get('status') not in PASS:
        raise AssertionError('Saved B2 QA verification is not PASS')
    return {'method': str(path.relative_to(root)), 'status': 'PASS', 'alignment': alignment,
            'verification_sha256': file_hash(path), 'summary': verification}


def claim_keys(row):
    keyed = {}
    for claim in row['claims']:
        key = (claim['window'], claim['quantity']) if row['module'] == 'G3' else claim['quantity']
        assert key not in keyed
        keyed[key] = claim['target']
    return keyed


def donor_audit(root):
    """Independent re-check of both saved donor maps against the original Training rows."""
    _, individual, group = prep.verify_preparation(root)
    rows = prep.individual_rows(root)['Training']
    grows, _ = prep.group_rows(root)
    grows = grows['Training']
    for donors, n in ((individual, len(rows)), (group, len(grows))):
        assert sorted(donors) == list(range(n)) and all(i != j for i, j in enumerate(donors)), 'donor map not a derangement bijection'
    for i, j in enumerate(individual):
        a, b = rows[i], rows[j]
        assert (a['kind'], a['key'], a['question']) == (b['kind'], b['key'], b['question'])
        assert a['sample_id'] != b['sample_id'] and a['target'] != b['target'] and i // 600 == j // 600
    matched = total = 0
    for i, j in enumerate(group):
        a, b = grows[i], grows[j]
        assert (a['module'], a['family']) == (b['module'], b['family']) and a['scene_id'] != b['scene_id']
        ka, kb = claim_keys(a), claim_keys(b)
        assert set(ka) == set(kb)
        agree = sum(ka[k] == kb[k] for k in ka)
        assert agree < len(ka), f'group row {i} donor states every requested fact correctly'
        matched += agree
        total += len(ka)
    for stage in range(1, 6):
        assert sorted(individual[:600 * stage]) == list(range(600 * stage)), f'stage {stage} donors not closed'
    return {'status': 'PASS', 'individual_rows': len(individual), 'group_rows': len(group),
            'complete_answer_incompatibility_rate': {'individual': 1.0, 'group': 1.0},
            'group_residual_fact_agreement_rate': matched / total, 'Validation_unchanged': True}


def check_trainable_updates(initial, best, last, parameter_names, buffer_names):
    assert set(initial) == set(best) == set(last) == set(parameter_names) | set(buffer_names)
    assert finite(best) and finite(last)
    assert all(not torch.equal(initial[name], best[name]) for name in parameter_names), 'unchanged trainable parameter'
    for name in buffer_names:
        assert torch.equal(initial[name], best[name]) and torch.equal(initial[name], last[name]), f'fixed buffer changed: {name}'


def state_membership(modules):
    return {key + '_state': {'parameters': set(dict(module.named_parameters())),
                            'buffers': set(dict(module.named_buffers()))} for key, module in modules.items()}


def audit_fit(root, spec, cfg, cache, b2_state, encoder_state, testing_lock, subsets):
    """All saved artefacts of one new fit, re-derived on CPU. Returns Testing metrics (own implementation)."""
    root = Path(root)
    p = activity.paths(root)
    fo, fs = p['fits_out'] / spec['fit_id'], p['fits_saved'] / spec['fit_id']
    result = json.loads((fo / 'results.json').read_text())
    assert result['status'] == 'complete' and result['fit_spec'] == spec
    assert file_hash(root / result['best_checkpoint']) == result['best_checkpoint_sha256']
    assert file_hash(root / result['evaluation']) == result['evaluation_sha256']
    entry = next(e for e in testing_lock['fits'] if e['fit_id'] == spec['fit_id'])
    assert entry['checkpoint_sha256'] == result['best_checkpoint_sha256'] and entry['selected_epoch'] == result['selected_epoch']
    best = torch.load(fs / 'best.pt', map_location='cpu', weights_only=True)
    last = torch.load(fs / 'last.pt', map_location='cpu', weights_only=True)
    initial = torch.load(fs / 'initial.pt', map_location='cpu', weights_only=True)
    evaluation = torch.load(fs / 'evaluation.pt', map_location='cpu', weights_only=True)
    ids = torch.tensor(subsets[spec['subset_key']]['indices'])
    reference_state = torch.load(root / 'outputs/checkpoints/classification' / spec['reference_study'] / 'fits'
                                 / spec['reference_fit_id'] / 'best.pt', map_location='cpu', weights_only=True)
    assert torch.equal(best['indices'], ids) and torch.equal(reference_state['indices'], ids), 'subset differs from reference'
    assert len(ids) == spec['Training_count']
    labels = cache['labels']['Training'][ids]
    joint = spec['mode'] == 'joint'
    train_features = cache['joint_initial_Training'] if joint else cache['frozen']['Training']
    mean, std = scaler(train_features[ids])
    weights = len(labels) / (2 * torch.bincount(labels, minlength=2).float())
    for state in (initial, best, last, evaluation):
        assert torch.equal(state['mean'], mean) and torch.equal(state['std'], std), 'scaler not selected-Training-only'
        assert torch.equal(state['class_weights'], weights), 'class weights differ'
    assert states_equal(initial['head_state'], seeded_head(spec['seed'])), 'head initialization differs'
    if joint:
        assert states_equal(initial['encoder_state'], encoder_state), 'joint start is not the original encoder'
        assert states_equal(initial['projector_state'], b2_state), 'joint start is not the B2 final projector'
        for key in ('encoder_state', 'projector_state', 'head_state'):
            metadata = cache['state_metadata'][key]
            check_trainable_updates(initial[key], best[key], last[key], metadata['parameters'], metadata['buffers'])
    else:
        assert 'encoder_state' not in best and 'projector_state' not in best, 'frozen mode saved upstream weights'
        assert result['upstream_updates'] == 0 and finite(best['head_state'])
        assert not states_equal(best['head_state'], initial['head_state'])
    assert steps(initial['optimizer_state']) == [] and initial['updates'] == 0
    assert steps(best['optimizer_state']) == [best['updates']] == [result['selected_updates']]
    assert steps(last['optimizer_state']) == [last['updates']] == [result['updates']]
    assert last['epoch'] == result['stopped_epoch'] + 1 and last['position'] == 0 and last['order'] is None
    activity.validate_recovery(last, len(ids), cfg)
    per_epoch = math.ceil(len(ids) / cfg['batch_size'])
    assert result['updates'] == result['stopped_epoch'] * per_epoch
    history = json.loads((fo / 'history.json').read_text())
    assert history == result['history'] == last['history']
    selected_epoch, selected_metric = replay_selection(history, cfg['meaningful_BACC_delta'], cfg['patience'], cfg['max_epochs'])
    assert selected_epoch == result['selected_epoch'] == best['epoch'] and best['best_epoch'] == selected_epoch
    assert best['updates'] == selected_epoch * per_epoch
    rows = cache['rows']
    tolerance = LOGIT_TOLERANCE_MPS if joint else LOGIT_TOLERANCE_CPU
    for part, part_labels, part_rows, features in (
            ('Training_selected', labels, [rows['Training'][i] for i in ids.tolist()],
             None if joint else cache['frozen']['Training'][ids]),
            ('Validation', cache['labels']['Validation'], rows['Validation'], None if joint else cache['frozen']['Validation'])):
        saved = evaluation['data'][part]
        assert torch.equal(saved['labels'], part_labels) and saved['rows'] == part_rows
        assert torch.equal(saved['predictions'], saved['logits'].argmax(1))
        source = saved['features'] if joint else features
        logits = apply_head(best['head_state'], source, mean, std)
        torch.testing.assert_close(logits, saved['logits'], atol=tolerance, rtol=tolerance)
        assert torch.equal(logits.argmax(1), saved['predictions']), f'{spec["fit_id"]} {part} predictions not re-derived'
        ours = evaluate(part_labels.tolist(), saved['predictions'].tolist(), part_rows)
        same_metric(ours, result['metrics'][part], f'{spec["fit_id"]}/{part}')
        if part == 'Validation':
            same_metric(ours, selected_metric, f'{spec["fit_id"]}/selected history')
            assert abs(weighted_ce(saved['logits'], part_labels, weights) - selected_metric['weighted_cross_entropy']) < 1e-5
    testing = {}
    panels = [('Testing', 'primary')] + ([('secondary83', 'secondary')] if joint and spec['pct'] == 100 else [])
    for name, panel in panels:
        record = json.loads((fo / f'{name}.json').read_text())
        assert record['selected_checkpoint_sha256'] == result['best_checkpoint_sha256'] and record['optimizer_steps'] == 0
        assert record['selection_lock_sha256'] == file_hash(p['testing_lock'])
        assert file_hash(fs / f'{name}.pt') == record['tensor_sha256']
        bundle = torch.load(fs / f'{name}.pt', map_location='cpu', weights_only=True)
        assert bundle['rows'] == cache['panel'][panel] and torch.equal(bundle['labels'], cache['testing_labels'][panel])
        assert states_equal(bundle['head_state'], best['head_state'])
        if not joint:
            assert torch.equal(bundle['features'], cache['testing_frozen'])
        logits = apply_head(best['head_state'], bundle['features'], mean, std)
        torch.testing.assert_close(logits, bundle['logits'], atol=tolerance, rtol=tolerance)
        assert torch.equal(bundle['predictions'], bundle['logits'].argmax(1)) and torch.equal(logits.argmax(1), bundle['predictions'])
        ours = evaluate(bundle['labels'].tolist(), bundle['predictions'].tolist(), bundle['rows'])
        same_metric(ours, record[name], f'{spec["fit_id"]}/{name}')
        testing[panel] = {'metric': ours, 'predictions': bundle['predictions'].tolist()}
    unexpected = sorted(set(path.name for path in fo.glob('*.json')) - {'results.json', 'history.json', 'Testing.json', 'secondary83.json'})
    assert not unexpected, f'unexpected outputs {unexpected}'
    return {'fit_id': spec['fit_id'], 'selected_epoch': selected_epoch, 'stopped_epoch': result['stopped_epoch'],
            'updates': result['updates'], 'Validation': flat(result['metrics']['Validation']), 'testing': testing}


def audit_references(root, specs, cache):
    """Saved correct-pair predictions (no rerun): consistency, identical scenes/labels, final-ABC replay."""
    root = Path(root)
    out = {}
    for spec in specs:
        study, fit = spec['reference_study'], spec['reference_fit_id']
        saved = root / 'outputs/checkpoints/classification' / study / 'fits' / fit
        record = json.loads((root / 'outputs/classification' / study / 'fits' / fit / 'Testing.json').read_text())
        bundle = torch.load(saved / 'Testing.pt', map_location='cpu', weights_only=True)
        assert [r['window_id'] for r in bundle['rows']] == [r['window_id'] for r in cache['panel']['primary']]
        assert torch.equal(bundle['labels'], cache['testing_labels']['primary'])
        assert torch.equal(bundle['predictions'], bundle['logits'].argmax(1))
        ours = evaluate(bundle['labels'].tolist(), bundle['predictions'].tolist(), bundle['rows'])
        same_metric(ours, record['Testing'], f'reference {fit}')
        out[(spec['mode'], spec['pct'], spec['seed'], 'primary')] = {'metric': ours, 'predictions': bundle['predictions'].tolist(),
                                                                    'fit_id': fit, 'study': study}
        if spec['mode'] == 'joint' and spec['pct'] == 100:
            base = root / 'outputs/checkpoints/classification' / activity.ABC_STUDY / 'robustness' / fit
            replay = torch.load(base / 'original.pt', map_location='cpu', weights_only=True)
            assert torch.equal(replay['predictions'], bundle['predictions']), f'final-ABC replay of {fit} differs'
            secondary_record = json.loads((root / 'outputs/classification' / activity.ABC_STUDY / 'robustness' / fit
                                           / 'secondary83.json').read_text())
            secondary = torch.load(base / 'secondary83.pt', map_location='cpu', weights_only=True)
            assert file_hash(base / 'secondary83.pt') == secondary_record['tensor_sha256']
            assert secondary['rows'] == cache['panel']['secondary'] and torch.equal(secondary['labels'], cache['testing_labels']['secondary'])
            assert torch.equal(secondary['predictions'], secondary['logits'].argmax(1))
            ours = evaluate(secondary['labels'].tolist(), secondary['predictions'].tolist(), secondary['rows'])
            same_metric(ours, secondary_record['metrics'], f'reference {fit}/secondary83')
            out[(spec['mode'], spec['pct'], spec['seed'], 'secondary')] = {'metric': ours, 'predictions': secondary['predictions'].tolist(),
                                                                          'fit_id': fit, 'study': activity.ABC_STUDY}
    return out


# ----------------------------------------------------------------------------- tables
def tables(specs, fits, references):
    """Per-seed rows, per-game rows, condition summaries (mean +/- sample SD) and paired correct-minus-B2 differences."""
    seed_rows, game_rows, summary, paired = [], [], {}, []
    cells = [(m, pct, 'primary') for m in activity.MODES for pct in activity.BUDGETS.values()] + [('joint', 100, 'secondary')]
    by_id = {f['fit_id']: f for f in fits}
    for mode, pct, panel in cells:
        labels = {100: 565, 25: 140}[pct]
        per_condition = {'correct': {}, 'b2': {}}
        for seed in activity.SEEDS:
            spec = next(s for s in specs if s['mode'] == mode and s['pct'] == pct and s['seed'] == seed)
            for condition, metric, fit_name in (('correct', references[(mode, pct, seed, panel)]['metric'], spec['reference_fit_id']),
                                                ('b2', by_id[spec['fit_id']]['testing'][panel]['metric'], spec['fit_id'])):
                values = flat(metric)
                per_condition[condition][seed] = values
                seed_rows.append({'panel': panel, 'mode': mode, 'training_labels': labels, 'seed': seed, 'condition': condition,
                                  'fit_id': fit_name, **values, 'confusion_matrix': json.dumps(metric['confusion_matrix'])})
                for game, game_metric in metric['by_game'].items():
                    game_rows.append({'panel': panel, 'mode': mode, 'training_labels': labels, 'seed': seed,
                                      'condition': condition, 'game_id': game, 'samples': game_metric['samples'],
                                      **flat(game_metric), 'confusion_matrix': json.dumps(game_metric['confusion_matrix'])})
        key = f'{panel}/{mode}/{labels}'
        summary[key] = {condition: {metric: mean_sd(per_condition[condition][s][metric] for s in activity.SEEDS)
                                    for metric in METRIC_KEYS} for condition in per_condition}
        for metric in METRIC_KEYS:
            differences = [per_condition['correct'][s][metric] - per_condition['b2'][s][metric] for s in activity.SEEDS]
            stats = mean_sd(differences)
            paired.append({'panel': panel, 'mode': mode, 'training_labels': labels, 'metric': metric,
                           **{f'seed{s}': d for s, d in zip(activity.SEEDS, differences)},
                           'mean_difference': stats['mean'], 'sd_difference': stats['sd'],
                           'correct_mean': summary[key]['correct'][metric]['mean'], 'b2_mean': summary[key]['b2'][metric]['mean']})
            summary[key].setdefault('paired_correct_minus_b2', {})[metric] = stats
    primary = summary['primary/joint/565']['paired_correct_minus_b2']['macro_f1']
    return seed_rows, game_rows, summary, paired, {'definition': 'correct-pair minus B2 mean macro-F1, joint mode, 565 labels, original178',
                                                    'mean_difference': primary['mean'], 'seed_differences': primary['values'],
                                                    'sd_difference': primary['sd']}


def to_csv(rows):
    if not rows:
        return ''
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k: (f'{v:.10f}' if isinstance(v, float) else v) for k, v in row.items()})
    return buffer.getvalue()


def percent(value):
    return f'{100 * value:.2f}'


def markdown(summary, paired, estimand, fits, qa, donors):
    lines = ['# B2 full-history pairing — audited results', '',
             'Correct question–answer pairing throughout movement–language alignment versus B2, where every QA stage '
             'used incompatible answers from other Training histories (one fixed donor map, seed 4242) starting from '
             'the original untrained projector. Encoder277 and Qwen3-1.7B stayed frozen during QA. Both conditions '
             'used the same correct pick/handoff labels, subsets, seeds, readout and classifier policies.', '',
             'All numbers below were recomputed on CPU from saved predictions by an independent audit. All twelve new '
             'fits and all three seeds are reported; nothing was selected or dropped by outcome. Checkpoints were '
             'selected by Validation balanced accuracy (reference rule); F1 is the reporting focus.', '',
             '## Prespecified main comparison', '',
             f'**{estimand["definition"]}: {percent(estimand["mean_difference"])} percentage points** '
             f'(seed 42/7/123 differences: ' + ', '.join(percent(v) for v in estimand['seed_differences']) +
             f'; sample SD {percent(estimand["sd_difference"])}). Positive means correct pairing scored higher.', '',
             'SD describes classifier-run variation (subset, initialization, shuffle) only — not a confidence interval '
             'over new games or alignment seeds. No significance test is claimed.', '']
    for key in ('primary/joint/565', 'primary/joint/140', 'primary/frozen/565', 'primary/frozen/140', 'secondary/joint/565'):
        panel, mode, labels = key.split('/')
        title = {'primary': 'Original 178 Testing scenes', 'secondary': 'Secondary 83 real events (same two games; reported separately, never pooled)'}[panel]
        lines += [f'## {title} — {mode} mode, {labels} Training labels', '',
                  '| Metric (%) | Correct mean ± SD | B2 mean ± SD | Correct − B2 (42 / 7 / 123) | Mean difference |',
                  '|---|---|---|---|---|']
        for metric in METRIC_KEYS:
            c, b = summary[key]['correct'][metric], summary[key]['b2'][metric]
            d = summary[key]['paired_correct_minus_b2'][metric]
            lines.append(f'| {metric} | {percent(c["mean"])} ± {percent(c["sd"])} | {percent(b["mean"])} ± {percent(b["sd"])} | '
                         + ' / '.join(percent(v) for v in d['values']) + f' | {percent(d["mean"])} |')
        lines.append('')
    lines += ['## Validation selections (B2 fits)', '', '| Fit | Selected epoch | Stopped epoch | Updates | Validation BACC | Validation macro-F1 |',
              '|---|---|---|---|---|---|']
    for fit in fits:
        lines.append(f'| {fit["fit_id"]} | {fit["selected_epoch"]} | {fit["stopped_epoch"]} | {fit["updates"]} | '
                     f'{percent(fit["Validation"]["balanced_accuracy"])} | {percent(fit["Validation"]["macro_f1"])} |')
    lines += ['', '## Alignment and donor checks', '',
              f'- QA stage audit: {qa["status"]} via `{qa["method"]}`; final projector `{qa["alignment"]["checkpoint"]}` '
              f'(SHA256 {qa["alignment"]["sha256"]}).',
              f'- Donor maps: {donors["individual_rows"]} individual and {donors["group_rows"]} group Training rows; every complete '
              f'donor answer disagrees in at least one requested fact; group residual fact agreement '
              f'{percent(donors["group_residual_fact_agreement_rate"])}% (multi-fact answers can keep some correct facts). '
              'Validation QA stayed correctly paired.', '',
              '## Interpretation rules fixed before running', '',
              '| Possible result | Allowed interpretation |', '|---|---|',
              '| Correct pairing has higher F1 in frozen and joint modes | Correct pairing throughout alignment helps under both '
              'specified evaluations; negative supervision is not a neutral control |',
              '| Correct pairing has higher frozen F1, but joint F1 is similar | The frozen representations differ in usable '
              'activity information; later adaptation reduces the observed gap, without proving the mechanism |',
              '| QA is worse for B2, but activity F1 is similar | QA corruption affects the description task without a clear '
              'activity-F1 effect in this setup |',
              '| Correct and mismatched conditions remain similar | No clear activity advantage from correct full-history '
              'pairing is established by this control |',
              '| Results disagree by budget, seed, or metric | Report the disagreement; do not pick the most favorable panel |', '',
              '## Limitations', '',
              '- Both Testing panels were inspected during earlier development: development-informed, not untouched confirmation. '
              'Only two Testing games and 23 primary handoffs; one handoff changes balanced accuracy by about 2.2 points.',
              '- One alignment run and one donor map; three classifier seeds are not alignment replications.',
              '- Deliberately incompatible answers are negative supervision, not a neutral no-training baseline. B versus B2 '
              'does not isolate warm-start removal.',
              '- Correct-pair references are the previously completed, hash-locked fits (not retrained); their saved Testing '
              'predictions were re-scored by this audit and the joint ones match the final-ABC replay exactly.', '']
    return '\n'.join(lines)


def write_text_once(path, text):
    path = Path(path)
    if path.exists():
        if path.read_text() != text:
            raise RuntimeError(f'{path} exists with different content; refusing to overwrite audited results')
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text)
    temporary.replace(path)
    return True


# ----------------------------------------------------------------------------- entry point
def describe(root):
    return {'status': 'DESCRIBE_ONLY_NO_WRITES', 'audit_command': '.venv/bin/python -m src.evaluation.b2_full_pairing_report --audit',
            'outputs': {k: str(v) for k, v in activity.paths(root).items() if k in ('reports', 'completion_verification', 'results_md')},
            'final_marker': 'completion_verification.json status PASS, written only after every check passed'}


def report(root, execute=False):
    root = Path(root)
    if not execute:
        return describe(root)
    with prep.process_lock(activity.paths(root)['out'] / 'audit'):
        return _audit(root)


def _audit(root):
    from src.evaluation import b2_audit_recovery as recovery
    p = activity.paths(root)
    complete = json.loads(p['complete'].read_text())
    assert complete['status'] == 'training_and_testing_complete_audit_pending' and complete['training_fits'] == 12
    checks = []
    recovery.verify_source_lock(root, include_large=True)
    prep.verify_preparation(root)
    recovery.verify_runtime_hashes(root)
    checks.append('source lock, donor/reference preparation and activity runtime hashes unchanged')
    plan = json.loads((root / prep.PLAN).read_text())
    cfg = activity.activity_config(plan)
    protocol = json.loads(p['protocol'].read_text())
    assert protocol['config'] == cfg
    specs = json.loads(p['schedule'].read_text())
    assert specs == activity.schedule() and len(specs) == 12
    lock = json.loads(p['execution_lock'].read_text())
    for key, path in (('protocol_sha256', p['protocol']), ('schedule_sha256', p['schedule']), ('subsets_sha256', p['subsets']),
                      ('runtime_hashes_sha256', p['runtime_hashes']), ('preflight_sha256', p['preflight']),
                      ('features_sha256', p['features'])):
        assert file_hash(path) == lock[key], key
    preflight = json.loads(p['preflight'].read_text())
    assert preflight['status'] == 'passed' and preflight['optimizer_steps'] == 0
    testing_lock = activity.verify_selection_lock(root)
    assert [e['fit_id'] for e in testing_lock['fits']] == [s['fit_id'] for s in specs]
    checks.append('execution lock, Training-only preflight and twelve-fit selection lock verified')
    qa = qa_audit(root)
    donors = donor_audit(root)
    checks.append('B2 QA stage audit PASS; donor maps independently re-verified')
    features = torch.load(p['features'], map_location='cpu', weights_only=True)
    assert features['projector_sha256'] == qa['alignment']['sha256']
    data = torch.load(root / protocol['data_cache'], map_location='cpu', weights_only=True)
    assert features['rows'] == {part: data['rows'][part] for part in ('Training', 'Validation')}
    panel = json.loads(p['testing_inputs'].read_text())
    assert panel['selection_lock_sha256'] == file_hash(p['testing_lock']) and panel['panel_sha256'] == file_hash(root / activity.ABC_PANEL)
    assert activity.id_digest(panel['secondary']) == plan['evaluation']['secondary_id_sha256']
    frozen_testing = torch.load(p['testing_frozen_features'], map_location='cpu', weights_only=True)
    assert frozen_testing['rows'] == panel['primary'] and frozen_testing['selection_lock_sha256'] == file_hash(p['testing_lock'])
    replay = json.loads(p['replay'].read_text())
    assert replay['status'] == 'passed' and replay['optimizer_steps'] == 0
    testing_labels = {name: torch.tensor([CLASSES.index(r['kind']) for r in panel[name]]) for name in ('primary', 'secondary')}
    cache = {'frozen': features['frozen'], 'joint_initial_Training': features['joint_initial_Training'], 'labels': data['labels'],
             'rows': data['rows'], 'panel': panel, 'testing_labels': testing_labels, 'testing_frozen': frozen_testing['features']}
    b2_state = torch.load(root / activity.FINAL_PROJECTOR, map_location='cpu', weights_only=True)['projector_state']
    encoder_state = torch.load(root / activity.ENCODER, map_location='cpu', weights_only=True)['encoder_state']
    from src.models.activity_finetuning import load_trainable_encoder
    from src.models.temporal_team_language import TemporalTeamProjector
    with torch.random.fork_rng(devices=[]):
        modules = {'encoder': load_trainable_encoder(root / activity.ENCODER, 'cpu'),
                   'projector': TemporalTeamProjector(2048, input_dim=96, hidden_dim=512), 'head': activity.head_for(42)}
    cache['state_metadata'] = state_membership(modules)
    del modules
    subsets = {r['key']: r for r in json.loads(p['subsets'].read_text())}
    fits = [audit_fit(root, spec, cfg, cache, b2_state, encoder_state, testing_lock, subsets) for spec in specs]
    checks.append('all twelve fits: starts, init, scalers, class weights, Adam steps, recovery, selection/patience/stopping, '
                  'saved logits and Testing predictions re-derived')
    references = audit_references(root, specs, cache)
    checks.append('correct-pair reference predictions re-scored; joint references equal the final-ABC replay exactly')
    seed_rows, game_rows, summary, paired, estimand = tables(specs, fits, references)
    outputs = {p['reports'] / 'b2_metrics_by_seed.csv': to_csv(seed_rows),
               p['reports'] / 'b2_metrics_by_game.csv': to_csv(game_rows),
               p['reports'] / 'b2_paired_differences.csv': to_csv(paired),
               p['reports'] / 'b2_summary.json': json.dumps({'primary_estimand': estimand, 'summary': summary,
                                                            'fits': fits, 'qa': qa, 'donors': donors},
                                                           indent=2, allow_nan=False, default=str) + '\n',
               p['results_md']: markdown(summary, paired, estimand, fits, qa, donors) + recovery.disclosure(root)}
    for path, text in outputs.items():
        write_text_once(path, text)
    recovery.verify_source_lock(root, include_large=False)
    recovery.verify_runtime_hashes(root, include_large=False)
    verification = {'status': 'PASS', 'final_marker': True, 'fits_audited': 12, 'primary_Testing_records': 12,
                    'secondary_Testing_records': 3, 'reference_records': len(references), 'checks': checks,
                    'primary_estimand': estimand, 'activity_complete_sha256': file_hash(p['complete']),
                    'testing_lock_sha256': file_hash(p['testing_lock']),
                    'artifacts': {str(path.relative_to(root)): file_hash(path) for path in outputs},
                    'metric_implementation': 'independent confusion-matrix code in src/evaluation/b2_full_pairing_report.py'}
    write_text_once(p['completion_verification'], json.dumps(verification, indent=2, allow_nan=False) + '\n')
    print('B2_AUDIT_PASS', json.dumps(estimand), flush=True)
    return verification


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true', help='Run the independent CPU audit and write the final report')
    args = parser.parse_args(argv)
    print(json.dumps(report(Path(__file__).resolve().parents[2], execute=args.audit), indent=2, default=str))


if __name__ == '__main__':
    main()
