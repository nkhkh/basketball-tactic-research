"""Inference-only, user-requested post-hoc comparison on 178+83 real events."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import statistics
import time

import torch

from src.data.movement_pairs import file_hash
from src.evaluation import b2_audit_recovery as recovery
from src.training import activity_b2_full_pairing as activity
from src.training import final_abc_common as common

NAME = 'expanded-final-evaluation-2026-11-17'
DOC = 'EXPANDED_FINAL_EVALUATION_2026_11_17.md'
METHODS = ('aligned_qwen', 'nets', 'ordered_noqwen', 'shuffled_qwen', 'unaligned_qwen', 'b2_qwen')
LABELS = {'aligned_qwen': 'Correct-pair Qwen', 'nets': 'NETS-style', 'ordered_noqwen': 'A: ordered no-Qwen',
          'shuffled_qwen': 'B: group-shuffled QA', 'unaligned_qwen': 'Unaligned Qwen',
          'b2_qwen': 'B2: all-stage mismatched QA'}
FIELDS = ('macro_f1', 'picks_f1', 'handoffs_f1', 'accuracy', 'balanced_accuracy',
          'picks_precision', 'picks_recall', 'handoffs_precision', 'handoffs_recall')


def now():
    return datetime.now(timezone.utc).isoformat()


def paths(root):
    root = Path(root)
    return root / 'outputs/experiments' / NAME, root / 'outputs/checkpoints/classification' / NAME


def describe():
    return {'status': 'describe_only_no_writes', 'panel': 'expanded261', 'picks': 220, 'handoffs': 41,
            'fits': 48, 'new_training': False, 'new_inference_only_for_missing_secondary83': True,
            'historical_reports_preserved': True}


def validate_panel(panel):
    from src.data.final_abc_evaluation import overlap
    primary, secondary = panel['primary'], panel['secondary']
    for rows, expected in ((primary, Counter(picks=155, handoffs=23)),
                           (secondary, Counter(picks=65, handoffs=18))):
        if Counter(row['kind'] for row in rows) != expected:
            raise ValueError('Unexpected class counts')
    rows = primary + secondary
    if len({row['window_id'] for row in rows}) != 261:
        raise ValueError('Duplicate event window')
    if any(row['partition'] != 'Testing' or row['combined'] or row['other_target_center_in_window'] for row in rows):
        raise ValueError('Invalid Testing membership or event exclusions')
    if len({row['game_id'] for row in rows}) != 2:
        raise ValueError('Expected exactly two historical Testing games')
    if {row['possession_id'] for row in secondary} - {row['possession_id'] for row in primary}:
        raise ValueError('Unexpected new possession')
    if any(overlap(first, second) for index, first in enumerate(rows) for second in rows[index + 1:]):
        raise ValueError('Overlapping selected event windows')
    return rows


def registry(root):
    root = Path(root)
    entries = []
    for mode, methods in (('joint', METHODS), ('frozen', ('aligned_qwen', 'b2_qwen'))):
        for method in methods:
            for count, pct in activity.BUDGETS.items():
                for seed in activity.SEEDS:
                    if method == 'b2_qwen':
                        fit = activity.fit_id(mode, seed, pct)
                        output = activity.paths(root)['fits_out'] / fit
                        saved = activity.paths(root)['fits_saved'] / fit
                    elif mode == 'frozen':
                        study, fit = activity.reference_fit(mode, seed, pct)
                        output = root / 'outputs/classification' / study / 'fits' / fit
                        saved = root / 'outputs/checkpoints/classification' / study / 'fits' / fit
                    else:
                        ref = common.reference(root, method, seed, pct / 100)
                        output, saved, fit = ref['output'], ref['saved'], ref['fit_id']
                    primary_record, primary_tensor = output / 'Testing.json', saved / 'Testing.pt'
                    if method in ('ordered_noqwen', 'shuffled_qwen'):
                        primary_record = root / 'outputs/classification' / common.STUDY / 'primary' / fit / 'original.json'
                        primary_tensor = root / 'outputs/checkpoints/classification' / common.STUDY / 'primary' / fit / 'original.pt'
                    secondary_record = secondary_tensor = None
                    if mode == 'joint' and pct == 100:
                        if method == 'b2_qwen':
                            secondary_record, secondary_tensor = output / 'secondary83.json', saved / 'secondary83.pt'
                        else:
                            secondary_record = root / 'outputs/classification' / common.STUDY / 'robustness' / fit / 'secondary83.json'
                            secondary_tensor = root / 'outputs/checkpoints/classification' / common.STUDY / 'robustness' / fit / 'secondary83.pt'
                    entry = {'key': f'{mode}-{method}-seed{seed}-n{count}', 'mode': mode, 'method': method,
                             'seed': seed, 'Training_count': count, 'result': output / 'results.json',
                             'checkpoint': saved / 'best.pt', 'primary_record': primary_record,
                             'primary_tensor': primary_tensor, 'secondary_record': secondary_record,
                             'secondary_tensor': secondary_tensor}
                    entries.append({key: str(value.relative_to(root)) if isinstance(value, Path) else value
                                    for key, value in entry.items()})
    return entries


def verify_histories(root):
    root = Path(root)
    recovery.verify_source_lock(root)
    recovery.verify_runtime_hashes(root)
    assert recovery.verify_preserved(root) == 224
    common.verify_preparation(root)
    activity.verify_selection_lock(root)
    for study in (activity.ACTIVITY_RUN, common.STUDY):
        path = root / 'outputs/classification' / study / 'completion_verification.json'
        assert common.read(path)['status'] == 'PASS'


def check_deadlines(root):
    from src.training import b2_preparation
    b2_preparation.check_deadline(root)
    common.check_deadline(root)


def checkpoint_hash(result):
    value = result.get('best_checkpoint_sha256', result.get('best_sha256'))
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError('Missing historical checkpoint hash')
    return value


def prepare(root):
    root = Path(root)
    verify_histories(root)
    panel = common.read(root / activity.ABC_PANEL)
    validate_panel(panel)
    manifest = common.read(root / activity.DATA_MANIFEST)
    testing_games = {row['game_id'] for row in panel['primary'] + panel['secondary']}
    assert all(manifest['assignments'][game] == 'Testing' for game in testing_games)
    specs = registry(root)
    locked = {DOC, 'tests/test_expanded_final_evaluation.py', activity.ABC_PANEL, activity.DATA_MANIFEST,
              activity.ENCODER, activity.FINAL_PROJECTOR, activity.CORRECT_GROUP}
    for directory, suffix in (('src', '.py'), ('configs', '.json')):
        locked.update(str(path.relative_to(root)) for path in (root / directory).rglob('*' + suffix))
    locked.update(panel['raw_hashes'])
    for spec in specs:
        result = common.read(root / spec['result'])
        assert result['best_checkpoint'] == spec['checkpoint']
        assert file_hash(root / spec['checkpoint']) == checkpoint_hash(result)
        record = common.read(root / spec['primary_record'])
        expected = record.get('selected_checkpoint_sha256', record.get('checkpoint_sha256'))
        assert expected == checkpoint_hash(result)
        for key in ('result', 'checkpoint', 'primary_record', 'primary_tensor', 'secondary_record', 'secondary_tensor'):
            if spec[key] is not None:
                locked.add(spec[key])
    hashes = {path: file_hash(root / path) for path in sorted(locked)}
    output, _ = paths(root)
    protocol = {**describe(), 'status': 'LOCKED_BEFORE_NEW_SECONDARY_INFERENCE',
                'post_hoc_requested_after_original_results': True,
                'panels': {name: panel[name] for name in ('primary', 'secondary')},
                'metrics': list(FIELDS), 'fit_registry': specs, 'source_and_input_hashes': hashes,
                'source_protocol': DOC, 'weights_scalers_heads_thresholds_selection_unchanged': True}
    common.write_once(output / 'protocol.json', protocol)
    return protocol


def check_lock(root, protocol):
    common.verify_hashes(root, protocol['source_and_input_hashes'])
    check_deadlines(root)


def validate_bundle(bundle, rows):
    if bundle['rows'] != rows:
        raise ValueError('Prediction rows differ from the fixed ordered panel')
    truth = torch.tensor([('picks', 'handoffs').index(row['kind']) for row in rows])
    if not torch.equal(bundle['labels'], truth):
        raise ValueError('Prediction labels differ from original provider labels')
    if bundle['logits'].shape != (len(rows), 2) or not torch.isfinite(bundle['logits']).all():
        raise ValueError('Invalid logits')
    if not torch.equal(bundle['predictions'], bundle['logits'].argmax(1)):
        raise ValueError('Prediction rule is not the fixed argmax')


def measure(labels, predictions, rows):
    matrix = [[0, 0], [0, 0]]
    for truth, predicted in zip(labels.tolist(), predictions.tolist()):
        matrix[truth][predicted] += 1
    precision, recall, f1 = [], [], []
    for index in (0, 1):
        actual, guessed = sum(matrix[index]), sum(row[index] for row in matrix)
        correct = matrix[index][index]
        precision.append(correct / guessed if guessed else 0.)
        recall.append(correct / actual if actual else 0.)
        f1.append(2 * correct / (actual + guessed) if actual + guessed else 0.)
    result = {'samples': len(rows), 'confusion_matrix': matrix, 'macro_f1': sum(f1) / 2,
              'balanced_accuracy': sum(recall) / 2, 'accuracy': sum(matrix[index][index] for index in (0, 1)) / len(rows)}
    for index, name in enumerate(('picks', 'handoffs')):
        for key, values in (('precision', precision), ('recall', recall), ('f1', f1)):
            result[name + '_' + key] = values[index]
    return result


def combine(primary, secondary, panel):
    rows = validate_panel(panel)
    validate_bundle(primary, panel['primary'])
    validate_bundle(secondary, panel['secondary'])
    return {'rows': rows, **{key: torch.cat([primary[key], secondary[key]])
                            for key in ('labels', 'predictions', 'logits')}}


def cpu_logits(spec, state, features):
    from src.models.activity_final_abc import head_for
    method = 'aligned_qwen' if spec['method'] == 'b2_qwen' else spec['method']
    head = head_for(method, spec['seed']).eval().requires_grad_(False)
    head.load_state_dict(state['head_state'])
    with torch.inference_mode():
        return torch.cat([head((chunk - state['mean']) / state['std']) for chunk in features.split(64)])


def load_existing(root, spec, panel_name, rows):
    bundle = torch.load(root / spec[panel_name + '_tensor'], map_location='cpu', weights_only=True)
    record = common.read(root / spec[panel_name + '_record'])
    tensor_hash = record.get('tensor_sha256', record.get('prediction_sha256'))
    if tensor_hash:
        assert file_hash(root / spec[panel_name + '_tensor']) == tensor_hash
    validate_bundle(bundle, rows)
    return bundle


def replay_exact(current, historical):
    if current['rows'] != historical['rows'] or not torch.equal(current['labels'], historical['labels']):
        raise ValueError('Original replay panel differs')
    if not torch.equal(current['predictions'], historical['predictions']):
        raise ValueError('Original-scene predictions changed; stop rather than weakening the gate')
    for key in ('features', 'logits'):
        if key in historical:
            torch.testing.assert_close(current[key], historical[key], atol=2e-3, rtol=2e-3)
    return {'status': 'PASS', 'exact_predictions': True,
            'maximum_logit_delta': float((current['logits'] - historical['logits']).abs().max())}


class Inference:
    def __init__(self, root, protocol):
        self.root, self.protocol = root, protocol
        self.tokenizer = self.llm = None
        self.versions = None
        self.frozen = {}
        self.arrays = None
        self.interface = activity.interface(root)

    def language(self):
        if self.llm is None:
            from src.models.language_v2 import load_frozen_v2_language
            self.tokenizer, self.llm, config = load_frozen_v2_language(self.root, 'mps')
            assert config['revision'] == '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
            self.versions = [parameter._version for parameter in self.llm.parameters()]

    def inputs(self):
        if self.arrays is None:
            from src.data.final_abc_evaluation import load_raw
            manifest = common.read(self.root / activity.DATA_MANIFEST)
            self.arrays = {}
            for name, rows in self.protocol['panels'].items():
                raw, hashes = load_raw(self.root, manifest, rows)
                common.verify_hashes(self.root, hashes)
                self.arrays[name] = raw[:, activity.OFFSETS]
        return self.arrays

    def feature_pair(self, spec, state):
        from src.models.activity_finetuning import load_trainable_encoder
        from src.models.activity_final_abc import features
        from src.models.temporal_team_language import TemporalTeamProjector
        method = 'aligned_qwen' if spec['method'] == 'b2_qwen' else spec['method']
        if spec['mode'] == 'frozen' and spec['method'] in self.frozen:
            return self.frozen[spec['method']]
        check_lock(self.root, self.protocol)
        device = 'cpu' if spec['mode'] == 'frozen' or method == 'nets' else 'mps'
        encoder = load_trainable_encoder(self.root / activity.ENCODER, device)
        if spec['mode'] == 'joint':
            encoder.load_state_dict(state['encoder_state'])
        projector = None
        if method != 'nets':
            projector = TemporalTeamProjector(2048, input_dim=96, hidden_dim=512).to(device)
            if spec['mode'] == 'frozen':
                source = activity.FINAL_PROJECTOR if spec['method'] == 'b2_qwen' else activity.CORRECT_GROUP
                weights = torch.load(self.root / source, map_location='cpu', weights_only=True)['projector_state']
            else:
                weights = state['projector_state']
            projector.load_state_dict(weights)
        modules = [encoder] + ([projector] if projector is not None else [])
        original = [{key: value.detach().cpu().clone() for key, value in module.state_dict().items()} for module in modules]
        for module in modules:
            module.eval().requires_grad_(False)
        if method not in ('nets', 'ordered_noqwen'):
            self.language()
        pair = {}
        with torch.inference_mode():
            for name, array in self.inputs().items():
                if spec['mode'] == 'frozen':
                    pair[name] = activity.frozen_route(encoder, projector, self.llm, self.tokenizer, array,
                                                       self.interface, batch=4, check=lambda: check_deadlines(self.root))
                else:
                    values = []
                    for chunk in array.split(8):
                        check_deadlines(self.root)
                        values.append(features(method, encoder, projector, self.llm, self.tokenizer,
                                               chunk.to(device), self.interface).cpu())
                    pair[name] = torch.cat(values)
                assert torch.isfinite(pair[name]).all()
        for module, expected in zip(modules, original):
            assert all(torch.equal(value.detach().cpu(), expected[key]) for key, value in module.state_dict().items())
        if self.llm is not None:
            assert self.versions == [parameter._version for parameter in self.llm.parameters()]
            assert not self.llm.training and all(not parameter.requires_grad and parameter.grad is None for parameter in self.llm.parameters())
        if spec['mode'] == 'frozen':
            self.frozen[spec['method']] = pair
        del encoder, projector, modules
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        return pair

    def evaluate(self, spec, state, primary):
        from src.models.activity_final_abc import head_for
        feature_pair = self.feature_pair(spec, state)
        device = 'cpu' if spec['mode'] == 'frozen' or spec['method'] == 'nets' else 'mps'
        method = 'aligned_qwen' if spec['method'] == 'b2_qwen' else spec['method']
        head = head_for(method, spec['seed']).to(device).eval().requires_grad_(False)
        head.load_state_dict(state['head_state'])
        results = {}
        for name, feature in feature_pair.items():
            with torch.inference_mode():
                batch = 64 if device == 'cpu' else 8
                logits = torch.cat([head((chunk.to(device) - state['mean'].to(device)) / state['std'].to(device)).cpu()
                                    for chunk in feature.split(batch)])
            rows = self.protocol['panels'][name]
            results[name] = {'features': feature, 'logits': logits, 'predictions': logits.argmax(1), 'rows': rows,
                             'labels': torch.tensor([('picks', 'handoffs').index(row['kind']) for row in rows])}
        replay = replay_exact(results['primary'], primary)
        return results['secondary'], replay


def csv_write(path, records):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    Path(path).write_text(stream.getvalue())


def audit(root, protocol):
    output, saved = paths(root)
    check_lock(root, protocol)
    records, by_game, combined_artifacts = [], [], {}
    for spec in protocol['fit_registry']:
        primary = load_existing(root, spec, 'primary', protocol['panels']['primary'])
        state = torch.load(root / spec['checkpoint'], map_location='cpu', weights_only=True)
        if spec['secondary_tensor']:
            secondary = load_existing(root, spec, 'secondary', protocol['panels']['secondary'])
        else:
            receipt_path = output / 'inference' / (spec['key'] + '.json')
            receipt = common.read(receipt_path)
            assert receipt['checkpoint_sha256'] == protocol['source_and_input_hashes'][spec['checkpoint']]
            assert receipt['protocol_sha256'] == file_hash(output / 'protocol.json')
            assert receipt['optimizer_steps'] == 0 and receipt['replay']['exact_predictions'] is True
            assert file_hash(root / receipt['tensor']) == receipt['tensor_sha256']
            secondary = torch.load(root / receipt['tensor'], map_location='cpu', weights_only=True)
            combined_artifacts[str(receipt_path.relative_to(root))] = file_hash(receipt_path)
            combined_artifacts[receipt['tensor']] = receipt['tensor_sha256']
        validate_bundle(secondary, protocol['panels']['secondary'])
        for bundle in (primary, secondary):
            if 'features' in bundle:
                replay = cpu_logits(spec, state, bundle['features'])
                torch.testing.assert_close(replay, bundle['logits'], atol=2e-3, rtol=2e-3)
                assert torch.equal(replay.argmax(1), bundle['predictions'])
        expanded = combine(primary, secondary, protocol['panels'])
        for panel_name, bundle in (('original178', primary), ('additional83', secondary), ('expanded261', expanded)):
            identity = {key: spec[key] for key in ('mode', 'method', 'seed', 'Training_count')}
            records.append({**identity, 'panel': panel_name, **measure(bundle['labels'], bundle['predictions'], bundle['rows'])})
            for game in sorted({row['game_id'] for row in bundle['rows']}):
                mask = torch.tensor([row['game_id'] == game for row in bundle['rows']])
                rows = [row for row in bundle['rows'] if row['game_id'] == game]
                by_game.append({**identity, 'panel': panel_name, 'game': game,
                                **measure(bundle['labels'][mask], bundle['predictions'][mask], rows)})
    grouped = defaultdict(list)
    for record in records:
        grouped[tuple(record[key] for key in ('panel', 'mode', 'Training_count', 'method'))].append(record)
    summaries = []
    for (panel, mode, count, method), values in grouped.items():
        assert len(values) == 3 and {row['seed'] for row in values} == set(activity.SEEDS)
        summaries.append({'panel': panel, 'mode': mode, 'Training_count': count, 'method': method,
                          'seeds': [row['seed'] for row in values], **{
                              field + suffix: statistics.mean(row[field] for row in values) if suffix == '_mean'
                              else statistics.stdev(row[field] for row in values)
                              for field in FIELDS for suffix in ('_mean', '_sd')}})
    paired = []
    for record in records:
        if record['method'] == 'aligned_qwen':
            continue
        correct = next(row for row in records if row['method'] == 'aligned_qwen' and
                       all(row[key] == record[key] for key in ('panel', 'mode', 'Training_count', 'seed')))
        paired.append({**{key: record[key] for key in ('panel', 'mode', 'Training_count', 'seed', 'method')},
                       'definition': 'correct_minus_comparator', **{field: correct[field] - record[field] for field in FIELDS}})
    csv_write(output / 'metrics_by_seed.csv', records)
    csv_write(output / 'metrics_by_game.csv', by_game)
    csv_write(output / 'means_and_sd.csv', summaries)
    csv_write(output / 'paired_differences.csv', paired)
    summary = {'status': 'PASS', 'fits': 48, 'expanded_scenes_per_fit': 261,
               'distinct_events_not_independent_games': True, 'games': 2, 'picks': 220, 'handoffs': 41,
               'post_hoc_evaluation_extension': True, 'summaries': summaries, 'paired_differences': paired,
               'optimizer_steps': 0, 'preserved_original_B2_artifacts': recovery.verify_preserved(root)}
    common.write(output / 'summary.json', summary)
    lines = ['# Expanded final comparisons: 261 real events', '',
             '220 picks and 41 handoffs from the same two Testing games. This user-requested extension was specified after earlier results were seen. No model was retrained or selected using these scores. Original178 and additional83 remain separately available in the CSVs.', '',
             'Scores are mean ± sample SD over three classifier seeds, not new games or alignment replications. Every metric is recomputed from concatenated scene-level predictions; F1s are not averaged across panels.', '']
    for mode in ('joint', 'frozen'):
        for count in activity.BUDGETS:
            lines += [f'## {mode.title()} mode — {count} Training labels', '',
                      '| Method | Macro-F1 | Pick F1 | Handoff F1 | Accuracy | Balanced accuracy |',
                      '|---|---:|---:|---:|---:|---:|']
            for row in summaries:
                if row['panel'] == 'expanded261' and row['mode'] == mode and row['Training_count'] == count:
                    lines.append('| ' + LABELS[row['method']] + ' | ' + ' | '.join(
                        f'{100 * row[field + "_mean"]:.2f} ± {100 * row[field + "_sd"]:.2f}'
                        for field in FIELDS[:5]) + ' |')
            lines.append('')
    lines += ['## Reporting limits', '',
              '- Additional events come from already represented possessions; temporal overlap is excluded, but possession/game dependence remains.',
              '- Larger event count does not guarantee higher scores, independence, significance or generalization to new games.',
              '- Original historical primary results and all scientific artifacts remain unchanged. This expanded report supplements rather than retroactively replaces the original protocols.',
              '- Head-only and joint results are different evaluations. Correct activity labels were used for both correct-QA and B2 activity training.',
              '- Historical C mirror/noise results still concern original178; no transformed additional83 inference is part of this extension.',
              '- Full class precision/recall/F1, per-seed and per-game results, both component panels and paired differences are saved beside summary.json.', '']
    report = root / 'EXPANDED_FINAL_RESULTS_261.md'
    common.write_once(output / 'report_content.json', {'markdown': '\n'.join(lines)})
    if report.exists():
        assert report.read_text() == '\n'.join(lines)
    else:
        report.write_text('\n'.join(lines))
    for path in [output / name for name in ('metrics_by_seed.csv', 'metrics_by_game.csv', 'means_and_sd.csv',
                                           'paired_differences.csv', 'summary.json', 'report_content.json')] + [report]:
        combined_artifacts[str(path.relative_to(root))] = file_hash(path)
    check_lock(root, protocol)
    common.write(output / 'completion_verification.json', {'status': 'PASS', 'finished_utc': now(), 'models': 48,
                 'predictions_expanded': 48 * 261, 'protocol_sha256': file_hash(output / 'protocol.json'),
                 'artifacts': combined_artifacts, 'historical_inputs_unchanged': True, 'optimizer_steps': 0})
    return summary


def run(root, execute=False, prepare_only=False, audit_only=False):
    if not execute and not prepare_only and not audit_only:
        return describe()
    root = Path(root)
    output, saved = paths(root)
    with common.process_lock(output):
        if (output / 'completion_verification.json').exists():
            receipt = common.read(output / 'completion_verification.json')
            protocol = common.read(output / 'protocol.json')
            check_lock(root, protocol)
            assert receipt['status'] == 'PASS' and receipt['protocol_sha256'] == file_hash(output / 'protocol.json')
            common.verify_hashes(root, receipt['artifacts'])
            return {'status': 'already_complete_verified_no_inference', 'fits': 48}
        protocol = prepare(root)
        if prepare_only:
            return {'status': 'prepared_no_model_load', 'fits': 48}
        if audit_only:
            return audit(root, protocol)
        if not torch.backends.mps.is_available():
            raise RuntimeError('Pinned local MPS route required')
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
        torch.set_num_threads(2)
        context = Inference(root, protocol)
        started = time.monotonic()
        for index, spec in enumerate(protocol['fit_registry']):
            if spec['secondary_tensor']:
                continue
            receipt_path = output / 'inference' / (spec['key'] + '.json')
            if receipt_path.exists():
                receipt = common.read(receipt_path)
                assert receipt['protocol_sha256'] == file_hash(output / 'protocol.json')
                assert receipt['checkpoint_sha256'] == protocol['source_and_input_hashes'][spec['checkpoint']]
                assert file_hash(root / receipt['tensor']) == receipt['tensor_sha256']
                continue
            check_lock(root, protocol)
            common.write(output / 'live.json', {'status': 'inference_only', 'fit': spec['key'],
                         'registry_index': index + 1, 'elapsed_seconds': time.monotonic() - started, 'updated_utc': now()})
            primary = load_existing(root, spec, 'primary', protocol['panels']['primary'])
            state = torch.load(root / spec['checkpoint'], map_location='cpu', weights_only=True)
            secondary, replay = context.evaluate(spec, state, primary)
            validate_bundle(secondary, protocol['panels']['secondary'])
            target = saved / (spec['key'] + '-secondary83.pt')
            activity.atomic_save(target, secondary)
            common.write(receipt_path, {'status': 'complete', 'optimizer_steps': 0, 'replay': replay,
                         'protocol_sha256': file_hash(output / 'protocol.json'),
                         'checkpoint_sha256': protocol['source_and_input_hashes'][spec['checkpoint']],
                         'tensor': str(target.relative_to(root)), 'tensor_sha256': file_hash(target)})
            print('EXPANDED_SECONDARY_INFERENCE_COMPLETE', spec['key'], flush=True)
        del context
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        result = audit(root, protocol)
        common.write(output / 'live.json', {'status': 'complete_audit_PASS', 'updated_utc': now(),
                     'elapsed_seconds': time.monotonic() - started, 'fits': 48})
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--prepare', action='store_true')
    group.add_argument('--run', action='store_true')
    group.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    result = run(Path(__file__).resolve().parents[2], execute=args.run,
                 prepare_only=args.prepare, audit_only=args.audit)
    print(json.dumps({key: value for key, value in result.items() if key not in ('summaries', 'paired_differences')}, indent=2))


if __name__ == '__main__':
    main()
