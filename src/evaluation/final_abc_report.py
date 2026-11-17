"""Independent saved-only CPU audit and descriptive reports; no encoder/LLM calls."""
import argparse
from collections import defaultdict
import csv
import io
import math
from pathlib import Path
import statistics

import torch
from src.data.movement_pairs import file_hash
from src.evaluation.embedding_probe import score
from src.evaluation.final_abc import metrics, verify_selections
from src.models.activity_finetuning import improved
from src.models.activity_final_abc import head_for
from src.training.activity_final_abc import validate_recovery
from src.training.activity_no_alignment import training_scaling
from src.training.final_abc_common import (config, locations, read, write, reference, verify_hashes,
                                         verify_preparation, check_deadline)


def replay(bundle, state):
    assert torch.equal(bundle['mean'], state['mean']) and torch.equal(bundle['std'], state['std'])
    assert all(torch.equal(value, state['head_state'][key]) for key, value in bundle['head_state'].items())
    method = bundle['method']
    head = head_for(method, bundle['seed']).requires_grad_(False).eval()
    head.load_state_dict(state['head_state'])
    with torch.no_grad():
        logits = head((bundle['features'] - state['mean']) / state['std'])
    torch.testing.assert_close(logits, bundle['logits'], atol=2e-3, rtol=2e-3)
    assert torch.equal(logits.argmax(1), bundle['predictions'])
    return metrics(bundle['labels'], bundle['predictions'], bundle['rows'])


def flip_statistics(original, changed):
    assert torch.equal(original['labels'], changed['labels'])
    assert [row['window_id'] for row in original['rows']] == [row['window_id'] for row in changed['rows']]
    old, new, labels = original['predictions'], changed['predictions'], original['labels']
    probability_delta = (changed['logits'].softmax(1)[:, 1] - original['logits'].softmax(1)[:, 1]).abs()
    return {'flips': int((old != new).sum()),
            'mean_absolute_handoff_probability_change': float(probability_delta.mean()),
            'by_true_class': {name: {'support': int((labels == label).sum()),
                'pick_to_handoff': int(((old == 0) & (new == 1) & (labels == label)).sum()),
                'handoff_to_pick': int(((old == 1) & (new == 0) & (labels == label)).sum()),
                'correct_to_wrong': int(((old == labels) & (new != labels) & (labels == label)).sum()),
                'wrong_to_correct': int(((old != labels) & (new == labels) & (labels == label)).sum())}
                for label, name in enumerate(('picks', 'handoffs'))}}


def flat_metric(metric):
    return {'balanced_accuracy': metric['balanced_accuracy'], 'macro_f1': metric['macro_f1'],
            'accuracy': metric['accuracy'], **{
                f'{name}_{field}': metric[field][index]
                for index, name in enumerate(('picks', 'handoffs'))
                for field in ('precision', 'recall', 'f1')}}


def aggregate(records, keys, values):
    grouped = defaultdict(list)
    for record in records:
        grouped[tuple(record[key] for key in keys)].append(record)
    return [{**dict(zip(keys, group)), 'n': len(rows), **{
                value + suffix: (statistics.mean([row[value] for row in rows]) if suffix == '_mean'
                                 else statistics.stdev([row[value] for row in rows]) if len(rows) > 1 else 0.)
                for value in values for suffix in ('_mean', '_sd')}}
            for group, rows in grouped.items()]


def csv_write(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = io.StringIO()
    if records:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(stream.getvalue())
    temporary.replace(path)


def audit_pairing(root):
    from src.training import alignment_final_pairing as alignment
    from src.evaluation.temporal_team_wording_controlled import evaluate as scorer
    from src.evaluation.temporal_team_wording_controlled_report import clause_audit_text
    cfg = alignment.load_config(root)
    paths = alignment.paths(root, cfg)
    rows, _, donors, _ = alignment._verify_prepared(root, cfg, paths)
    done = read(paths['arm_complete'])
    assert file_hash(root / done['checkpoint']) == done['checkpoint_sha256']
    assert done['updates'] == 2000 and not done['testing_opened']
    initial = torch.load(paths['initial_checkpoint'], map_location='cpu', weights_only=True)
    warm = torch.load(root / cfg['warm_checkpoint'], map_location='cpu', weights_only=True)['projector_state']
    assert initial['optimizer_steps'] == 0
    assert all(torch.equal(value, warm[key]) for key, value in initial['projector_state'].items())
    for path in [paths['baseline']] + [paths[f'epoch{epoch}_validation'] for epoch in range(1, 5)]:
        validation = read(path)
        for partition in ('new', 'old'):
            assert sum(entry['questions'] for entry in validation[partition].values()) == 750
            assert all(math.isfinite(entry['mean_example_token_nll']) and entry['mean_example_token_nll'] >= 0
                       for entry in validation[partition].values())
    for epoch in range(1, 5):
        check_deadline(root)
        state = torch.load(paths[f'epoch{epoch}_checkpoint'], map_location='cpu', weights_only=True)
        alignment.validate_boundary(state, cfg)
        assert state['updates'] == epoch * 500
        assert alignment.adam_steps(state['optimizer_state']) == [epoch * 500]
        assert all(torch.isfinite(value).all() for value in state['projector_state'].values())
        assert state['donor_map_sha256'] == file_hash(paths['donor_map'])
        assert state['protocol_sha256'] == file_hash(paths['protocol'])
        assert state['source_hashes_sha256'] == file_hash(paths['source_hashes'])
    predictions = read(paths['final_predictions'])
    assert len(predictions) == 750
    for row, prediction in zip(rows['Validation'], predictions):
        assert prediction['qa_id'] == row['qa_id'] and prediction['target'] == row['answer']
        form = alignment.answer_form(row)
        assert scorer(prediction['answer'], row, form) == prediction['primary_score']
        assert scorer(clause_audit_text(prediction['answer']), row, form) == prediction['secondary_clause_score']
    return {'status': 'PASS', 'checkpoints': 4, 'generation_scores_replayed': 750,
            'donor_bijection_verified': True, 'Validation_correctly_paired': True,
            'encoder_or_Qwen_forwards': 0, 'optimizer_steps': 0}


def audit_training(root):
    cfg = config(root)
    suite, output, saved = locations(root)
    verify_preparation(root)
    verify_selections(root)
    data = torch.load(root / read(output / 'preparation.json')['data_cache'], map_location='cpu', weights_only=True)
    source_encoder = torch.load(root / cfg['encoder_path'], map_location='cpu', weights_only=True)['encoder_state']
    subsets = {subset['key']: subset for subset in read(output / 'subsets.json')}
    count = 0
    for spec in read(output / 'schedule.json'):
        check_deadline(root)
        ref = reference(root, spec['method'], spec['seed'], spec['fraction'])
        result = read(ref['output'] / 'results.json')
        first, best, last = [torch.load(ref['saved'] / name, map_location='cpu', weights_only=True)
                             for name in ('initial.pt', 'best.pt', 'last.pt')]
        initial = torch.load(saved / f'initial_features_{spec["method"]}.pt', map_location='cpu', weights_only=True)
        indices = torch.tensor(subsets[spec['subset_key']]['indices'])
        mean, std = training_scaling(initial[spec['method']][indices])
        class_weights = len(indices) / (2 * torch.bincount(data['labels']['Training'][indices], minlength=2).float())
        assert torch.equal(first['indices'], indices) and first['updates'] == 0
        assert torch.equal(first['mean'], mean) and torch.equal(first['std'], std)
        assert torch.equal(first['class_weights'], class_weights)
        assert all(torch.equal(value, source_encoder[key]) for key, value in first['encoder_state'].items())
        alignment_path = cfg['alignment_path'] if spec['method'] == 'ordered_noqwen' else cfg['shuffled_alignment_path']
        source_projector = torch.load(root / alignment_path, map_location='cpu', weights_only=True)['projector_state']
        assert all(torch.equal(value, source_projector[key]) for key, value in first['projector_state'].items())
        expected_head = head_for(spec['method'], spec['seed']).state_dict()
        assert all(torch.equal(value, expected_head[key]) for key, value in first['head_state'].items())
        validate_recovery(last, len(indices), cfg)
        assert last['updates'] == result['updates'] == result['stopped_epoch'] * math.ceil(len(indices) / cfg['batch_size'])
        generator = torch.Generator().manual_seed(spec['seed'])
        for _ in range(result['stopped_epoch']):
            torch.randperm(len(indices), generator=generator)
        assert torch.equal(generator.get_state(), last['shuffle_state'])
        current, chosen, meaningful, patience = None, None, -1., 0
        for epoch, history in enumerate(result['history'], 1):
            assert history['epoch'] == epoch
            if improved(history['Validation'], current):
                current, chosen = history['Validation'], epoch
            if history['Validation']['balanced_accuracy'] > meaningful + cfg['meaningful_BACC_delta']:
                meaningful, patience = history['Validation']['balanced_accuracy'], 0
            else:
                patience += 1
            assert history['best_epoch'] == chosen and history['patience_used'] == patience
        assert chosen == result['selected_epoch'] == best['epoch']
        assert patience >= cfg['patience'] or result['stopped_epoch'] == cfg['max_epochs']
        evaluation = torch.load(root / result['evaluation'], map_location='cpu', weights_only=True)
        for partition, record in evaluation['data'].items():
            replay_bundle = {**record, **{key: evaluation[key] for key in ('mean', 'std', 'head_state')},
                             'method': spec['method'], 'seed': spec['seed']}
            expected_rows = ([data['rows']['Training'][index] for index in indices.tolist()]
                             if partition == 'Training_selected' else data['rows']['Validation'])
            assert record['rows'] == expected_rows
            assert torch.equal(record['labels'], torch.tensor([['picks', 'handoffs'].index(row['kind']) for row in expected_rows]))
            measured = replay(replay_bundle, best)
            for field, value in measured.items():
                assert result['metrics'][partition][field] == value
            count += len(record['labels'])
    return {'status': 'PASS', 'fits': 12, 'saved_predictions_replayed': count,
            'original_starts_subset_scaling_class_weights_selection_and_shuffle_verified': True,
            'encoder_or_Qwen_forwards': 0, 'optimizer_steps': 0}


def report(root, execute=False):
    if not execute:
        return {'mode': 'describe_only', 'audit': 'saved tensors and CPU classifier replay only'}
    root = Path(root)
    cfg = config(root)
    suite, output, _ = locations(root)
    pairing = audit_pairing(root)
    training = audit_training(root)
    table, comparisons, changes, flips, by_game = [], [], [], [], []
    total = 0
    for phase in ('primary', 'robustness'):
        complete = read(output / (phase + '_complete.json'))
        verify_hashes(root, complete['artifacts'])
        records = [read(root / path) for path in complete['artifacts'] if path.endswith('.json')]
        assert len(records) == complete['records']
        originals = {}
        for record in records:
            check_deadline(root)
            bundle = torch.load(root / record['tensor'], map_location='cpu', weights_only=True)
            assert file_hash(root / bundle['checkpoint']) == record['checkpoint_sha256']
            state = torch.load(root / bundle['checkpoint'], map_location='cpu', weights_only=True)
            measured = replay(bundle, state)
            assert measured == record['metrics']
            assert record['optimizer_steps'] == 0
            assert torch.equal(bundle['labels'], torch.tensor([['picks', 'handoffs'].index(row['kind']) for row in bundle['rows']]))
            total += len(bundle['labels'])
            if record['name'] == 'original':
                originals[(record['method'], record['seed'], record['fraction'])] = bundle
            table.append({'phase': phase, 'method': record['method'], 'seed': record['seed'],
                          'fraction': record['fraction'], 'condition': record['name'],
                          'samples': len(bundle['labels']), **flat_metric(measured)})
            for game, metric in measured['by_game'].items():
                by_game.append({**{key: table[-1][key] for key in ('phase', 'method', 'seed', 'fraction', 'condition')},
                                'game': game, 'samples': metric['samples'], **flat_metric(metric)})
        if phase == 'robustness':
            for record in records:
                if record['name'] in ('original', 'secondary83'):
                    continue
                bundle = torch.load(root / record['tensor'], map_location='cpu', weights_only=True)
                original = originals[(record['method'], record['seed'], record['fraction'])]
                original_metric = flat_metric(score(original['labels'], original['predictions']))
                current_metric = flat_metric(record['metrics'])
                delta = {key: current_metric[key] - value for key, value in original_metric.items()}
                changes.append({'method': record['method'], 'seed': record['seed'],
                                'condition': record['name'], **delta})
                flips.append({'method': record['method'], 'seed': record['seed'], 'condition': record['name'],
                              **flip_statistics(original, bundle)})
                flips[-1]['by_game'] = {}
                for game in sorted({row['game_id'] for row in bundle['rows']}):
                    mask = torch.tensor([row['game_id'] == game for row in bundle['rows']])
                    subsets = [{key: value[mask] if isinstance(value, torch.Tensor) and key in ('labels', 'predictions', 'logits')
                                else [row for row in value if row['game_id'] == game] if key == 'rows' else value
                                for key, value in source.items()} for source in (original, bundle)]
                    flips[-1]['by_game'][game] = flip_statistics(*subsets)
    for method in ('nets', 'aligned_qwen', 'unaligned_qwen'):
        for seed in cfg['seeds']:
            for fraction in cfg['fractions']:
                ref = reference(root, method, seed, fraction)
                metric = read(ref['output'] / 'Testing.json')['Testing']
                table.append({'phase': 'primary', 'method': method, 'seed': seed, 'fraction': fraction,
                              'condition': 'original', 'samples': metric['samples'], **flat_metric(metric)})
    value_fields = list(flat_metric(score(torch.tensor([0, 1]), torch.tensor([0, 1]))))
    noise_averages = []
    for method in cfg['c_methods']:
        for seed in cfg['seeds']:
            for sigma in (.25, 1.):
                draws = [row for row in table if row['phase'] == 'robustness' and row['method'] == method
                         and row['seed'] == seed and row['condition'].startswith(f'offset{sigma:g}_')]
                assert len(draws) == 3
                noise_averages.append({**{key: draws[0][key] for key in ('phase', 'method', 'seed', 'fraction', 'samples')},
                    'condition': f'offset{sigma:g}_mean_of_metrics',
                    **{field: statistics.mean(row[field] for row in draws) for field in value_fields}})
    table.extend(noise_averages)
    for method in cfg['c_methods']:
        for seed in cfg['seeds']:
            for sigma in (.25, 1.):
                draws = [row for row in changes if row['method'] == method and row['seed'] == seed
                         and row['condition'].startswith(f'offset{sigma:g}_draw')]
                assert len(draws) == 3
                changes.append({'method': method, 'seed': seed, 'condition': f'offset{sigma:g}_mean_of_metrics',
                                **{field: statistics.mean(row[field] for row in draws) for field in value_fields}})
    pair_specs = [('aligned_qwen', 'nets'), ('aligned_qwen', 'unaligned_qwen'),
                  ('aligned_qwen', 'ordered_noqwen'), ('aligned_qwen', 'shuffled_qwen')]
    lookup = {(row['phase'], row['method'], row['seed'], row['fraction'], row['condition']): row for row in table}
    for row in table:
        if row['method'] != 'aligned_qwen':
            continue
        for first, second in pair_specs:
            other = lookup[(row['phase'], second, row['seed'], row['fraction'], row['condition'])]
            original_gap = lookup[(row['phase'], first, row['seed'], row['fraction'], 'original')]['balanced_accuracy'] - lookup[(row['phase'], second, row['seed'], row['fraction'], 'original')]['balanced_accuracy']
            comparisons.append({'phase': row['phase'], 'comparison': first + '_minus_' + second,
                'seed': row['seed'], 'fraction': row['fraction'], 'condition': row['condition'],
                'panel_relationship': 'different_secondary_events_same_possessions' if row['condition'] == 'secondary83' else 'same_primary_scenes',
                **{field: row[field] - other[field] for field in value_fields},
                'balanced_accuracy_gap_change_from_original': row['balanced_accuracy'] - other['balanced_accuracy'] - original_gap})
    reports = output / 'reports'
    csv_write(reports / 'metrics_per_seed.csv', table)
    csv_write(reports / 'metrics_per_game.csv', by_game)
    csv_write(reports / 'metrics_seed_mean_sd.csv', aggregate(table, ['phase', 'method', 'fraction', 'condition'], value_fields))
    csv_write(reports / 'paired_gaps_per_seed.csv', comparisons)
    csv_write(reports / 'paired_gaps_mean_sd.csv', aggregate(comparisons, ['phase', 'comparison', 'fraction', 'condition'], value_fields + ['balanced_accuracy_gap_change_from_original']))
    csv_write(reports / 'robustness_changes.csv', changes)
    csv_write(reports / 'robustness_changes_seed_mean_sd.csv', aggregate(changes, ['method', 'condition'], value_fields))
    write(reports / 'flips_by_true_class.json', flips)
    receipt = {'status': 'PASS', 'pairing': pairing, 'training': training, 'inference_predictions_replayed': total,
               'phase_records': {'primary': 12, 'robustness': 165}, 'encoder_or_Qwen_forwards': 0,
               'noise_summary': 'Each draw scored independently, then metrics averaged; no probability averaging or TTA',
               'inference_optimizer_steps': 0, 'new_independent_games': 0,
               'primary_unique_scenes': 178, 'secondary_unique_scenes': 83, 'secondary_new_possessions': 0,
               'limitation': 'No significance claim. Variants are paired observations, not independent samples.'}
    amendment = suite / 'recovery/permutation_check_amendment.json'
    if amendment.exists():
        verify_hashes(root, read(amendment)['preserved_artifacts'])
        receipt['recovery_amendment'] = {'path': str(amendment.relative_to(root)),
                                         'sha256': file_hash(amendment), 'completed_A_and_alignment_preserved': True}
    verify_preparation(root)
    verify_selections(root)
    check_deadline(root)
    write(output / 'completion_verification.json', receipt)
    write(suite / 'complete.json', {'status': 'complete', 'audit': str((output / 'completion_verification.json').relative_to(root)),
          'audit_sha256': file_hash(output / 'completion_verification.json'), 'further_experiments': 'stop; consolidate and write regardless of outcome'})
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    print(report(Path(__file__).resolve().parents[2], args.audit))
