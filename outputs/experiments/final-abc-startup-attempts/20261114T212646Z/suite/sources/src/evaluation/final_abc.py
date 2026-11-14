"""Explicit frozen primary/secondary/robustness inference, after all A/B locks."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from src.data.activity import load_partition
from src.data.final_abc_evaluation import secondary_events, load_raw, conditions, transform, transform_diagnostics
from src.data.movement_pairs import file_hash
from src.evaluation.embedding_probe import score
from src.models.activity_finetuning import load_trainable_encoder
from src.models.activity_final_abc import features, head_for
from src.models.temporal_team_language import TemporalTeamProjector
from src.training.activity_temporal_team_finetuning import atomic_save, cpu_state
from src.training.final_abc_common import (config, locations, read, write, write_once, reference,
    verify_preparation, verify_hashes, process_lock, check_deadline)


def lock_selections(root):
    verify_preparation(root)
    _, output, _ = locations(root)
    entries = []
    for spec in read(output / 'schedule.json'):
        ref = reference(root, spec['method'], spec['seed'], spec['fraction'])
        result = read(ref['output'] / 'results.json')
        assert result['status'] == 'complete' and result['fit_spec'] == spec
        assert file_hash(Path(root) / result['best_checkpoint']) == result['best_checkpoint_sha256']
        assert file_hash(Path(root) / result['evaluation']) == result['evaluation_sha256']
        entries.append({'fit_id': spec['fit_id'], 'checkpoint': result['best_checkpoint'],
                        'checkpoint_sha256': result['best_checkpoint_sha256'],
                        'result': str((ref['output'] / 'results.json').relative_to(root)),
                        'result_sha256': file_hash(ref['output'] / 'results.json'),
                        'evaluation': result['evaluation'], 'evaluation_sha256': result['evaluation_sha256']})
    assert len(entries) == 12 and len({entry['fit_id'] for entry in entries}) == 12
    lock = {'status': 'ALL_TWELVE_VALIDATION_SELECTIONS_LOCKED_BEFORE_TESTING', 'fits': entries}
    write_once(output / 'testing_lock.json', lock)
    return lock


def verify_selections(root):
    _, output, _ = locations(root)
    lock = read(output / 'testing_lock.json')
    assert len(lock['fits']) == 12
    for entry in lock['fits']:
        for key in ('checkpoint', 'result', 'evaluation'):
            assert file_hash(Path(root) / entry[key]) == entry[key + '_sha256']
    return lock


def metrics(labels, predictions, rows):
    result = score(labels, predictions)
    result['by_game'] = {game: score(labels[mask], predictions[mask])
                         for game in sorted({row['game_id'] for row in rows})
                         for mask in [torch.tensor([row['game_id'] == game for row in rows])]}
    return result


def verify_original_replay(current, historical, tolerance=2e-3):
    assert [row['window_id'] for row in current['rows']] == [row['window_id'] for row in historical['rows']]
    assert torch.equal(current['labels'], historical['labels'])
    for key in ('features', 'logits'):
        torch.testing.assert_close(current[key], historical[key], atol=tolerance, rtol=tolerance)
    different = current['predictions'] != historical['predictions']
    margin = historical['logits'].diff(dim=1).abs().flatten()
    if different.any():
        raise RuntimeError(f'Original prediction replay differs on {int(different.sum())} scenes; '
                           f'minimum old margin {float(margin[different].min())}; investigate, do not continue')
    return {'status': 'passed', 'atol': tolerance, 'rtol': tolerance,
            'maximum_logit_delta': float((current['logits'] - historical['logits']).abs().max())}


def evaluate(root, phase, execute=False):
    if phase not in ('primary', 'robustness'):
        raise ValueError(phase)
    if not execute:
        return {'mode': 'describe_only', 'phase': phase, 'optimizer_steps': 0}
    root = Path(root)
    _, output, saved = locations(root)
    with process_lock(output):
        return _evaluate(root, phase, output, saved)


def _evaluate(root, phase, output, saved):
    cfg = config(root)
    verify_preparation(root)
    verify_selections(root)
    check_deadline(root)
    if phase == 'robustness':
        assert (output / 'primary_complete.json').exists(), 'Primary comparison must finish before C'
        verify_hashes(root, read(output / 'primary_complete.json')['artifacts'])
    manifest = read(root / 'data/processed/two_second_v1/manifest.json')
    assert file_hash(root / 'data/processed/two_second_v1/manifest.json') == cfg['manifest_sha256']
    interface = {**read(root / 'configs/activity_v1.json'),
                 **read(root / 'configs/activity_temporal_team_finetuning.json')['temporal_interface']}
    assert interface['classes'] == ['picks', 'handoffs']
    primary, secondary = secondary_events(manifest)
    if len(primary) != 178 or len(secondary) != 83:
        raise RuntimeError('Prespecified primary/secondary count changed')
    ids = [row['window_id'] for row in secondary]
    assert hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest() == cfg['secondary_id_sha256']
    assert sum(row['kind'] == 'handoffs' for row in primary) == 23
    assert sum(row['kind'] == 'handoffs' for row in secondary) == 18
    assert not ({row['possession_id'] for row in secondary} - {row['possession_id'] for row in primary})
    observed_offsets = list(range(0, 49, 3))
    raw_primary, raw_hashes = load_raw(root, manifest, primary)
    if phase == 'robustness':
        raw_secondary, secondary_hashes = load_raw(root, manifest, secondary)
        raw_hashes.update(secondary_hashes)
    plans = (read(output / 'schedule.json') if phase == 'primary' else
             [{'method': method, 'seed': seed, 'fraction': 1.}
              for method in cfg['c_methods'] for seed in cfg['seeds']])
    phase_output = output / phase
    phase_saved = saved / phase
    write_once(phase_output / 'panel.json', {'primary': primary, 'secondary': secondary if phase == 'robustness' else [],
               'raw_hashes': raw_hashes, 'conditions': cfg['conditions'] if phase == 'robustness' else [conditions()[0]],
               'noise_seed': cfg['noise_seed'], 'selection_lock_sha256': file_hash(output / 'testing_lock.json')})
    assert cfg['conditions'] == conditions()
    tokenizer = llm = None
    versions = []
    artifacts = {}
    torch.set_num_threads(2)
    for spec in plans:
        check_deadline(root)
        method, seed = spec['method'], spec['seed']
        ref = reference(root, method, seed, spec['fraction'])
        result = read(ref['output'] / 'results.json')
        checkpoint_path = root / result['best_checkpoint']
        assert file_hash(checkpoint_path) == result['best_checkpoint_sha256']
        state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        device = 'cpu' if method == 'nets' else 'mps'
        if device == 'mps' and not torch.backends.mps.is_available():
            raise RuntimeError('Pinned MPS evaluation required')
        encoder = load_trainable_encoder(root / cfg['encoder_path'], device)
        encoder.load_state_dict(state['encoder_state'])
        head = head_for(method, seed).to(device)
        head.load_state_dict(state['head_state'])
        projector = None
        if method != 'nets':
            projector = TemporalTeamProjector(2048, input_dim=96, hidden_dim=512).to(device)
            projector.load_state_dict(state['projector_state'])
        if 'qwen' in method and method != 'ordered_noqwen' and llm is None:
            from src.models.language_v2 import load_frozen_v2_language
            tokenizer, llm, language = load_frozen_v2_language(root, 'mps')
            assert language['revision'] == '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
            versions = [parameter._version for parameter in llm.parameters()]
        modules = {'encoder': encoder, 'head': head}
        if projector is not None:
            modules['projector'] = projector
        for module in modules.values():
            module.requires_grad_(False).eval()
        mean, std = state['mean'].to(device), state['std'].to(device)
        cases = [('original', conditions()[0], primary, raw_primary)]
        if phase == 'robustness':
            cases = [(condition['name'], condition, primary, raw_primary) for condition in conditions()]
            cases.append(('secondary83', conditions()[0], secondary, raw_secondary))
        for name, condition, rows, raw in cases:
            record_path = phase_output / ref['fit_id'] / (name + '.json')
            tensor_path = phase_saved / ref['fit_id'] / (name + '.pt')
            if record_path.exists():
                record = read(record_path)
                assert file_hash(tensor_path) == record['tensor_sha256']
                assert record['checkpoint_sha256'] == result['best_checkpoint_sha256']
                artifacts[str(record_path.relative_to(root))] = file_hash(record_path)
                artifacts[str(tensor_path.relative_to(root))] = file_hash(tensor_path)
                continue
            observed = torch.stack([transform(xy, row['window_id'], condition, cfg['noise_seed'])
                                    for row, xy in zip(rows, raw)])
            if name == 'original':
                torch.testing.assert_close(observed, raw[:, observed_offsets], atol=0, rtol=0)
            diagnostics = [transform_diagnostics(xy, xy_observed, condition)
                           for xy, xy_observed in zip(raw, observed)]
            vectors, logits = [], []
            with torch.no_grad():
                for batch in observed.split(8):
                    check_deadline(root)
                    vector = features(method, encoder, projector, llm, tokenizer, batch.to(device), interface)
                    value = head((vector - mean) / std)
                    if not torch.isfinite(value).all() or not torch.isfinite(vector).all():
                        raise RuntimeError('Nonfinite frozen evaluation')
                    vectors.append(vector.cpu())
                    logits.append(value.cpu())
            vectors, logits = torch.cat(vectors), torch.cat(logits)
            labels = torch.tensor([interface['classes'].index(row['kind']) for row in rows])
            predictions = logits.argmax(1)
            bundle = {'features': vectors, 'logits': logits, 'labels': labels, 'predictions': predictions,
                      'rows': rows, 'mean': state['mean'], 'std': state['std'], 'head_state': state['head_state'],
                      'method': method, 'seed': seed, 'fraction': spec['fraction'], 'condition': condition,
                      'checkpoint': result['best_checkpoint'], 'checkpoint_sha256': result['best_checkpoint_sha256']}
            replay = None
            if name == 'original':
                historical_path = ref['saved'] / 'Testing.pt'
                if method in cfg['methods'] and phase == 'robustness':
                    historical_path = saved / 'primary' / ref['fit_id'] / 'original.pt'
                if historical_path.exists():
                    replay = verify_original_replay(bundle, torch.load(historical_path, map_location='cpu', weights_only=True))
                elif method not in cfg['methods'] or phase == 'robustness':
                    raise FileNotFoundError(f'Original prediction replay required: {historical_path}')
            tensor_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_save(tensor_path, bundle)
            write(record_path, {'status': 'complete', 'method': method, 'seed': seed, 'fraction': spec['fraction'],
                  'name': name, 'condition': condition, 'checkpoint_sha256': result['best_checkpoint_sha256'],
                  'tensor': str(tensor_path.relative_to(root)), 'tensor_sha256': file_hash(tensor_path),
                  'metrics': metrics(labels, predictions, rows), 'diagnostics': diagnostics,
                  'original_replay': replay, 'optimizer_steps': 0})
            artifacts[str(record_path.relative_to(root))] = file_hash(record_path)
            artifacts[str(tensor_path.relative_to(root))] = file_hash(tensor_path)
            print('FINAL_ABC_FROZEN_EVALUATION', phase, ref['fit_id'], name, flush=True)
        for key, module in modules.items():
            assert all(torch.equal(value, state[key + '_state'][name]) for name, value in cpu_state(module).items())
        if llm is not None:
            assert versions == [parameter._version for parameter in llm.parameters()]
            assert not llm.training and all(not parameter.requires_grad and parameter.grad is None for parameter in llm.parameters())
        del encoder, projector, head, modules, state
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    verify_hashes(root, raw_hashes)
    verify_preparation(root)
    verify_selections(root)
    expected = 12 if phase == 'primary' else 165
    assert len(artifacts) == expected * 2
    write(output / (phase + '_complete.json'), {'status': 'complete', 'records': expected,
          'artifacts': artifacts, 'optimizer_steps': 0, 'new_games': 0, 'new_independent_possessions': 0})
    return {'phase': phase, 'records': expected, 'status': 'complete'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['primary', 'robustness'], default='primary')
    parser.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    print(evaluate(Path(__file__).resolve().parents[2], args.phase, args.evaluate))


if __name__ == '__main__':
    main()
