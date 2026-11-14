"""Shared, non-executing defaults and provenance for the final course study."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import time

from src.data.movement_pairs import file_hash

CONFIG = 'configs/final_abc.json'
STUDY = 'activity-final-abc-2026-11-14'
SUITE = 'final-abc-2026-11-14'
CORRECT = 'activity-three-ball-joint-label-budget-2026-11-01'
NETS = 'activity-nets-language-label-budget-2026-11-01'
COMPONENT = 'activity-qwen-alignment-factorial-2026-11-03'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def write_once(path, value):
    if Path(path).exists():
        if read(path) != json.loads(json.dumps(value)):
            raise RuntimeError(f'Locked content differs: {path}')
    else:
        write(path, value)


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':'), sort_keys=True).encode()).hexdigest()


def config(root):
    return read(Path(root) / CONFIG)


def locations(root):
    root = Path(root)
    return (root / 'outputs/experiments' / SUITE,
            root / 'outputs/classification' / STUDY,
            root / 'outputs/checkpoints/classification' / STUDY)


@contextmanager
def process_lock(directory):
    Path(directory).mkdir(parents=True, exist_ok=True)
    with (Path(directory) / 'process.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(guard, fcntl.LOCK_UN)


def check_deadline(root):
    deadline = locations(root)[0] / 'deadline.json'
    if deadline.exists() and time.time() >= read(deadline)['stop_work_unix']:
        raise KeyboardInterrupt('Shared deadline reached; resume never resets it')


def verify_hashes(root, hashes):
    for path, expected in hashes.items():
        if file_hash(Path(root) / path) != expected:
            raise RuntimeError(f'Provenance changed: {path}')


def schedule(cfg):
    return [{'fit_id': f'{method}-seed{seed}-pct{round(fraction * 100):03d}',
             'method': method, 'subset_key': f'seed{seed}-pct{round(fraction * 100):03d}',
             'seed': seed, 'fraction': fraction,
             'Training_count': 140 if fraction == .25 else 565,
             'Validation_count': 184, 'max_epochs': cfg['max_epochs'],
             'activity_tuned_start': False}
            for method in cfg['methods'] for seed in cfg['seeds'] for fraction in cfg['fractions']]


def reference(root, method, seed, fraction=1.):
    suffix = f'seed{seed}-pct{round(fraction * 100):03d}'
    study, fit_id = {
        'nets': (NETS, f'nets-{suffix}'),
        'aligned_qwen': (CORRECT, f'three-ball-{suffix}'),
        'unaligned_qwen': (COMPONENT, f'unaligned_qwen-{suffix}'),
        'ordered_noqwen': (STUDY, f'ordered_noqwen-{suffix}'),
        'shuffled_qwen': (STUDY, f'shuffled_qwen-{suffix}')
    }[method]
    output = Path(root) / 'outputs/classification' / study / 'fits' / fit_id
    saved = Path(root) / 'outputs/checkpoints/classification' / study / 'fits' / fit_id
    return {'method': method, 'seed': seed, 'fraction': fraction, 'fit_id': fit_id,
            'output': output, 'saved': saved}


def prepare(root):
    """Explicit metadata preparation; no tensor loading, inference or fitting."""
    root = Path(root)
    cfg = config(root)
    suite, output, saved = locations(root)
    subsets = read(root / 'outputs/classification' / CORRECT / 'subsets.json')
    specs = schedule(cfg)
    needed = {spec['subset_key'] for spec in specs}
    chosen = [row for row in subsets if row['key'] in needed]
    assert len(chosen) == 6
    assert all(len(row['indices']) in (140, 565) for row in chosen)
    prep = read(root / 'outputs/classification' / CORRECT / 'preparation.json')
    dependencies = set(cfg['source_files'])
    dependencies.update(path.as_posix() for directory in ('src', 'configs', 'tests')
                        for path in (root / directory).rglob('*')
                        if path.suffix in ('.py', '.json')
                        for path in [path.relative_to(root)])
    dependencies.update([prep['data_cache'], cfg['encoder_path'], cfg['alignment_path'],
                         'data/processed/two_second_v1/manifest.json',
                         f'outputs/classification/{CORRECT}/subsets.json',
                         f'outputs/classification/{CORRECT}/preparation.json'])
    refs = {}
    for method in ('nets', 'aligned_qwen', 'unaligned_qwen'):
        for seed in cfg['seeds']:
            for fraction in cfg['fractions']:
                ref = reference(root, method, seed, fraction)
                result = read(ref['output'] / 'results.json')
                assert file_hash(root / result['best_checkpoint']) == result['best_checkpoint_sha256']
                for path in (ref['output'] / 'results.json', ref['output'] / 'Testing.json',
                             ref['saved'] / 'best.pt', ref['saved'] / 'Testing.pt',
                             ref['saved'] / 'evaluation.pt'):
                    refs[str(path.relative_to(root))] = file_hash(path)
    for path in cfg['raw_testing_paths']:
        dependencies.add(path)
    hashes = {path: file_hash(root / path) for path in sorted(dependencies)}
    assert hashes[cfg['encoder_path']] == cfg['encoder_sha256']
    assert hashes[cfg['alignment_path']] == cfg['alignment_sha256']
    assert hashes[prep['data_cache']] == prep['data_cache_sha256']
    write_once(suite / 'protocol.json', cfg)
    write_once(suite / 'source_hashes.json', hashes)
    for path in hashes:
        if path.startswith(('src/', 'configs/', 'tests/')):
            snapshot = suite / 'sources' / path
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            if snapshot.exists():
                assert file_hash(snapshot) == hashes[path]
            else:
                snapshot.write_bytes((root / path).read_bytes())
    write_once(suite / 'reference_lock.json', refs)
    write_once(output / 'subsets.json', chosen)
    write_once(output / 'schedule.json', specs)
    write_once(output / 'preparation.json', prep)
    write_once(suite / 'panel_lock.json', {'protocol_sha256': file_hash(suite / 'protocol.json'),
               'source_hashes_sha256': file_hash(suite / 'source_hashes.json'),
               'reference_lock_sha256': file_hash(suite / 'reference_lock.json'),
               'schedule_sha256': file_hash(output / 'schedule.json'),
               'subsets_sha256': file_hash(output / 'subsets.json'),
               'Testing_use': 'development-informed; C is paired robustness, not extra independent data'})
    return suite, output, saved


def verify_preparation(root):
    suite, output, _ = locations(root)
    assert read(suite / 'protocol.json') == config(root)
    lock = read(suite / 'panel_lock.json')
    for key, path in [('protocol', suite / 'protocol.json'), ('source_hashes', suite / 'source_hashes.json'),
                      ('reference_lock', suite / 'reference_lock.json'), ('schedule', output / 'schedule.json'),
                      ('subsets', output / 'subsets.json')]:
        assert file_hash(path) == lock[key + '_sha256']
    verify_hashes(root, read(suite / 'source_hashes.json'))
    verify_hashes(root, read(suite / 'reference_lock.json'))
