"""Prespecified secondary selection and paired raw-coordinate perturbations."""
import gzip
import hashlib
import json
from pathlib import Path

import torch
from src.data.activity import select_events
from src.data.movement_pairs import file_hash
from src.data.temporal_team import UNION


def overlap(first, second):
    return (first['game_id'] == second['game_id'] and first['period'] == second['period']
            and max(first['start_frame'], second['start_frame']) <= min(first['end_frame'], second['end_frame']))


def secondary_events(manifest):
    primary, _ = select_events(manifest, 'Testing')
    primary_ids = {row['window_id'] for row in primary}
    candidates = [row for row in manifest['windows'] if row['partition'] == 'Testing'
                  and row['kind'] in ('picks', 'handoffs') and not row['combined']
                  and not row['other_target_center_in_window'] and row['window_id'] not in primary_ids]
    selected = []
    for row in sorted(candidates, key=lambda row: (row['game_id'], row['start_frame'], row['event_id'])):
        if not any(overlap(row, previous) for previous in primary + selected):
            selected.append(row)
    return primary, selected


def load_raw(root, manifest, rows):
    root = Path(root)
    wanted = {row['window_id'] for row in rows}
    records, hashes = {}, {}
    for game in sorted({row['game_id'] for row in rows}):
        if manifest['assignments'][game] != 'Testing':
            raise ValueError('Evaluation source is not a Testing game')
        path = root / 'data/processed/two_second_v1' / (game + '.jsonl.gz')
        hashes[str(path.relative_to(root))] = file_hash(path)
        with gzip.open(path, 'rt') as stream:
            for line in stream:
                record = json.loads(line)
                if record['window_id'] in wanted:
                    if record['window_id'] in records:
                        raise ValueError('Duplicate window ID')
                    records[record['window_id']] = record
    if set(records) != wanted:
        raise ValueError('Missing prepared histories')
    arrays = []
    for row in rows:
        record = records[row['window_id']]
        xy = torch.tensor(record['xy'], dtype=torch.float32)
        if xy.shape != (51, 11, 2) or not torch.isfinite(xy).all() or not (xy[:, :10, 0] < 0).all():
            raise ValueError('Invalid complete canonical half-court window')
        if len(record['player_ids']) != 10 or len(set(record['player_ids'])) != 10:
            raise ValueError('Invalid player slots')
        arrays.append(xy)
    return torch.stack(arrays), hashes


def conditions():
    return [{'name': 'original', 'kind': 'original'},
            {'name': 'mirror', 'kind': 'mirror'},
            {'name': 'phase1', 'kind': 'phase', 'shift': 1},
            {'name': 'phase2', 'kind': 'phase', 'shift': 2}] + [
                {'name': f'offset{sigma:g}_draw{draw}', 'kind': 'offset', 'sigma': sigma, 'draw': draw}
                for sigma in (.25, 1.) for draw in range(3)]


def object_offsets(scene_id, draw, seed=20261114):
    payload = f'final-abc-v1:{seed}:{scene_id}:{draw}'.encode()
    generator = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big') % (2**63 - 1))
    return torch.randn((11, 2), generator=generator, dtype=torch.float32)


def transform(raw, scene_id, condition, seed=20261114):
    if raw.shape != (51, 11, 2):
        raise ValueError('Expected complete raw 51-frame history')
    kind = condition['kind']
    if kind not in ('original', 'mirror', 'phase', 'offset'):
        raise ValueError(kind)
    result = raw.clone()
    shift = 0
    if kind == 'mirror':
        result[..., 1].neg_()
    elif kind == 'phase':
        shift = condition['shift']
        if shift not in (1, 2):
            raise ValueError('Only in-window +1/+2 raw-frame shifts are allowed')
    elif kind == 'offset':
        if condition['sigma'] not in (.25, 1.) or condition['draw'] not in (0, 1, 2):
            raise ValueError('Unregistered perturbation')
        result += condition['sigma'] * object_offsets(scene_id, condition['draw'], seed)[None]
    return result[torch.tensor(UNION) + shift]


def transform_diagnostics(raw, transformed_observed, condition):
    shift = condition.get('shift', 0)
    original = raw[torch.tensor(UNION) + shift]
    displacement = (transformed_observed - original).norm(dim=-1)
    return {'maximum_displacement_feet': float(displacement.max()),
            'mean_displacement_feet': float(displacement.mean()),
            'player_nonnegative_x_samples': int((transformed_observed[:, :10, 0] >= 0).sum()),
            'all_object_outside_court_samples': int(((transformed_observed[..., 0].abs() > 45.932)
                | (transformed_observed[..., 1].abs() > 24.606)).sum()),
            'perturbation_kind': condition['kind'], 'no_clipping_or_rejection': True}
