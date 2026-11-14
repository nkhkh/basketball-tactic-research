"""Exact V1 replay plus audited Ball candidates; no Testing or future targets."""
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
import json
from src.data.alignment_balanced import measured_fact
from src.data.alignment_text import NAMES


def extension_records(root, stage):
    if stage not in (1, 2):
        raise ValueError('Expected stage 1 or 2')
    old = json.loads((root/'outputs/alignment/alignment-v1-relationships-2026-10-25/selection.json').read_text())['records']
    with gzip.open(root/'outputs/alignment/ball-v2-plan-2026-10-27/candidate_selection.json.gz', 'rt') as stream:
        candidates = json.load(stream)['records']
    result = {}
    for partition in ('Training', 'Validation'):
        rows = deepcopy(old[partition])
        for candidate in candidates[partition]:
            family = candidate['family']
            if family != 'ball_direction' and not (stage == 2 and family == 'distance_change'):
                continue
            r = deepcopy(candidate)
            if family == 'ball_direction':
                axis = 'xy'[r['axis']]
                r['kind'] = 'ball_movement'
                r['key'] = f'ball:{axis}'
                r['question'] = (f"Compare Ball's final and initial {axis} coordinates in this observed window. "
                    f'Answer only negative, positive, or unchanged: negative means net {axis} decreases by more than 1 foot; '
                    f'positive means it increases by more than 1 foot; unchanged means the absolute net {axis} change is at most 0.5 feet.')
            else:
                name = NAMES[r['objects'][0]]
                r['kind'] = 'player_ball'
                r['key'] = f'player_ball:{name}'
                r['question'] = (f'Compare the planar distance between {name} and Ball at the end versus the start of this observed window. '
                    'Answer only closer, farther, or unchanged: closer means a decrease of more than 1 foot; '
                    'farther means an increase of more than 1 foot; unchanged means the absolute change is at most 0.5 feet.')
            r['scene_index'] = len(rows)
            rows.append(r)
        groups = defaultdict(lambda: defaultdict(list))
        for i in range(len(old[partition]), len(rows)):
            r = rows[i]
            groups[r['key']][r['target']].append(i)
        for i in range(len(old[partition]), len(rows)):
            r = rows[i]
            rank = groups[r['key']][r['target']].index(i)
            label = r['options'][(r['options'].index(r['target'])+1) % 3]
            r['swap_index'] = groups[r['key']][label][rank]
        assert rows[:len(old[partition])] == old[partition]
        validate_records(rows, partition, stage)
        result[partition] = rows
    assert not {r['game_id'] for r in result['Training']} & {r['game_id'] for r in result['Validation']}
    return result


def target_fact(row, xy=None):
    xy = row['input_xy'] if xy is None else xy
    spec = row
    if row['kind'] == 'ball_movement':
        spec = {**row, 'kind': ('x_direction' if row['axis'] == 0 else 'y_direction')}
    return measured_fact(xy, spec)[0]


def validate_records(rows, partition, stage):
    n = 600 if partition == 'Training' else 150
    kinds = {'x_direction', 'y_direction', 'separation', 'ball_movement'}
    if stage == 2:
        kinds.add('player_ball')
    assert Counter(r['kind'] for r in rows) == Counter({k:n for k in kinds})
    assert len({r['sample_id'] for r in rows}) == len(rows)
    assert sorted(r['swap_index'] for r in rows) == list(range(len(rows)))
    for i, r in enumerate(rows):
        assert r['partition'] == partition and r['scene_index'] == i
        assert len(r['input_xy']) == 10 and target_fact(r) == r['target']
        donor = rows[r['swap_index']]
        assert donor['key'] == r['key'] and donor['question'] == r['question'] and donor['target'] != r['target']
    for key in {r['key'] for r in rows}:
        counts = Counter(r['target'] for r in rows if r['key'] == key)
        assert len(counts) == 3 and len(set(counts.values())) == 1
