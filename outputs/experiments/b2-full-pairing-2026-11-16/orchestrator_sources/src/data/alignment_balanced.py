"""Balanced, same-question contrasting facts derived only from observed histories."""
import hashlib
import math

from src.data.alignment_text import NAMES


def question_specs():
    specs = []
    for slot, name in enumerate(NAMES):
        specs.append({'key': f'x:{name}', 'kind': 'x_direction', 'objects': [slot],
                      'question': f'Compare {name}\'s final and initial x positions in this observed window. Attack is toward negative x. Answer only toward, away, or unchanged: toward means net x decreases by more than 1 foot; away means it increases by more than 1 foot; unchanged means the absolute net x change is at most 0.5 feet.',
                      'options': ['toward', 'away', 'unchanged']})
        specs.append({'key': f'y:{name}', 'kind': 'y_direction', 'objects': [slot],
                      'question': f'Compare {name}\'s final and initial y positions in this observed window. Answer only negative, positive, or unchanged: negative means net y decreases by more than 1 foot; positive means it increases by more than 1 foot; unchanged means the absolute net y change is at most 0.5 feet.',
                      'options': ['negative', 'positive', 'unchanged']})
    for a, b in [(i, 5+i) for i in range(5)] + [(i, 10) for i in range(5)]:
        specs.append({'key': f'pair:{NAMES[a]}:{NAMES[b]}', 'kind': 'separation', 'objects': [a,b],
                      'question': f'Compare the planar distance between {NAMES[a]} and {NAMES[b]} at the end versus the start of this observed window. Answer only closer, farther, or unchanged: closer means a decrease of more than 1 foot; farther means an increase of more than 1 foot; unchanged means the absolute change is at most 0.5 feet.',
                      'options': ['closer', 'farther', 'unchanged']})
    return specs


def measured_fact(xy, spec, tolerance=.5, margin=1.):
    """Return a label and evidence; exclude ambiguous .5–1 ft boundary band."""
    if spec['kind'] in ('x_direction', 'y_direction'):
        slot = spec['objects'][0]
        axis = 0 if spec['kind'] == 'x_direction' else 1
        start, end = xy[0][slot][axis], xy[-1][slot][axis]
    else:
        a,b = spec['objects']
        start, end = math.dist(xy[0][a], xy[0][b]), math.dist(xy[-1][a], xy[-1][b])
    delta = end-start
    if not math.isfinite(delta):
        raise ValueError('Nonfinite measured fact')
    label = spec['options'][2] if abs(delta) <= tolerance else spec['options'][0] if delta < -margin else spec['options'][1] if delta > margin else None
    return label, {'start': start, 'end': end, 'change_feet': delta}


def balanced_records(histories, partition, per_answer, seed=42, specs=None):
    """Balance every question; use each history once, spread selections over games."""
    if partition not in ('Training', 'Validation'):
        raise ValueError('Testing is excluded')
    histories = [r for r in histories if r['partition'] == partition]
    records, used = [], set()
    games = sorted({r['game_id'] for r in histories})
    for group, spec in enumerate(question_specs() if specs is None else specs):
        buckets = {label: {game: [] for game in games} for label in spec['options']}
        for row in histories:
            label, evidence = measured_fact(row['input_xy'], spec)
            if label is not None:
                rank = hashlib.sha256(f"{seed}:{spec['key']}:{row['sample_id']}".encode()).hexdigest()
                buckets[label][row['game_id']].append((rank,row,evidence))
        for label in spec['options']:
            for game in games:
                buckets[label][game].sort(key=lambda item:item[0])
        for repeat in range(per_answer):
            for label_index, label in enumerate(spec['options']):
                start_game = (group+repeat+label_index) % len(games)
                chosen = None
                for offset in range(len(games)):
                    game = games[(start_game+offset)%len(games)]
                    pool = buckets[label][game]
                    while pool and pool[0][1]['sample_id'] in used:
                        pool.pop(0)
                    if pool:
                        _,row,evidence = pool.pop(0)
                        chosen = {**spec, 'target': label, 'evidence': evidence,
                                  'sample_id': row['sample_id'], 'game_id': row['game_id'],
                                  'partition': partition, 'source': row['source'],
                                  'input_xy': row['input_xy']}
                        used.add(row['sample_id'])
                        records.append(chosen)
                        break
                if chosen is None:
                    raise ValueError(f'Insufficient distinct {partition} histories for {spec["key"]}/{label}')
    for i,row in enumerate(records):
        row['scene_index'] = i
        # Same question, different known answer: direct content sensitivity control.
        row['swap_index'] = next(j for j,other in enumerate(records) if other['key'] == row['key'] and other['target'] == row['options'][(row['options'].index(row['target'])+1)%3])
    return records
