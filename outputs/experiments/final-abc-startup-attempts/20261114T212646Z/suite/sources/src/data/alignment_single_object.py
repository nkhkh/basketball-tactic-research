"""Select balanced one-player x-direction questions from existing histories."""
from collections import defaultdict, Counter
from copy import deepcopy
from src.data.alignment_balanced import balanced_records, question_specs, measured_fact


def single_object_records(histories, partition, per_answer, seed=42, axis='x_direction'):
    if axis not in ('x_direction', 'y_direction'):
        raise ValueError('Only individual x/y direction is supported')
    specs=[s for s in question_specs() if s['kind']==axis and s['objects'][0]<10]
    rows=balanced_records(histories,partition,per_answer,seed,specs=specs)
    groups=defaultdict(lambda:defaultdict(list))
    for i,row in enumerate(rows):
        groups[row['key']][row['target']].append(i)
    for row in rows:
        options=row['options']; buckets=groups[row['key']]
        rank=buckets[row['target']].index(row['scene_index'])
        donor_label=options[(options.index(row['target'])+1)%3]
        row['swap_index']=buckets[donor_label][rank]
    if len({r['swap_index'] for r in rows})!=len(rows):
        raise AssertionError('Contrasting swaps must be one-to-one')
    return rows


def joint_axis_records(histories, partition, x_rows, per_answer, seed=42):
    """Replay exact saved x records; add distinct balanced y histories."""
    x_rows=deepcopy(x_rows)
    if len(x_rows)!=30*per_answer or any(r['kind']!='x_direction' or r['partition']!=partition for r in x_rows):
        raise ValueError('Saved x selection must have the expected partition/size')
    used={r['sample_id'] for r in x_rows}
    if len(used)!=len(x_rows) or any(r['scene_index']!=i for i,r in enumerate(x_rows)):
        raise ValueError('Saved x records are duplicated or reordered')
    counts=Counter((r['key'],r['target']) for r in x_rows)
    if len(counts)!=30 or set(counts.values())!={per_answer}:
        raise ValueError('Saved x question/answer balance changed')
    known={r['sample_id']:r for r in histories if r['partition']==partition}
    for row in x_rows:
        if row['sample_id'] not in known or row['input_xy']!=known[row['sample_id']]['input_xy'] or measured_fact(row['input_xy'],row)[0]!=row['target']:
            raise ValueError('Saved x history or answer differs from source')
    y_rows=single_object_records([r for r in histories if r['sample_id'] not in used],partition,per_answer,seed,axis='y_direction')
    offset=len(x_rows)
    for row in y_rows:
        row['scene_index']+=offset
        row['swap_index']+=offset
    return x_rows+y_rows
