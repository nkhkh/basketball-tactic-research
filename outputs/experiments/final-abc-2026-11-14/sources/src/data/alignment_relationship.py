"""Replay saved directions and add balanced attacker–defender separation facts."""
from collections import Counter, defaultdict
from copy import deepcopy

from src.data.alignment_balanced import balanced_records, measured_fact
from src.data.alignment_text import NAMES


def relationship_specs():
    return [{'key':f'pair:{NAMES[a]}:{NAMES[d]}','kind':'separation','objects':[a,d],
             'question':f'Compare the planar distance between {NAMES[a]} and {NAMES[d]} at the end versus the start of this observed window. Answer only closer, farther, or unchanged: closer means a decrease of more than 1 foot; farther means an increase of more than 1 foot; unchanged means the absolute change is at most 0.5 feet.',
             'options':['closer','farther','unchanged']}
            for a in range(5) for d in range(5,10)]


def alignment_v1_records(histories,partition,source_rows,per_answer,seed=42):
    if partition not in ('Training','Validation'):
        raise ValueError('Testing is excluded')
    replay=deepcopy(source_rows)
    kinds=Counter(r['kind'] for r in replay)
    if set(kinds)!= {'x_direction','y_direction'} or len(set(kinds.values()))!=1:
        raise ValueError('Source must contain equal x/y collections')
    known={r['sample_id']:r for r in histories if r['partition']==partition}
    used={r['sample_id'] for r in replay}
    if len(used)!=len(replay):
        raise ValueError('Repeated replay history')
    for i,r in enumerate(replay):
        if r['scene_index']!=i or r['partition']!=partition or r['sample_id'] not in known or r['input_xy']!=known[r['sample_id']]['input_xy'] or measured_fact(r['input_xy'],r)[0]!=r['target']:
            raise ValueError('Source direction record changed')
        donor=replay[r['swap_index']]
        if donor['question']!=r['question'] or donor['target']==r['target']:
            raise ValueError('Replay donor changed')
    additions=balanced_records([r for r in histories if r['sample_id'] not in used],partition,per_answer,seed,specs=relationship_specs())
    groups=defaultdict(lambda:defaultdict(list))
    for i,r in enumerate(additions):
        groups[r['key']][r['target']].append(i)
    offset=len(replay)
    for r in additions:
        bucket=groups[r['key']]
        rank=bucket[r['target']].index(r['scene_index'])
        donor_label=r['options'][(r['options'].index(r['target'])+1)%3]
        r['swap_index']=offset+bucket[donor_label][rank]
        r['scene_index']+=offset
    result=replay+additions
    if len(additions)!=kinds['x_direction'] or len({r['swap_index'] for r in result})!=len(result):
        raise ValueError('Task counts or one-to-one donors are inconsistent')
    return result
