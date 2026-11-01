"""Exact nested V1 QA scopes for the independently initialized V2 MLP."""
from collections import Counter
from src.data.alignment_ball_extension import extension_records

FAMILIES=('x_direction','y_direction','separation','ball_movement','player_ball')


def stage_records(all_records,stage):
    if stage not in range(1,6):raise ValueError('Expected stage1 through5')
    result={}
    for part,rows in all_records.items():
        if part not in ('Training','Validation'):raise ValueError('Testing excluded')
        width=600 if part=='Training' else 150
        selected=rows[:stage*width]
        assert Counter(r['kind'] for r in selected)==Counter({k:width for k in FAMILIES[:stage]})
        assert len({r['sample_id'] for r in selected})==len(selected)
        assert sorted(r['swap_index'] for r in selected)==list(range(len(selected)))
        for i,r in enumerate(selected):
            assert r['scene_index']==i
            donor=selected[r['swap_index']]
            assert donor['question']==r['question'] and donor['target']!=r['target']
        result[part]=selected
    return result


def all_v2_records(root):return extension_records(root,2)
