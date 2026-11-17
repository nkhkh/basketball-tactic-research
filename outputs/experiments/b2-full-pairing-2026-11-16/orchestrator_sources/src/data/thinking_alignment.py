"""Small balanced replay from the already saved v1 selection; no new sampling audit."""
from collections import defaultdict,Counter
from copy import deepcopy
import hashlib


def select_records(source,partition):
    groups=defaultdict(list)
    for row in source:
        if row['partition']!=partition:
            raise ValueError('Partition mismatch')
        groups[(row['kind'],row['key'],row['target'])].append(row)
    selected=[]
    if partition=='Training':
        # All25 relationship pairs ×3answers ×1history =75.
        selected += [rows[0] for key,rows in sorted(groups.items()) if key[0]=='separation']
        for kind in ('x_direction','y_direction'):
            base=[row for key,rows in sorted(groups.items()) if key[0]==kind for row in rows[:2]]
            assert len(base)==60
            for label in sorted({r['target'] for r in base}):
                third=[rows[2] for key,rows in sorted(groups.items()) if key[0]==kind and key[2]==label]
                third.sort(key=lambda r:hashlib.sha256(('axis-extra:'+r['sample_id']).encode()).hexdigest())
                base+=third[:5]
            selected+=base
        assert Counter(r['kind'] for r in selected)=={'separation':75,'x_direction':75,'y_direction':75}
    elif partition=='Validation':
        pairs={(a,5+a) for a in range(5)}
        selected=[rows[0] for key,rows in sorted(groups.items()) if key[0]!='separation' or tuple(rows[0]['objects']) in pairs]
        assert Counter(r['kind'] for r in selected)=={'separation':15,'x_direction':30,'y_direction':30}
    else:
        raise ValueError('Testing excluded')
    selected=deepcopy(sorted(selected,key=lambda r:(r['kind'],r['key'],r['target'])))
    by_question=defaultdict(dict)
    for i,row in enumerate(selected):
        row['source_scene_index']=row['scene_index'];row['scene_index']=i
        by_question[row['key']][row['target']]=i
    # Only Validation needs a one-to-one contrast; each question has one/class.
    if partition=='Validation':
        for row in selected:
            next_label=row['options'][(row['options'].index(row['target'])+1)%3]
            row['swap_index']=by_question[row['key']][next_label]
        assert len({r['swap_index'] for r in selected})==len(selected)
    assert len({r['sample_id'] for r in selected})==len(selected)
    return selected
