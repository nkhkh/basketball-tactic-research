import json
import torch
import unittest,tempfile
from src.training.alignment_expanded5400 import new_order,load_data
from src.training.expanded_deadline import check_deadline,DEADLINE
from pathlib import Path

def test_expanded_balanced_unique_order():
    rows=[{'module':m} for m in ['G1','G2','G3'] for _ in range(1800)]
    a=new_order(rows,1)
    assert sorted(a)==list(range(5400)) and a==new_order(rows,1) and a!=new_order(rows,2)
    for start in range(0,5400,6):assert sorted(rows[i]['module'] for i in a[start:start+6])==['G1','G1','G2','G2','G3','G3']

def test_deadline_persists():
    tmp_path=Path(tempfile.mkdtemp())
    p=tmp_path/DEADLINE;p.parent.mkdir(parents=True);p.write_text(json.dumps({'stop_work_unix':0}))
    with unittest.TestCase().assertRaises(KeyboardInterrupt):check_deadline(tmp_path)
    assert json.loads(p.read_text())['stop_work_unix']==0

def test_real_data_and_fixed_policy():
    root=Path(__file__).resolve().parents[1];c=json.loads((root/'configs/alignment_expanded5400.json').read_text())
    rows,features,old,manifest=load_data(root,c)
    assert len(rows['Training'])==5400 and len(rows['Validation'])==750 and c['arms']==['B']
    assert not set(r['scene_id'] for r in rows['Training'])&set(r['scene_id'] for r in rows['Validation'])
    assert c['epochs']==4 and c['total_updates']==3600 and c['generation_max_tokens']==256

if __name__=="__main__":
    test_expanded_balanced_unique_order();test_deadline_persists();test_real_data_and_fixed_policy()
    print("EXPANDED5400_3_CPU_CHECKS_PASS")
