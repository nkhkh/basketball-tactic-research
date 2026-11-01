"""Full observed-window QA inventory plus a nested 3000/750 comparison subset.

Preparation only: original frozen encoder CPU forwards, no projector/LLM/optimizer.
The smaller initial preparation and its reserved reader cases remain unchanged.
"""
from collections import Counter
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import shutil

import torch

from src.data.movement_pairs import file_hash
from src.data.temporal_team import (FAMILIES, choose, extract_sources, make_qa,
                                    pool_context, temporal_windows, write)
from src.models.frozen_encoder import load_frozen_encoder

CONFIG = 'configs/alignment_v2_temporal_team_inventory.json'


def budget_subset(candidates, prior, reserved, total):
    """Extend the initial draft, evenly over modules/families, with new histories."""
    if total % 3:
        raise ValueError('Budget must divide across three modules')
    used = set(reserved)|{q['scene_id'] for q in prior}
    rows = list(prior)
    for module, families in FAMILIES.items():
        per_family, extra = divmod(total//3, len(families))
        for i,family in enumerate(families):
            existing = [q for q in prior if q['family']==family]
            count = per_family+(i<extra)-len(existing)
            if count < 0:
                raise ValueError('Requested subset is smaller than the retained draft')
            values = [q for q in candidates if q['family']==family]
            rows.extend(choose(values,count,used,'inventory-budget42'+module+family))
    assert len(rows)==total and len({q['scene_id'] for q in rows})==total
    return sorted(rows,key=lambda q:(q['module'],q['family'],q['qa_id']))


def dump_rows(path, rows):
    with gzip.open(path,'wt') as f:
        for q in rows:f.write(json.dumps(q,allow_nan=False,separators=(',',':'))+'\n')


def run(root):
    root=Path(root); plan=json.loads((root/CONFIG).read_text())
    cfg=json.loads((root/plan['preparation_config']).read_text())
    prior=root/'outputs/alignment'/plan['prior_preparation']
    out=root/'outputs/alignment'/plan['name']; saved=root/'outputs/checkpoints/alignment'/plan['name']
    if out.exists() or saved.exists():raise FileExistsError('Preserve existing inventory; version changes explicitly')
    assert plan['partitions']==cfg['partitions']==['Training','Validation']
    old_receipt=json.loads((prior/'receipt.json').read_text())
    for p,h in json.loads((prior/'source_hashes.json').read_text()).items():assert file_hash(root/p)==h,p
    assert file_hash(root/old_receipt['feature_cache'])==old_receipt['feature_cache_sha256']
    probes=json.loads((prior/'reader_cases.json').read_text())['cases']
    reserved={q['scene_id'] for q in probes};assert len(reserved)==108
    scenes,hashes=extract_sources(root,cfg)
    source_counts=Counter(s['partition'] for s in scenes)
    by_id={s['scene_id']:s for s in scenes if s['scene_id'] not in reserved}
    assert reserved.issubset({s['scene_id'] for s in scenes})
    rows={p:[] for p in plan['partitions']}
    for i,scene in enumerate(by_id.values()):
        for module,families in FAMILIES.items():
            for family in families:
                q=make_qa(scene,family,cfg)
                if q is not None:
                    rows[scene['partition']].append({**q,'module':module,
                        'qa_id':f'{q["scene_id"]}:{module}:{family}'})
        if (i+1)%1000==0:print('TEAM_INVENTORY_QA_SCENES',i+1,flush=True)
    subsets={};inventories=[]
    for part,values in rows.items():
        values.sort(key=lambda q:(q['module'],q['family'],q['qa_id']))
        old=[json.loads(line) for line in (prior/f'qa.{part}.jsonl').read_text().splitlines()]
        full_map={q['qa_id']:q for q in values}
        assert all(full_map[q['qa_id']]==q for q in old),'Draft changed unexpectedly'
        subsets[part]=budget_subset(values,old,reserved,plan['budget_subset'][part])
        for module,families in FAMILIES.items():
            for family in families:
                full=[q for q in values if q['family']==family]
                subset=[q for q in subsets[part] if q['family']==family]
                inventories.append({'partition':part,'module':module,'family':family,'full_questions':len(full),
                    'budget_questions':len(subset),'full_patterns':dict(Counter(q['pattern'] for q in full)),
                    'budget_patterns':dict(Counter(q['pattern'] for q in subset)),
                    'full_by_game':dict(Counter(q['game_id'] for q in full)),
                    'budget_by_game':dict(Counter(q['game_id'] for q in subset))})
        print('TEAM_INVENTORY_COUNTS',part,len(values),'budget',len(subsets[part]),flush=True)
    used={q['scene_id'] for values in rows.values() for q in values}
    selected=[by_id[i] for i in sorted(used)]
    old_cache=torch.load(root/old_receipt['feature_cache'],map_location='cpu',weights_only=True)
    old_index={sid:i for i,sid in enumerate(old_cache['scene_ids'])}
    contexts=torch.empty(len(selected),3,11,96)
    missing=[]
    for i,scene in enumerate(selected):
        if scene['scene_id'] in old_index:contexts[i]=old_cache['context'][old_index[scene['scene_id']]]
        else:missing.append(i)
    torch.set_num_threads(4)
    encoder=load_frozen_encoder(root/cfg['encoder'])
    assert file_hash(root/cfg['encoder'])==cfg['encoder_sha256']
    before={k:v.clone() for k,v in encoder.state_dict().items()}
    for start in range(0,len(missing),32):
        indices=missing[start:start+32]
        inputs=temporal_windows(torch.tensor([selected[i]['observed_xy'] for i in indices],dtype=torch.float32))
        context=encoder(inputs.reshape(-1,10,11,2))['context'].reshape(-1,3,11,96)
        contexts[indices]=context
    groups=pool_context(contexts)
    assert torch.isfinite(contexts).all() and torch.isfinite(groups).all()
    assert all(torch.equal(v,before[k]) for k,v in encoder.state_dict().items())
    assert all(not p.requires_grad and p.grad is None for p in encoder.parameters())
    assert file_hash(root/cfg['encoder'])==cfg['encoder_sha256']
    out.mkdir(parents=True);saved.mkdir(parents=True)
    for part in rows:
        dump_rows(out/f'full.{part}.jsonl.gz',rows[part])
        dump_rows(out/f'budget3000.{part}.jsonl.gz',subsets[part])
    dump_rows(out/'scenes.jsonl.gz',selected)
    torch.save({'scene_ids':[s['scene_id'] for s in selected],'context':contexts,'group':groups,
                'temporal_tokens':groups.reshape(-1,9,96),'collapsed_control':groups.mean(1),
                'encoder_sha256':cfg['encoder_sha256'],'preparation_config':cfg},saved/'features.pt')
    write(out/'inventory.json',inventories)
    write(out/'reader_reservation.json',{'prior_preparation':str(prior.relative_to(root)),
        'reader_cases_sha256':file_hash(prior/'reader_cases.json'),'scene_ids':sorted(reserved),
        'all_excluded_from_full_and_budget_training':True,'screen_and_confirmation_not_run':True})
    for p in [root/CONFIG,root/plan['preparation_config'],Path(__file__),root/'src/data/temporal_team.py',
              root/'src/models/frozen_encoder.py',root/'src/models/movement.py',root/cfg['encoder'],
              prior/'reader_cases.json',prior/'qa.Training.jsonl',prior/'qa.Validation.jsonl']:
        hashes[str(p.relative_to(root))]=file_hash(p)
    write(out/'source_hashes.json',hashes)
    receipt={'status':'INVENTORY_PREPARED_NOT_TRAINED','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'source_candidates':dict(source_counts),'reader_reserved_training_histories':len(reserved),
        'full':{p:{'questions':len(q),'unique_histories':len({r['scene_id'] for r in q}),
                   'modules':dict(Counter(r['module'] for r in q))} for p,q in rows.items()},
        'budget3000':{p:{'questions':len(q),'unique_histories':len({r['scene_id'] for r in q}),
                         'modules':dict(Counter(r['module'] for r in q))} for p,q in subsets.items()},
        'initial_draft_retained_exactly':True,'budget_subset_of_full':True,
        'scene_count_cached':len(selected),'cached_contexts_reused':len(selected)-len(missing),
        'new_frozen_encoder_cpu_contexts':len(missing),'pooling_scaling_applied':False,
        'feature_cache':str((saved/'features.pt').relative_to(root)),
        'feature_cache_sha256':file_hash(saved/'features.pt'),'encoder_preserved':True,
        'testing_opened':False,'llm_forwards':0,'optimizer_steps':0,
        'wording_finalized':False,'training_schedule_locked':False,
        'comparison_limits':plan['comparison_limits']}
    write(out/'receipt.json',receipt)
    for p in [root/CONFIG,Path(__file__)]:
        dest=out/'sources'/p.relative_to(root);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
