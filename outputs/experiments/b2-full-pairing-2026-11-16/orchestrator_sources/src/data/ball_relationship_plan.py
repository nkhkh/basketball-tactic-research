"""Prepare auditable candidate QA allocations; no model inference or training."""
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path

from src.evaluation.ball_relationship_text import facts, NAMES, sha


def candidate_specs(partition):
    ball,dist,prox,temp=(100,20,40,50) if partition=='Training' else (25,5,10,12)
    return ([('ball_direction',[10],a,ball) for a in (0,1)]
            +[('distance_change',[i,10],0,dist) for i in range(10)]
            +[('relative_proximity',[i,(i+1)%5],0,prox) for i in range(5)]
            +[('temporal_proximity',[i,i+1],0,temp) for i in range(3)])


def prepare(root):
    source=root/'outputs/alignment/alignment-v1-relationships-2026-10-25/selection.json'
    old=json.loads(source.read_text())['records']
    manifest_path=root/'data/processed/nets_movement_v1/manifest.json'
    manifest=json.loads(manifest_path.read_text())
    selected={};shortfalls=[];available=[]
    for partition in ('Training','Validation'):
        histories=[]
        for game,part in sorted(manifest['assignments'].items()):
            if part!=partition: continue
            with gzip.open(manifest_path.parent/f'{game}.h10.jsonl.gz','rt') as stream:
                for line in stream:
                    row=json.loads(line)
                    histories.append({'sample_id':row['sample_id'],'game_id':game,'partition':partition,'input_xy':row['input_xy']})
        used={r['sample_id'] for r in old[partition]}; rows=[]
        for si,(family,objects,axis,count) in enumerate(candidate_specs(partition)):
            buckets=defaultdict(list)
            for r in histories:
                if r['sample_id'] in used: continue
                target,evidence,options=facts(r['input_xy'],family,objects,axis)
                if target is not None: buckets[target].append((r,evidence,options))
            expected=(['negative','positive','unchanged'] if family=='ball_direction' else ['closer','farther','unchanged'] if family=='distance_change' else [NAMES[i] for i in objects]+['tie'] if family=='relative_proximity' else [' '.join((NAMES[a],NAMES[b])) for a in objects for b in objects])
            for ti,target in enumerate(expected):
                values=buckets[target]
                available.append({'partition':partition,'family':family,'objects':objects,'axis':axis,'target':target,'eligible_unused':len(values),'requested':count})
                if len(values)<count: shortfalls.append(available[-1])
                values.sort(key=lambda v:hashlib.sha256(f'ball-plan-42:{family}:{objects}:{axis}:{v[0]["sample_id"]}'.encode()).hexdigest())
                games=sorted({r['game_id'] for r in histories});shift=(si+ti)%len(games);games=games[shift:]+games[:shift]
                bygame={g:[v for v in values if v[0]['game_id']==g] for g in games}
                chosen=[]
                while len(chosen)<min(count,len(values)):
                    for g in games:
                        if bygame[g] and len(chosen)<count: chosen.append(bygame[g].pop(0))
                for r,e,options in chosen:
                    assert r['sample_id'] not in used;used.add(r['sample_id'])
                    rows.append({**r,'family':family,'objects':objects,'axis':axis,'target':target,'evidence':e,'options':options})
        selected[partition]=rows
    return {'status':'candidate allocation only; training NOT launched; family eligibility depends on text/embedding gates',
            'source_v1_selection_sha256':sha(source),'manifest_sha256':sha(manifest_path),
            'counts':{p:dict(Counter(r['family'] for r in rows)) for p,rows in selected.items()},
            'shortfalls':shortfalls,'availability':available,'records':selected}

if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]
    output=root/'outputs/alignment/ball-v2-plan-2026-10-27';output.mkdir(exist_ok=False)
    result=prepare(root)
    with gzip.open(output/'candidate_selection.json.gz','wt') as stream:
        json.dump(result,stream,indent=2)
    print(json.dumps({k:result[k] for k in ('status','counts','shortfalls')},indent=2))
