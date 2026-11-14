"""Saved-only scalar audit and report of the expanded team/temporal inventory."""
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil

import torch

from src.data.movement_pairs import file_hash
from src.data.temporal_team import UNION, WINDOWS, WINDOW_NAMES, write
from src.data.temporal_team_inventory import CONFIG


def read_rows(path):
    with gzip.open(path,'rt') as f:
        yield from map(json.loads,f)


def scalar_facts(scene):
    """Independent endpoint/centroid/RMS/speed calculations using Python scalars."""
    out={}
    for name,offsets in zip(WINDOW_NAMES,WINDOWS):
        frames=[scene['observed_xy'][UNION.index(t)] for t in offsets]
        q={}
        for frame in (frames[0],frames[-1]):
            o=[sum(p[c] for p in frame[:5])/5 for c in (0,1)]
            d=[sum(p[c] for p in frame[5:10])/5 for c in (0,1)]
            for subject,xy in [('offense',o),('defense',d),('ball',frame[10])]:
                for axis,c in [('x',0),('y',1)]:q.setdefault(subject+'_'+axis,[]).append(xy[c])
            values={'offense_spread':math.sqrt(sum(math.dist(p,o)**2 for p in frame[:5])/5),
                    'defense_spread':math.sqrt(sum(math.dist(p,d)**2 for p in frame[5:10])/5),
                    'ball_offense_distance':math.dist(frame[10],o),
                    'ball_defense_distance':math.dist(frame[10],d),'team_distance':math.dist(o,d)}
            for k,v in values.items():q.setdefault(k,[]).append(v)
        q['ball_mean_speed']=sum(math.dist(a[10],b[10]) for a,b in zip(frames,frames[1:]))/(9*.12)
        out[name]=q
    return out


def row_hash(q):
    return hashlib.sha256(json.dumps(q,sort_keys=True).encode()).hexdigest()


def run(root):
    root=Path(root);plan=json.loads((root/CONFIG).read_text());out=root/'outputs/alignment'/plan['name']
    receipt=json.loads((out/'receipt.json').read_text())
    for p,h in json.loads((out/'source_hashes.json').read_text()).items():assert file_hash(root/p)==h,p
    assert file_hash(root/receipt['feature_cache'])==receipt['feature_cache_sha256']
    scenes={s['scene_id']:s for s in read_rows(out/'scenes.jsonl.gz')}
    facts={sid:scalar_facts(s) for sid,s in scenes.items()}
    reserved=set(json.loads((out/'reader_reservation.json').read_text())['scene_ids'])
    assert not reserved&set(scenes)
    assignments=json.loads((root/'configs/data_preparation.json').read_text())['assignments']
    for s in scenes.values():assert s['partition']==assignments[s['game_id']] and s['partition'] in ('Training','Validation')
    claims_checked=0;full_summaries={};budget_summaries={};artifact_hashes={}
    for part in ('Training','Validation'):
        seen=set();unique=set();counts=Counter();full_hashes={}
        budget=list(read_rows(out/f'budget3000.{part}.jsonl.gz'))
        prior_path=root/'outputs/alignment'/plan['prior_preparation']/f'qa.{part}.jsonl'
        initial=[json.loads(line) for line in prior_path.read_text().splitlines()]
        needed={q['qa_id'] for q in initial+budget}
        for q in read_rows(out/f'full.{part}.jsonl.gz'):
            assert q['qa_id'] not in seen;seen.add(q['qa_id']);unique.add(q['scene_id']);counts[q['module']]+=1
            assert q['partition']==part and scenes[q['scene_id']]['partition']==part
            assert not q['numeric_facts_in_embedding_input']
            if q['qa_id'] in needed:full_hashes[q['qa_id']]=row_hash(q)
            for c in q['claims']:
                key=c['quantity'];f=facts[q['scene_id']]
                if key=='ball_mean_speed':
                    a,b=f['Earlier'][key],f['Later'][key];words=('slower','faster','similar')
                else:
                    a,b=f[c['window']][key]
                    words=('negative','positive','unchanged') if key.endswith(('_x','_y')) else ('decreases','increases','unchanged')
                assert abs(a-c['first'])<1e-9 and abs(b-c['last'])<1e-9
                delta=b-a;t=c['threshold']
                expected=words[0] if delta < -t else words[1] if delta > t else words[2]
                assert expected==c['target'];claims_checked+=1
            if q['module']!='G3':assert q['answer']==q['claims'][0]['target']
            else:assert q['answer'].index('Earlier:')<q['answer'].index('Middle:')<q['answer'].index('Later:')
        assert all(full_hashes[q['qa_id']]==row_hash(q) for q in budget+initial)
        assert len({q['scene_id'] for q in budget})==len(budget)==plan['budget_subset'][part]
        assert {q['qa_id'] for q in initial}.issubset({q['qa_id'] for q in budget})
        full_summaries[part]={'questions':len(seen),'unique_histories':len(unique),'modules':dict(counts)}
        budget_summaries[part]={'questions':len(budget),'unique_histories':len(budget),
                                'modules':dict(Counter(q['module'] for q in budget))}
        assert full_summaries[part]==receipt['full'][part] and budget_summaries[part]==receipt['budget3000'][part]
        for label in ('full','budget3000'):
            path=out/f'{label}.{part}.jsonl.gz';artifact_hashes[path.name]=file_hash(path)
        print('TEAM_INVENTORY_AUDIT',part,len(seen),flush=True)
    c=torch.load(root/receipt['feature_cache'],map_location='cpu',weights_only=True)
    assert c['scene_ids']==sorted(scenes)
    assert torch.isfinite(c['context']).all()
    assert torch.equal(c['group'][:,:,0],c['context'][:,:,:5].sum(2))
    assert torch.equal(c['group'][:,:,1],c['context'][:,:,5:10].sum(2))
    assert torch.equal(c['group'][:,:,2],c['context'][:,:,10])
    assert torch.equal(c['temporal_tokens'],c['group'].reshape(-1,9,96))
    assert torch.equal(c['collapsed_control'],c['group'].mean(1))
    # New and reused caches retain identical feature rows on shared histories.
    old_receipt=json.loads((root/'outputs/alignment'/plan['prior_preparation']/'receipt.json').read_text())
    old=torch.load(root/old_receipt['feature_cache'],map_location='cpu',weights_only=True)
    index={sid:i for i,sid in enumerate(c['scene_ids'])};reused=0
    for i,sid in enumerate(old['scene_ids']):
        if sid in index:assert torch.equal(c['context'][index[sid]],old['context'][i]);reused+=1
    assert reused==receipt['cached_contexts_reused']
    full=receipt['full'];small=receipt['budget3000']
    lines=['# Expanded temporal/team Training and Validation inventory','',
           '**Data generation and frozen-encoder preparation complete. No alignment training or Qwen inference.** '
           'The initial1800/450draft and its108reserved Training reader histories are preserved.','',
           '| Set | Training QA | Unique Training histories | Validation QA | Unique Validation histories |',
           '|---|---:|---:|---:|---:|',
           f'| Full eligible inventory | {full["Training"]["questions"]:,} | {full["Training"]["unique_histories"]:,} | {full["Validation"]["questions"]:,} | {full["Validation"]["unique_histories"]:,} |',
           '| Fixed budget subset |3,000|3,000|750|750|','',
           'Every eligible source history is represented in the full inventory:5815Training histories, plus108Training histories reserved for wording screen/confirmation, account for all5923available Training intervals. '
           'All1831Validation intervals are represented. Whole-game splits are unchanged. No Testing tracking was opened. '
           'Different questions can share one history; QA count is not independent-trajectory count.','',
           '| Module | Full Training QA | Full Validation QA | Budget Training / Validation |',
           '|---|---:|---:|---:|']
    for m in ('G1','G2','G3'):
        lines.append(f'| {m} | {full["Training"]["modules"][m]:,} | {full["Validation"]["modules"][m]:,} |1,000 /250|')
    lines+=['','G1 teaches offense/defense-centre and Ball directions. G2 teaches spread, Ball–centre distances, team-centre distance and speed comparison. '
            'G3 teaches chronological descriptions, including combined motion/spread and Ball x/y. '
            'Eligibility follows the original draft: near-threshold cases are excluded, float64/float32 labels must agree, '
            'and G3 requires a varying trend across windows. This deliberately enriches temporal changes; it is not natural pattern prevalence. '
            'All current draft wording/thresholds are retained; final wording and training weights remain undecided.','',
            '## How to use the two sets','',
            'First finish the bounded Training-only text reader investigation using the previously reserved36screen/72confirmation cases. '
            'Numerical reader facts never enter the continuous-embedding alignment input. '
            'For the initial learning comparison, keep a predeclared3000/750subset so data volume is controlled; '
            'a separately declared larger-data experiment can then test coverage. Generating the full inventory does not commit to feeding every question at natural frequency.','',
            'The fixed subset contains1000Training/250Validation questions per module,166–167Training questions per family, '
            'and one distinct history per question. It retains every initial draft question with identical fields, wording, targets and evidence. '
            'The subset is nested in the full inventory, allowing exactly the same750Validation questions for a later small-versus-large training comparison. '
            'The remaining Validation inventory can be reported as a separately declared broader development evaluation; it must not become a prompt-search pool.','',
            'Matching3000questions to old V1/V2 controls final QA count only. The new representation has longer observations, nine grouped tokens and richer answers. '
            'Old V1/V2 used five incremental stages; the new draft has three. Updates, answer-token exposure and runtime are not equal automatically. '
            'A representation-only comparison would additionally require matched observations/targets and newly fitted controls; old results remain historical until that experiment is specified.','',
            '## Artifacts and verification','',
            f'Files are in `outputs/alignment/{plan["name"]}/`: full.Training.jsonl.gz, full.Validation.jsonl.gz, '
            'budget3000.Training.jsonl.gz, budget3000.Validation.jsonl.gz, scenes.jsonl.gz, inventory.json, reader_reservation.json and receipts. '
            'The frozen feature cache is separately saved under outputs/checkpoints/alignment. '
            'Both sets use the same earlier/middle/later windows and offense-sum/defense-sum/Ball order; nine96-wide vectors before the shared MLP.','',
            f'Independent scalar reconstruction verified {claims_checked:,} target claims. All dataset IDs, split membership, nested subsets, '
            f'initial draft records, pooled feature equations, source hashes and {reused:,} reused feature rows were checked. '
            'No pooling scaling, MLP/LLM updates, task labels, new download or classification fit was introduced.','',
            'Tracking-quality limitations remain: all selected Ball detection flags in the initial audit were false, '
            'and answers describe supplied provider trajectories. Overlapping windows do not form three independent phases. '
            'The data comes from the same source games used by encoder pretraining; these remain development results.','',
            '**Training is unlaunched.** Word choice, pattern balancing, per-scene weighting, rich-versus-short-answer weighting, '
            'sum-vector magnitude handling and a measured optimizer budget must be fixed before training. The larger inventory is not a runtime promise.','']
    report=root/'V2_TEMPORAL_TEAM_DATASETS.md';report.write_text('\n'.join(lines))
    audit={'status':'EXPANDED_INVENTORY_VERIFIED_NOT_TRAINED','claims_independently_recomputed':claims_checked,
           'full':full_summaries,'budget3000':budget_summaries,'reader_histories_excluded':True,
           'draft_retained_exactly':True,'budget_nested_in_full':True,'group_equations_exact':True,
           'reused_contexts_exact':reused,'source_hashes_match':True,'artifact_hashes':artifact_hashes,
           'llm_forwards':0,'optimizer_steps':0,'report_sha256':file_hash(report)}
    write(out/'verification.json',audit)
    for path in [Path(__file__),root/'tests/test_temporal_team_inventory.py']:
        dest=out/'sources'/path.relative_to(root);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
    print('Expanded inventory audit and report complete',flush=True)


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
