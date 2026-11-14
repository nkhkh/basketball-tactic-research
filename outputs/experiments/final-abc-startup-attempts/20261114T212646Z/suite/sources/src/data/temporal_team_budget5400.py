"""Nested5400-QA data preparation; source questions and model weights unchanged."""
from pathlib import Path
from collections import Counter,deque
import json,gzip,random,shutil
import torch
from src.data.movement_pairs import file_hash
from src.data.temporal_team_budget_expansion import read,write


def run(root):
    root=Path(root);source=root/'outputs/alignment/alignment-v2-temporal-team-descriptions-2026-10-29';base=root/'outputs/alignment/alignment-v2-temporal-team-budget4500-2026-11-02';dest=root/'outputs/alignment/alignment-v2-temporal-team-budget5400-2026-11-02'
    if (dest/'verification.json').exists():raise FileExistsError('Prepared dataset preserved')
    assert json.loads((base/'verification.json').read_text())['status']=='PASS'
    dest.mkdir(parents=True,exist_ok=True)
    paths=[source/'manifest.json',source/'full.Training.jsonl.gz',source/'budget3000.Training.jsonl.gz',source/'budget3000.Validation.jsonl.gz',base/'manifest.json',base/'verification.json',base/'budget4500.Training.jsonl.gz',base/'budget4500.Validation.jsonl.gz']
    hashes={str(p.relative_to(root)):file_hash(p) for p in paths}
    parent=json.loads((source/'manifest.json').read_text());original=read(base/'budget4500.Training.jsonl.gz');first=read(source/'budget3000.Training.jsonl.gz');full=read(source/'full.Training.jsonl.gz');byid={r['qa_id']:r for r in full}
    assert len(original)==4500 and original[:3000]==first and all(byid[r['qa_id']]==r for r in original)
    used={r['scene_id'] for r in original};families=sorted({(r['module'],r['family']) for r in original});family_index={f:i for i,f in enumerate(families)}
    assert len(used)==4500 and len(families)==18
    candidates=[r for r in full if r['scene_id'] not in used];scenes=sorted({r['scene_id'] for r in candidates});scene_index={s:i for i,s in enumerate(scenes)}
    start=0;scene_start=1+len(families);end=scene_start+len(scenes);graph=[[] for _ in range(end+1)]
    def add(u,v,cap):
        edge=[v,cap,len(graph[v])];graph[u].append(edge);graph[v].append([u,0,len(graph[u])-1]);return edge
    for f,i in family_index.items():add(start,1+i,50)
    for scene,i in scene_index.items():add(scene_start+i,end,1)
    rng=random.Random(42);rng.shuffle(candidates);tracked=[]
    for row in candidates:tracked.append((row,add(1+family_index[(row['module'],row['family'])],scene_start+scene_index[row['scene_id']],1)))
    flow=0
    while True:
        levels=[-1]*len(graph);levels[start]=0;q=deque([start])
        while q:
            u=q.popleft()
            for v,c,_ in graph[u]:
                if c and levels[v]<0:levels[v]=levels[u]+1;q.append(v)
        if levels[end]<0:break
        pointers=[0]*len(graph)
        def send(u,amount):
            if u==end:return amount
            while pointers[u]<len(graph[u]):
                edge=graph[u][pointers[u]];v,c,reverse=edge
                if c and levels[v]==levels[u]+1:
                    n=send(v,min(amount,c))
                    if n:edge[1]-=n;graph[v][reverse][1]+=n;return n
                pointers[u]+=1
            return 0
        while True:
            n=send(start,900)
            if not n:break
            flow+=n
    assert flow==900
    extras=sorted([row for row,edge in tracked if edge[1]==0],key=lambda r:(r['module'],r['family'],r['qa_id']))
    assert len(extras)==900 and len({r['scene_id'] for r in extras})==900
    expanded=original+extras;validation=read(base/'budget4500.Validation.jsonl.gz')
    assert len(expanded)==5400 and len({r['scene_id'] for r in expanded})==5400 and len({r['qa_id'] for r in expanded})==5400
    counts=Counter((r['module'],r['family']) for r in expanded);modules=Counter(r['module'] for r in expanded)
    assert set(counts.values())=={300} and dict(modules)=={'G1':1800,'G2':1800,'G3':1800}
    assert len(validation)==750 and not {r['game_id'] for r in expanded}&{r['game_id'] for r in validation}
    assert not {r['scene_id'] for r in expanded}&set(parent['reserved_training_histories'])
    assert all(r['partition']=='Training' and not r['numeric_facts_in_embedding_input'] and r['embedding_input']=='temporal_team_9' for r in expanded)
    assert file_hash(root/parent['feature_cache'])==parent['feature_cache_sha256'];cache=torch.load(root/parent['feature_cache'],map_location='cpu',weights_only=True);index={sid:i for i,sid in enumerate(cache['scene_ids'])}
    for rows in [expanded,validation]:
        f=cache['temporal_tokens'][[index[r['scene_id']] for r in rows]];assert f.shape==(len(rows),9,96) and torch.isfinite(f).all()
    train=dest/'budget5400.Training.jsonl.gz';val=dest/'budget5400.Validation.jsonl.gz'
    with gzip.open(train,'wt') as stream:
        for row in expanded:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    shutil.copyfile(base/'budget4500.Validation.jsonl.gz',val)
    reread=read(train);assert reread==expanded and reread[:4500]==original and reread[:3000]==first and all(byid[r['qa_id']]==r for r in reread)
    assert file_hash(val)==file_hash(base/'budget4500.Validation.jsonl.gz')==file_hash(source/'budget3000.Validation.jsonl.gz')
    for p,h in hashes.items():assert file_hash(root/p)==h
    assert file_hash(root/parent['feature_cache'])==parent['feature_cache_sha256']
    manifest={'status':'PREPARED_NESTED5400_QA_NO_TRAINING','intended_date_local':'2026-11-02','timezone':'Asia/Beirut',
        'Training_count':5400,'Training_unique_histories':5400,'Validation_count':750,'Validation_unique_histories':750,
        'Training_modules':dict(modules),'Training_family_counts':{f'{m}/{f}':n for (m,f),n in counts.items()},'Training_by_game':dict(Counter(r['game_id'] for r in expanded)),
        'sampling':'Seed42deterministicfamily-to-unused-historymatching:retainall4500rowsunchanged,add50perfamilyfrom900distinctunusedhistories;noactivitylabels/modelmetricsused',
        'source_hashes':hashes,'output_hashes':{train.name:file_hash(train),val.name:file_hash(val)},'feature_cache':parent['feature_cache'],'feature_cache_sha256':parent['feature_cache_sha256'],
        'reserved_training_histories':parent['reserved_training_histories'],'original108_reader_histories_already_excluded_by_source':True,'input_contract':parent['input_contract'],
        'QA_claims_audit_only_never_prompt_inputs':True,'raw_feature_cache_preserved_no_scaling_applied':True,
        'optimizer_steps':0,'encoder_forwards':0,'llm_forwards':0,'automatic_execution':False,'training_schedule_locked':False}
    write(dest/'manifest.json',manifest)
    write(dest/'selected_QA_ids.json',{'Training':[r['qa_id'] for r in expanded],'Validation':[r['qa_id'] for r in validation]})
    write(dest/'examples.json',[next(r for r in extras if (r['module'],r['family'])==key) for key in families])
    receipt={'status':'PASS','independently_read_back':5400,'original4500rows_unchanged':True,'original3000rows_unchanged':True,'new_distinct_histories':900,'all5400histories_unique':True,'all18families300each':True,'all3modules1800each':True,'Validation_bytes_unchanged':True,'all_rows_match_source_full_export':True,'all_feature_refs_finite_complete':True,'reader_reservations_excluded':True,'Training_Validation_games_disjoint':True,'source_and_feature_hashes_preserved':True,'optimizer_steps':0,'encoder_forwards':0,'LLM_forwards':0}
    write(dest/'verification.json',receipt);shutil.copyfile(__file__,dest/'preparation_source.py');print(json.dumps(receipt))


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
