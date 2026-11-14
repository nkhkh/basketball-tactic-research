"""Prepare a nested4500-QA inventory without training or changing source data."""
from pathlib import Path
import collections,gzip,json,random,shutil
import torch
from src.data.movement_pairs import file_hash


def read(path):
    with gzip.open(path,'rt') as f:return [json.loads(line) for line in f]


def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def run(root):
    root=Path(root);source=root/'outputs/alignment/alignment-v2-temporal-team-descriptions-2026-10-29';dest=root/'outputs/alignment/alignment-v2-temporal-team-budget4500-2026-11-02'
    if (dest/'verification.json').exists():raise FileExistsError('Prepared dataset preserved; read verification')
    dest.mkdir(parents=True,exist_ok=True)
    paths=[source/'manifest.json',source/'verification.json',source/'budget3000.Training.jsonl.gz',source/'budget3000.Validation.jsonl.gz',source/'full.Training.jsonl.gz']
    hashes={str(p.relative_to(root)):file_hash(p) for p in paths}
    parent=json.loads((source/'manifest.json').read_text())
    assert file_hash(root/parent['feature_cache'])==parent['feature_cache_sha256']
    original=read(source/'budget3000.Training.jsonl.gz');full=read(source/'full.Training.jsonl.gz');byid={r['qa_id']:r for r in full}
    assert len(original)==3000 and len(full)==80690 and len({r['scene_id'] for r in original})==3000
    assert all(byid.get(r['qa_id'])==r for r in original)
    oldscenes={r['scene_id'] for r in original};counts=collections.Counter((r['module'],r['family']) for r in original)
    assert len(counts)==18
    available=collections.defaultdict(list)
    for r in full:
        if r['scene_id'] not in oldscenes:available[(r['module'],r['family'])].append(r)
    order=sorted(counts,key=lambda key:(len(available[key]),key));rng=random.Random(42);used=set(oldscenes);extras=[]
    # Scarce temporal families first; game round-robin adds coverage without activity labels.
    for key in order:
        need=250-counts[key];games=collections.defaultdict(list)
        for r in sorted(available[key],key=lambda r:r['qa_id']):games[r['game_id']].append(r)
        for values in games.values():rng.shuffle(values)
        added=[]
        while len(added)<need:
            progressed=False
            for game in sorted(games):
                while games[game] and games[game][-1]['scene_id'] in used:games[game].pop()
                if games[game]:
                    r=games[game].pop();added.append(r);used.add(r['scene_id']);progressed=True
                    if len(added)==need:break
            if not progressed:raise RuntimeError(f'Insufficient unique histories for{key}')
        extras.extend(added)
    expanded=original+extras
    assert len(expanded)==4500 and len(used)==4500 and len({r['qa_id'] for r in expanded})==4500
    families=collections.Counter((r['module'],r['family']) for r in expanded);modules=collections.Counter(r['module'] for r in expanded)
    assert set(families.values())=={250} and dict(modules)=={'G1':1500,'G2':1500,'G3':1500}
    assert not used&set(parent['reserved_training_histories'])
    assert all(r['partition']=='Training' and not r['numeric_facts_in_embedding_input'] and r['embedding_input']=='temporal_team_9' for r in expanded)
    validation=read(source/'budget3000.Validation.jsonl.gz');assert len(validation)==750 and len({r['scene_id'] for r in validation})==750
    assert not {r['game_id'] for r in expanded}&{r['game_id'] for r in validation}
    cache=torch.load(root/parent['feature_cache'],map_location='cpu',weights_only=True);index={sid:i for i,sid in enumerate(cache['scene_ids'])}
    for rows in [expanded,validation]:
        feats=cache['temporal_tokens'][[index[r['scene_id']] for r in rows]];assert feats.shape==(len(rows),9,96) and torch.isfinite(feats).all()
    training_path=dest/'budget4500.Training.jsonl.gz'
    with gzip.open(training_path,'wt') as f:
        for row in expanded:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    validation_path=dest/'budget4500.Validation.jsonl.gz';shutil.copyfile(source/'budget3000.Validation.jsonl.gz',validation_path)
    reread=read(training_path);assert reread==expanded and reread[:3000]==original and all(byid[r['qa_id']]==r for r in reread)
    assert file_hash(validation_path)==file_hash(source/'budget3000.Validation.jsonl.gz')
    for p,h in hashes.items():assert file_hash(root/p)==h
    assert file_hash(root/parent['feature_cache'])==parent['feature_cache_sha256']
    manifest={'status':'PREPARED_NESTED4500_QA_NO_TRAINING','intended_date_local':'2026-11-02','timezone':'Asia/Beirut','source_directory':str(source.relative_to(root)),
        'Training_count':4500,'Training_unique_histories':4500,'Validation_count':750,'Validation_unique_histories':750,
        'Training_modules':dict(modules),'Training_family_counts':{f'{m}/{family}':n for (m,family),n in sorted(families.items())},
        'Training_by_game':dict(collections.Counter(r['game_id'] for r in expanded)),
        'sampling':'Seed42; retain all3000oldrowsunchangedandorderedfirst,add1500existingfullinventoryQAfromdistinctunusedhistories;scarcefamiliesfirst,game-round-robinwithinframe/family;noactivitylabels/modeloutputsused',
        'original_question_fields_and_answers_preserved':True,'all4500rows_unchanged_members_of_source_full_export':True,
        'feature_cache':parent['feature_cache'],'feature_cache_sha256':parent['feature_cache_sha256'],'source_hashes':hashes,
        'output_hashes':{training_path.name:file_hash(training_path),validation_path.name:file_hash(validation_path)},
        'reserved_training_histories':parent['reserved_training_histories'],'original108_reader_histories_already_excluded_by_source':True,
        'input_contract':parent['input_contract'],'QA_claims_audit_only_never_prompt_inputs':True,'raw_feature_cache_preserved_no_scaling_applied':True,
        'optimizer_steps':0,'encoder_forwards':0,'llm_forwards':0,'automatic_execution':False,'training_schedule_locked':False}
    write(dest/'manifest.json',manifest)
    write(dest/'verification.json',{'status':'PASS','rows_independently_read_back':4500,'old3000rows_all_fields_unchanged':True,'additional_distinct_histories':1500,'all18families250each':True,'all3modules1500each':True,'Validation_bytes_unchanged':True,'source_and_feature_cache_hashes_unchanged':True,'all_source_rows_exact_matches':True,'all_scene_feature_refs_finite_and_complete':True,'Training_Validation_games_disjoint':True,'reserved_histories_excluded':True,'training_or_LLM_forwards':0})
    write(dest/'selected_QA_ids.json',{'Training':[r['qa_id'] for r in expanded],'Validation':[r['qa_id'] for r in validation]})
    shutil.copyfile(__file__,dest/'preparation_source.py')
    print(json.dumps({'status':'PASS','Training_QA':4500,'unique_Training_histories':4500,'Validation_QA':750,'modules':dict(modules),'families':len(families),'old_questions_retained':3000,'new_distinct_histories':1500,'output':str(dest.relative_to(root))}))


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
