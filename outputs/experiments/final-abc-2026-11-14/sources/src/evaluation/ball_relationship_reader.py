"""Post-hoc bounded thinking-reader comparison after short-generation failure."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import time

from src.evaluation.ball_relationship_text import (facts, specs, prompt, normalize, sha, NAMES, SYSTEM)

STYLES=('plain','compact_code','difference_code')

def role(c):
    return c['options'].index(c['target'])

def measure(rows):
    groups=defaultdict(list)
    for r in rows: groups[r['role']].append(r)
    return {'count':len(rows),'correct':sum(r['correct'] for r in rows),
            'accuracy':sum(r['correct'] for r in rows)/len(rows),
            'macro_accuracy':sum(sum(r['correct'] for r in v)/len(v) for v in groups.values())/len(groups),
            'by_role':{str(k):{'count':len(v),'correct':sum(r['correct'] for r in v),'accuracy':sum(r['correct'] for r in v)/len(v)} for k,v in groups.items()},
            'cap_hits':sum(r['hit_cap'] for r in rows),
            'mean_generated_tokens':sum(r['generated_tokens'] for r in rows)/len(rows)}

def text(c,style):
    if style=='plain': return prompt(c,'direct_words')
    e=c['evidence']; f=c['family']; names=[NAMES[i] for i in c['objects']]
    if f in ('ball_direction','distance_change'):
        subject=f'Ball {"xy"[c["axis"]]} coordinate' if f=='ball_direction' else f'Planar distance between {names[0]} and Ball'
        evidence=f'{subject} (ft). Start: {e["start"]:.6f}. End: {e["end"]:.6f}.'
        if style=='difference_code': evidence+=f' End minus start: {e["end"]-e["start"]:+.6f} ft.'
        rules='Output A if end minus start is less than -1 ft; B if greater than +1 ft; C if its absolute value is at most 0.5 ft.'
        meaning='A means negative, B positive, C unchanged.' if f=='ball_direction' else 'A means closer, B farther, C unchanged.'
        return evidence+' '+rules+' '+meaning+' Reply only A, B, or C.',chr(65+role(c))
    ds=e['start_distances']; de=e['end_distances']
    if f=='relative_proximity':
        evidence=f'At the END, planar distance to Ball (ft): {names[0]} = {de[0]:.6f}; {names[1]} = {de[1]:.6f}.'
        if style=='difference_code': evidence+=f' {names[0]} distance minus {names[1]} distance: {de[0]-de[1]:+.6f} ft.'
        rules=f'Output A if {names[0]} is more than 1 ft nearer; B if {names[1]} is more than 1 ft nearer; C if their distance difference is at most 0.5 ft. A means {names[0]}, B {names[1]}, C tie.'
        return evidence+' '+rules+' Reply only A, B, or C.',chr(65+role(c))
    evidence=f'Planar distances to Ball (ft). START: {names[0]} = {ds[0]:.6f}; {names[1]} = {ds[1]:.6f}. END: {names[0]} = {de[0]:.6f}; {names[1]} = {de[1]:.6f}.'
    if style=='difference_code': evidence+=f' {names[0]} distance minus {names[1]} distance: START {ds[0]-ds[1]:+.6f}; END {de[0]-de[1]:+.6f} ft.'
    rules=f'Choose the nearer player at START, then END. Each gap exceeds 1 ft. Output A for {names[0]} then {names[0]}; B for {names[0]} then {names[1]}; C for {names[1]} then {names[0]}; D for {names[1]} then {names[1]}.'
    return evidence+' '+rules+' Reply only A, B, C, or D.',chr(65+role(c))

def prepare(root):
    base=root/'outputs/alignment/ball-relationship-text-2026-10-27/selection.json'
    previous=json.loads(base.read_text()); used={c['sample_id'] for c in previous['cases']}
    screen=[]
    for f in sorted({c['family'] for c in previous['cases']}):
        groups=defaultdict(list)
        for c in previous['cases']:
            if c['family']==f and c['split']=='screen': groups[role(c)].append(c)
        per=3 if f=='temporal_proximity' else 4
        for k,values in sorted(groups.items()):
            screen.extend(sorted(values,key=lambda c:sha_string('reader-screen:'+c['sample_id']))[:per])
    assert len(screen)==48
    path=root/'data/processed/nets_movement_v1/manifest.json'; manifest=json.loads(path.read_text())
    histories=[]
    for game,partition in sorted(manifest['assignments'].items()):
        if partition!='Training': continue
        with gzip.open(path.parent/f'{game}.h10.jsonl.gz','rt') as stream:
            for line in stream:
                row=json.loads(line)
                if row['sample_id'] not in used:
                    histories.append({'sample_id':row['sample_id'],'input_xy':row['input_xy'],'game_id':game})
    fresh=[]
    for si,(family,objects,axis,n) in enumerate(specs()):
        buckets=defaultdict(list)
        for r in histories:
            if r['sample_id'] in used: continue
            target,evidence,options=facts(r['input_xy'],family,objects,axis)
            if target is not None: buckets[target].append((r,evidence,options))
        for ti,(target,values) in enumerate(sorted(buckets.items())):
            values.sort(key=lambda v:sha_string(f'fresh-ball-reader:{family}:{objects}:{axis}:{v[0]["sample_id"]}'))
            games=sorted({r['game_id'] for r in histories}); offset=(si+ti)%len(games)
            games=games[offset:]+games[:offset]; chosen=[]
            while len(chosen)<n:
                for game in games:
                    hit=next((v for v in values if v[0]['game_id']==game and v[0]['sample_id'] not in used),None)
                    if hit is not None:
                        r,e,opts=hit; used.add(r['sample_id']); chosen.append(hit)
                        fresh.append({**r,'partition':'Training','split':'fresh_confirm','family':family,'objects':objects,'axis':axis,'target':target,'evidence':e,'options':opts,'case_index':len(fresh)})
                    if len(chosen)==n: break
                if not any(v[0]['sample_id'] not in used for v in values) and len(chosen)<n: raise ValueError('Insufficient fresh cases')
    assert len(fresh)==108 and len({c['sample_id'] for c in fresh})==108
    assert not {c['sample_id'] for c in fresh}&{c['sample_id'] for c in previous['cases']}
    return screen,fresh,previous['protocol']['source_hashes']

def sha_string(s): return hashlib.sha256(s.encode()).hexdigest()

def run(root,resume=False):
    import torch
    from transformers import GenerationConfig
    from src.models.language import load_frozen_language
    out=root/'outputs/alignment/ball-relationship-reader-2026-10-27';out.mkdir(exist_ok=resume)
    screen,fresh,sources=prepare(root)
    protocol={'reason':'Post-hoc follow-up to failed short non-thinking generation; no pure wording-only comparison across experiments.',
              'styles':STYLES,'evidence':'plain and compact_code use endpoint distances/coordinates; difference_code additionally provides calculated signed differences, a richer fact interface.',
              'selection':'Highest screening balanced role accuracy, then overall accuracy, then fewer cap hits, then declared style order. Confirm selected format only; no retuning on confirmation.',
              'gate':'At least90% overall and80% per semantic role on fresh confirmation; development heuristic, no statistical reliability claim.',
              'decoding':{'thinking':True,'max_new_tokens':2048,'do_sample':True,'temperature':.6,'top_p':.95,'top_k':20,'batch_size':8,'earlier_completed_batch_size':16,'seed':'271000 + batch start index, same for each screening style; confirmation 272000 + index'},
              'split':'48 reused screening histories, balanced by semantic role;108 fresh confirmation histories excluding every216 prior case IDs. All from Training games. Adjacent histories may overlap.',
              'source_hashes':sources,'reasoning':'Only final answers after closing think marker are scored/saved. Missing finals count wrong; no intermediate reasoning saved.'}
    (out/'selection.json').write_text(json.dumps({'protocol':protocol,'screen':screen,'fresh_confirmation':fresh},indent=2)+'\n')
    torch.set_num_threads(8);tokenizer,model,cfg=load_frozen_language(root,'mps');tokenizer.padding_side='left'
    versions=[p._version for p in model.parameters()];close=tokenizer.convert_tokens_to_ids('</think>')
    generation=GenerationConfig(max_new_tokens=2048,do_sample=True,temperature=.6,top_p=.95,top_k=20,min_p=0,use_cache=True,eos_token_id=model.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id)
    rows=json.loads((out/'answers_partial.json').read_text()) if resume else [];started=time.perf_counter()
    def generate(cases,styles,phase,seedbase):
        for i in range(0,len(cases),8):
            batch=cases[i:i+8]; ss=styles[i:i+8]; prompts=[text(c,s) for c,s in zip(batch,ss)]
            previous=[next((r for r in rows if r['sample_id']==c['sample_id'] and r['phase']==phase and r['style']==style),None) for c,style in zip(batch,ss)]
            if any(previous):
                assert all(previous), 'Cannot resume a partial batch'
                for r,(p,t) in zip(previous,prompts):
                    assert r['prompt']==p and r['expected_output']==t and r['seed']==seedbase+(i//r.get('execution_batch_size',16))*r.get('execution_batch_size',16)
                continue
            strings=[tokenizer.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':p}],tokenize=False,add_generation_prompt=True,enable_thinking=True) for p,t in prompts]
            inputs=tokenizer(strings,padding=True,add_special_tokens=False,return_tensors='pt').to('mps'); torch.manual_seed(seedbase+i)
            with torch.inference_mode():
                output=model.generate(inputs_embeds=model.get_input_embeddings()(inputs['input_ids']),attention_mask=inputs['attention_mask'],generation_config=generation,use_model_defaults=False)
            for c,s,(p,t),ids in zip(batch,ss,prompts,output):
                tokens=ids.tolist();end=tokens.index(tokenizer.eos_token_id) if tokenizer.eos_token_id in tokens else len(tokens)
                closed=close in tokens[:end]; a=end-1-tokens[:end][::-1].index(close)+1 if closed else 0
                answer=tokenizer.decode(tokens[a:end],skip_special_tokens=True).strip() if closed else ''
                rows.append({'sample_id':c['sample_id'],'game_id':c['game_id'],'family':c['family'],'role':role(c),'phase':phase,'style':s,'prompt':p,'target':c['target'],'expected_output':t,'generated':answer,'correct':normalize(answer)==normalize(t),'hit_cap':end==len(tokens),'thinking_closed':closed,'generated_tokens':end+int(end<len(tokens)),'seed':seedbase+i,'execution_batch_size':8,'completion_sha256':sha_string(str(tokens))})
            (out/'answers_partial.json').write_text(json.dumps(rows,indent=2)+'\n')
            torch.mps.empty_cache()
            progress={'phase':phase,'style':ss[0],'done':min(i+8,len(cases)),'total':len(cases),'saved':len(rows),'seconds':time.perf_counter()-started}
            (out/'progress.json').write_text(json.dumps(progress,indent=2)+'\n'); print(json.dumps(progress),flush=True)
    for s in STYLES: generate(screen,[s]*len(screen),'screen',271000)
    summaries={f:{s:measure([r for r in rows if r['family']==f and r['style']==s]) for s in STYLES} for f in sorted({c['family'] for c in screen})}
    winners={f:max(STYLES,key=lambda s:(summaries[f][s]['macro_accuracy'],summaries[f][s]['accuracy'],-summaries[f][s]['cap_hits'],-STYLES.index(s))) for f in summaries}
    (out/'locked_selection.json').write_text(json.dumps({'screening':summaries,'winners':winners},indent=2)+'\n')
    generate(fresh,[winners[c['family']] for c in fresh],'fresh_confirm',272000)
    confirmation={f:measure([r for r in rows if r['family']==f and r['phase']=='fresh_confirm']) for f in winners}
    gates={f:m['accuracy']>=.9 and all(v['accuracy']>=.8 for v in m['by_role'].values()) for f,m in confirmation.items()}
    assert versions==[p._version for p in model.parameters()]
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert all(sha(root/p)==h for p,h in sources.items())
    result={'protocol':protocol,'screening':summaries,'winners':winners,'confirmation':confirmation,'gate_pass':gates,'model':cfg,'predictions':rows,'duration_seconds':time.perf_counter()-started,'resumed_completed_batches':resume,'frozen_unchanged':True,'optimizer_updates':0,'validation_evaluated':False,'testing_evaluated':False,'code_sha256':sha(Path(__file__))}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('winners','confirmation','gate_pass','duration_seconds')},indent=2),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    run(Path(__file__).resolve().parents[2],args.resume)
