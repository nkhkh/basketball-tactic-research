"""Training-only, frozen local Qwen wording screening and locked confirmation."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import time

STYLES = ('direct_words', 'structured_words', 'choice_letters')
SYSTEM = 'Answer only the requested observed-coordinate question. Names identify objects within this history. Follow the requested answer format.'
NAMES = [f'A{i}' for i in range(1, 6)] + [f'D{i}' for i in range(1, 6)] + ['Ball']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def label(delta):
    return 'unchanged' if abs(delta) <= .5 else 'negative' if delta < -1 else 'positive' if delta > 1 else None

def nearer(a, b):
    return 'tie' if abs(a-b) <= .5 else 'first' if a < b-1 else 'second' if b < a-1 else None

def facts(xy, family, objects, axis=0):
    # Only encoder-observed input_xy. Never read future target arrays.
    if family == 'ball_direction':
        a, b = xy[0][10][axis], xy[-1][10][axis]
        target = label(b-a)
        return target, {'start':a, 'end':b, 'axis':'xy'[axis]}, ['negative','positive','unchanged']
    if family == 'distance_change':
        p = objects[0]
        a, b = math.dist(xy[0][p],xy[0][10]), math.dist(xy[-1][p],xy[-1][10])
        result = label(b-a)
        target = {'negative':'closer','positive':'farther','unchanged':'unchanged',None:None}[result]
        return target, {'start':a,'end':b}, ['closer','farther','unchanged']
    p,q = objects
    ds = [[math.dist(xy[t][i],xy[t][10]) for i in (p,q)] for t in (0,-1)]
    names = [NAMES[p], NAMES[q]]
    if family == 'relative_proximity':
        target = nearer(*ds[1])
        target = names[0] if target == 'first' else names[1] if target == 'second' else target
        return target, {'start_distances':ds[0],'end_distances':ds[1]}, names+['tie']
    a,b = [nearer(*d) for d in ds]
    target = None if a not in ('first','second') or b not in ('first','second') else f'{names[a=="second"]} {names[b=="second"]}'
    return target, {'start_distances':ds[0],'end_distances':ds[1]}, [' '.join(v) for v in itertools.product(names,repeat=2)]

def specs():
    result = [('ball_direction',[10],axis,4) for axis in (0,1)]
    result += [('distance_change',[i,10],0,1) for i in range(10)]
    result += [('relative_proximity',[i,(i+1)%5],0,2) for i in range(5)]
    result += [('temporal_proximity',[i,i+1],0,2) for i in range(3)]
    return result

def select(root):
    path = root/'data/processed/nets_movement_v1/manifest.json'
    manifest = json.loads(path.read_text())
    histories=[]; sources={str(path.relative_to(root)):sha(path)}
    for game, partition in sorted(manifest['assignments'].items()):
        if partition != 'Training':
            continue
        p=path.parent/f'{game}.h10.jsonl.gz'
        sources[str(p.relative_to(root))]=sha(p)
        with gzip.open(p,'rt') as stream:
            for line in stream:
                r=json.loads(line)
                histories.append({'sample_id':r['sample_id'],'game_id':game,'input_xy':r['input_xy']})
    used=set(); cases=[]; availability=[]
    for family,objects,axis,n in specs():
        buckets=defaultdict(list)
        for r in histories:
            if r['sample_id'] in used:
                continue
            target,evidence,options=facts(r['input_xy'],family,objects,axis)
            if target is not None:
                buckets[target].append((r,evidence,options))
        availability.append({'family':family,'objects':objects,'axis':axis,'eligible_unused_counts':{k:len(v) for k,v in buckets.items()}})
        for target in sorted(buckets):
            ranked=sorted(buckets[target],key=lambda v:hashlib.sha256(f'ball-text-42:{family}:{objects}:{axis}:{v[0]["sample_id"]}'.encode()).hexdigest())
            # Round-robin games prevents selecting every case from one game.
            by_game={g:[v for v in ranked if v[0]['game_id']==g] for g in sorted({r['game_id'] for r in histories})}
            chosen=[]
            while len(chosen)<2*n:
                for g in by_game:
                    if by_game[g] and len(chosen)<2*n:
                        chosen.append(by_game[g].pop(0))
                if not any(by_game.values()) and len(chosen)<2*n:
                    raise ValueError('Insufficient eligible histories')
            for i,(r,evidence,options) in enumerate(chosen):
                assert r['sample_id'] not in used
                used.add(r['sample_id'])
                # Rounded displayed evidence must reproduce the exact class.
                rounded_xy=r['input_xy']
                case={**r,'partition':'Training','split':'screen' if i%2==0 else 'confirm',
                      'family':family,'objects':objects,'axis':axis,'target':target,
                      'evidence':evidence,'options':options,'case_index':len(cases)}
                cases.append(case)
    assert len(cases)==216 and len(used)==216
    return cases,sources,availability

def question(c):
    f=c['family']; ns=[NAMES[i] for i in c['objects']]
    if f=='ball_direction':
        return f'How did Ball\'s {"xy"[c["axis"]]} coordinate change from start to end? Negative means a decrease of more than 1 ft; positive means an increase of more than 1 ft; unchanged means an absolute change at most 0.5 ft.'
    if f=='distance_change':
        return f'Did {ns[0]} become closer to or farther from Ball from start to end? Closer means distance decreased by more than 1 ft; farther means it increased by more than 1 ft; unchanged means an absolute change at most 0.5 ft.'
    if f=='relative_proximity':
        return f'Which of {ns[0]} and {ns[1]} was closer to Ball at the end? Choose a player only if its distance is smaller by more than 1 ft; tie means the distance difference is at most 0.5 ft.'
    return f'Which of {ns[0]} and {ns[1]} was closer to Ball at the start, then at the end? At each time the nearer player is more than 1 ft closer. Give the start player followed by the end player.'

def prompt(c,style,rotation=0):
    e=c['evidence']; f=c['family']; ns=[NAMES[i] for i in c['objects']]
    if f=='ball_direction':
        evidence=f'Ball {e["axis"]} coordinate (ft): start {e["start"]:.6f}; end {e["end"]:.6f}.'
    elif f=='distance_change':
        evidence=f'{ns[0]} to Ball planar distance (ft): start {e["start"]:.6f}; end {e["end"]:.6f}.'
    else:
        evidence=(f'Distances to Ball (ft):\nStart: {ns[0]} {e["start_distances"][0]:.6f}; {ns[1]} {e["start_distances"][1]:.6f}.\n'
                  f'End: {ns[0]} {e["end_distances"][0]:.6f}; {ns[1]} {e["end_distances"][1]:.6f}.')
    options=c['options']; target=c['target']; q=question(c)
    if style=='direct_words':
        return evidence+'\n'+q+' Reply only one of: '+', '.join(options)+'.',target
    if style=='structured_words':
        rules={'ball_direction':'Compute end minus start. If below -1: negative; above 1: positive; absolute value at most 0.5: unchanged.',
               'distance_change':'Compare end distance with start distance. A decrease over 1 ft: closer. An increase over 1 ft: farther. An absolute change at most 0.5 ft: unchanged.',
               'relative_proximity':f'Compare the two END distances. The smaller by more than 1 ft identifies the answer. If the difference is at most 0.5 ft, answer tie.',
               'temporal_proximity':'Compare distances at START, then separately at END. Select the smaller distance each time; each gap exceeds 1 ft. Write the two player names in start/end order.'}[f]
        return evidence+'\nTask: '+rules+'\nAllowed answers: '+'; '.join(options)+'.\nAnswer only the answer text.',target
    shift=(c['case_index']+rotation)%len(options)
    opts=options[shift:]+options[:shift]
    menu='\n'.join(f'{chr(65+i)}: {v}' for i,v in enumerate(opts))
    return evidence+'\n'+q+'\n'+menu+'\nReply with only the option letter.',chr(65+opts.index(target))

def normalize(text):
    return re.sub(r'\s+',' ',text.strip().strip('.').strip()).lower()

def metrics(rows):
    groups=defaultdict(list)
    for r in rows: groups[r['target']].append(r)
    return {'count':len(rows),'correct':sum(r['correct'] for r in rows),
            'accuracy':sum(r['correct'] for r in rows)/len(rows),
            'macro_accuracy':sum(sum(x['correct'] for x in v)/len(v) for v in groups.values())/len(groups),
            'by_target':{k:{'count':len(v),'correct':sum(r['correct'] for r in v),'accuracy':sum(r['correct'] for r in v)/len(v)} for k,v in groups.items()},
            'cap_hits':sum(r['hit_cap'] for r in rows)}

def run(root,device):
    import torch
    from transformers import GenerationConfig
    from src.models.language import load_frozen_language
    out=root/'outputs/alignment/ball-relationship-text-2026-10-27'
    out.mkdir(parents=True,exist_ok=False)
    cases,sources,availability=select(root)
    protocol={'styles':STYLES,'generation':'greedy non-thinking, max 32 new tokens, batch 8, same system and numerical facts',
              'selection':'Per family highest screening macro accuracy, then overall accuracy, then fewer cap hits, then declared style order. Lock before confirmation.',
              'gate':'Confirmation >=90% overall and >=80% for every target label; heuristic development gate only.',
              'confirmation':'Distinct history IDs across all families/splits. Same six Training games; nearby histories may overlap, not independent held-out games.',
              'thresholds':'unchanged/tie <=0.5 ft; directional/winner margin >1 ft; exclude gap (0.5,1]. Coordinate descriptions, not physical certainty.',
              'no_updates':True,'no_validation_or_testing':True,'source_hashes':sources,'availability':availability}
    (out/'selection.json').write_text(json.dumps({'protocol':protocol,'cases':cases},indent=2)+'\n')
    torch.set_num_threads(8)
    tokenizer,model,cfg=load_frozen_language(root,device)
    tokenizer.padding_side='left'; versions=[p._version for p in model.parameters()]
    config=GenerationConfig(max_new_tokens=32,do_sample=False,use_cache=True,
                            eos_token_id=model.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id)
    rows=[]; started=time.perf_counter()
    def generate(jobs,split):
        for start in range(0,len(jobs),8):
            batch=jobs[start:start+8]; prompts=[prompt(c,s,r) for c,s,r in batch]
            strings=[tokenizer.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':p}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for p,t in prompts]
            inputs=tokenizer(strings,padding=True,add_special_tokens=False,return_tensors='pt').to(device)
            with torch.inference_mode():
                generated=model.generate(inputs_embeds=model.get_input_embeddings()(inputs['input_ids']),attention_mask=inputs['attention_mask'],generation_config=config,use_model_defaults=False)
            for (c,s,r),(p,t),ids in zip(batch,prompts,generated):
                text=tokenizer.decode(ids,skip_special_tokens=True).strip()
                rows.append({'sample_id':c['sample_id'],'game_id':c['game_id'],'family':c['family'],'split':split,'style':s,'rotation':r,'target':c['target'],'expected_output':t,'prompt':p,'generated':text,'correct':normalize(text)==normalize(t),'hit_cap':tokenizer.eos_token_id not in ids.tolist()})
            (out/'answers_partial.json').write_text(json.dumps(rows,indent=2)+'\n')
            if start%64==0 or start+8>=len(jobs):
                print(json.dumps({'split':split,'done':min(start+8,len(jobs)),'total':len(jobs),'seconds':time.perf_counter()-started}),flush=True)
    generate([(c,s,0) for s in STYLES for c in cases if c['split']=='screen'],'screen')
    summaries={f:{s:metrics([r for r in rows if r['family']==f and r['style']==s]) for s in STYLES} for f in sorted({c['family'] for c in cases})}
    winners={f:max(STYLES,key=lambda s:(summaries[f][s]['macro_accuracy'],summaries[f][s]['accuracy'],-summaries[f][s]['cap_hits'],-STYLES.index(s))) for f in summaries}
    (out/'locked_selection.json').write_text(json.dumps({'screening':summaries,'winners':winners},indent=2)+'\n')
    generate([(c,winners[c['family']],0) for c in cases if c['split']=='confirm'],'confirm')
    # Option-position control on all confirmation cases if letters were selected.
    generate([(c,winners[c['family']],1) for c in cases if c['split']=='confirm' and winners[c['family']]=='choice_letters'],'rotated_confirm')
    confirmation={f:metrics([r for r in rows if r['family']==f and r['split']=='confirm']) for f in winners}
    gates={f:m['accuracy']>=.9 and all(v['accuracy']>=.8 for v in m['by_target'].values()) for f,m in confirmation.items()}
    assert versions==[p._version for p in model.parameters()]
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert all(sha(root/p)==h for p,h in sources.items())
    result={'protocol':protocol,'model':cfg,'device':device,'system':SYSTEM,'screening':summaries,'winners':winners,'confirmation':confirmation,'gate_pass':gates,
            'rotated_confirmation':{f:metrics([r for r in rows if r['split']=='rotated_confirm' and r['family']==f]) for f in winners if any(r['split']=='rotated_confirm' and r['family']==f for r in rows)},
            'predictions':rows,'frozen_unchanged':True,'optimizer_updates':0,'encoder_loaded':False,'projector_loaded':False,'validation_evaluated':False,'testing_evaluated':False,'duration_seconds':time.perf_counter()-started,'code_sha256':sha(Path(__file__))}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('winners','confirmation','gate_pass','rotated_confirmation','duration_seconds')},indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu','mps'],default='mps')
    args=parser.parse_args()
    run(Path(__file__).resolve().parents[2],args.device)
