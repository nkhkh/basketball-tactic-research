"""Locked Training-only short-answer reader check; no alignment updates."""
from collections import Counter
import hashlib
import json
import math
import re
import time
import torch
from transformers import GenerationConfig
from src.data.alignment_ball_extension import extension_records
from src.data.alignment_text import NAMES


def fixtures(root):
    rows=extension_records(root,2)['Training']
    cases=[]
    groups=[(f,axis) for f in ('x_direction','y_direction','separation','ball_movement','player_ball')
            for axis in ((0,1) if f=='ball_movement' else (None,))]
    used=set()
    for family,axis in groups:
        eligible=[r for r in rows if r['kind']==family and (axis is None or r['axis']==axis)]
        for target in eligible[0]['options']:
            bucket=[r for r in eligible if r['target']==target and r['sample_id'] not in used]
            bucket.sort(key=lambda r:hashlib.sha256(f"v2-reader-42:{family}:{axis}:{r['sample_id']}".encode()).hexdigest())
            assert len(bucket)>=8
            for j,row in enumerate(bucket[:8]):
                used.add(row['sample_id']);xy=row['input_xy']
                if len(row['objects'])==2:
                    a,b=row['objects'];start=math.dist(xy[0][a],xy[0][b]);end=math.dist(xy[-1][a],xy[-1][b])
                    facts=f'{NAMES[a]} to {NAMES[b]} planar distance (feet): initial {start:.6f}; final {end:.6f}.'
                else:
                    obj=row['objects'][0]
                    dimension=axis if family=='ball_movement' else (0 if family=='x_direction' else 1)
                    start=xy[0][obj][dimension];end=xy[-1][obj][dimension]
                    facts=f'{NAMES[obj]} {"xy"[dimension]} coordinate (feet): initial {start:.6f}; final {end:.6f}.'
                delta=round(end,6)-round(start,6)
                displayed=(row['options'][2] if abs(delta)<=.5 else row['options'][0] if delta< -1 else row['options'][1] if delta>1 else None)
                assert displayed==target
                cases.append({'sample_id':row['sample_id'],'game_id':row['game_id'],'partition':'Training',
                    'split':'screen' if j<3 else 'confirm','family':family,'axis':axis,'target':target,
                    'options':row['options'],'prompt':facts+'\n'+row['question'],'question':row['question'],
                    'numeric_facts':{'initial':start,'final':end}})
    assert len(cases)==144 and len(used)==144
    assert Counter(c['split'] for c in cases)=={'screen':54,'confirm':90}
    return cases


def summarize(cases):
    result={}
    for family in sorted({r['family'] for r in cases}):
        rows=[r for r in cases if r['family']==family]
        by_target={t:{'correct':sum(r['strict_correct'] for r in rows if r['target']==t),
            'count':sum(r['target']==t for r in rows)} for t in rows[0]['options']}
        accuracy=sum(r['strict_correct'] for r in rows)/len(rows)
        result[family]={'correct':sum(r['strict_correct'] for r in rows),'count':len(rows),'accuracy':accuracy,
            'meaning_accuracy':sum(r['meaning_correct'] for r in rows)/len(rows),'by_target':by_target,
            'pass':accuracy>=.9 and all(v['correct']/v['count']>=.8 for v in by_target.values())}
    return result


def run(root,out,tokenizer,llm,language_config):
    out.mkdir(parents=True,exist_ok=False)
    cases=fixtures(root)
    protocol={'model_id':language_config['model_id'],'revision':language_config['revision'],
        'dtype':'float32','attention':'eager','enable_thinking':False,'generation':'greedy max8; no sampling',
        'system':'Answer the observed-coordinate question using only the requested answer word.',
        'source':'Original V1 and audited Ball selections; only encoder-observed H10 Training facts',
        'selection':'Fixed hash rank v2-reader-42,3screen+5confirmation per class; Ball also split by axis',
        'screening_formats':1,'prompt_selection':'None: one fixed wording; no adaptive prompt search',
        'gate':'Separate confirmation >=90% overall in EACH family and>=80% EACH target class; development heuristic',
        'no_optimizer_or_validation_or_testing':True,'cases':cases}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    versions=[p._version for p in llm.parameters()]
    answers=[];started=time.perf_counter()
    with torch.no_grad():
        for split in ('screen','confirm'):
            for c in [r for r in cases if r['split']==split]:
                prompt=tokenizer.apply_chat_template([{'role':'system','content':protocol['system']},
                    {'role':'user','content':c['prompt']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                ids=tokenizer(prompt,add_special_tokens=False,return_tensors='pt')['input_ids'].to(llm.device)
                t=time.perf_counter()
                output=llm.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,use_model_defaults=False,
                    generation_config=GenerationConfig(max_new_tokens=8,do_sample=False,use_cache=True,
                    eos_token_id=llm.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id))
                generated=output[0,ids.shape[1]:]
                text=tokenizer.decode(generated,skip_special_tokens=True).strip()
                normalized=text.lower().rstrip('.').strip()
                mentions={a for a in c['options'] if re.search(r'\b'+re.escape(a)+r'\b',normalized)}
                row={**c,'generated':text,'strict_correct':normalized==c['target'],
                    'meaning_correct':mentions=={c['target']},'tokens':len(generated),'seconds':time.perf_counter()-t}
                answers.append(row)
                if len(answers)%18==0:
                    (out/'answers.json').write_text(json.dumps(answers,indent=2)+'\n')
                    print('Reader:',len(answers),'/144',flush=True)
            metrics=summarize([r for r in answers if r['split']==split])
            (out/f'{split}.json').write_text(json.dumps(metrics,indent=2)+'\n')
            print(split,json.dumps(metrics),flush=True)
    assert versions==[p._version for p in llm.parameters()]
    assert all(not p.requires_grad and p.grad is None for p in llm.parameters())
    confirm=summarize([r for r in answers if r['split']=='confirm'])
    report={'status':'complete','protocol':{k:v for k,v in protocol.items() if k!='cases'},'answers':answers,
        'screen':summarize([r for r in answers if r['split']=='screen']),'confirmation':confirm,
        'pass':all(m['pass'] for m in confirm.values()),'duration_seconds':time.perf_counter()-started,
        'limits':'One fixed greedy format, small samples, reused Training games; screen/confirm IDs disjoint but nearby windows possible. Not an activity or alignment score.'}
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    import argparse
    from pathlib import Path
    from src.models.language_v2 import load_frozen_v2_language
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:raise ValueError('Explicit --run required')
    root=Path(__file__).resolve().parents[2]
    out=root/'outputs/alignment/alignment-v2-qwen1.7b-reader-2026-10-28'
    if out.exists():raise FileExistsError('Preserve reader check')
    torch.set_num_threads(2)
    tokenizer,llm,config=load_frozen_v2_language(root,'mps')
    result=run(root,out,tokenizer,llm,config)
    print('READER_GATE',result['pass'],flush=True)
