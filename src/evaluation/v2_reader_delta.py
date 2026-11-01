"""One locked paired endpoint/delta diagnostic on90new Training histories."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import time
import torch
from transformers import GenerationConfig
from src.data.alignment_ball_extension import extension_records
from src.data.alignment_text import NAMES
from src.data.movement_pairs import file_hash
from src.models.language_v2 import load_frozen_v2_language
from src.evaluation.v2_reader_review import score_rows


def run(root):
    source=root/'outputs/alignment/alignment-v2-qwen1.7b-reader-2026-10-28/results.json'
    previous=json.loads(source.read_text());used={r['sample_id'] for r in previous['answers']}
    rows=extension_records(root,2)['Training'];cases=[]
    for family in ('x_direction','y_direction','separation','ball_movement','player_ball'):
        for axis in ((0,1) if family=='ball_movement' else (None,)):
            eligible=[r for r in rows if r['kind']==family and (axis is None or r['axis']==axis)]
            for target in eligible[0]['options']:
                bucket=[r for r in eligible if r['target']==target and r['sample_id'] not in used]
                bucket.sort(key=lambda r:hashlib.sha256(f"v2-delta-42:{family}:{axis}:{r['sample_id']}".encode()).hexdigest())
                for r in bucket[:5]:
                    used.add(r['sample_id']);xy=r['input_xy'];objects=r['objects']
                    if len(objects)==2:
                        a,b=objects;start=math.dist(xy[0][a],xy[0][b]);end=math.dist(xy[-1][a],xy[-1][b])
                        description=f'Planar distance between {NAMES[a]} and {NAMES[b]}'
                    else:
                        dimension=axis if family=='ball_movement' else (0 if family=='x_direction' else 1)
                        obj=objects[0];start=xy[0][obj][dimension];end=xy[-1][obj][dimension]
                        description=f'{NAMES[obj]} {"xy"[dimension]} coordinate'
                    delta=end-start
                    displayed=round(delta,6)
                    label=r['options'][2] if abs(displayed)<=.5 else r['options'][0] if displayed< -1 else r['options'][1] if displayed>1 else None
                    assert label==target
                    cases.append({'sample_id':r['sample_id'],'game_id':r['game_id'],'family':family,'axis':axis,'target':target,
                        'options':r['options'],'question':r['question'],
                        'endpoint_prompt':f'{description} (feet): initial {start:.6f}; final {end:.6f}.\n'+r['question'],
                        'delta_prompt':f'Net change in {description} (final minus initial), feet: {delta:.6f}.\n'+r['question']})
    assert len(cases)==90 and len({r['sample_id'] for r in cases})==90
    assert not {r['sample_id'] for r in cases}&{r['sample_id'] for r in previous['answers']}
    out=root/'outputs/alignment/alignment-v2-qwen1.7b-reader-delta-2026-10-28'
    if out.exists():raise FileExistsError('Preserve diagnostic')
    out.mkdir(parents=True)
    protocol={'source_sha256':file_hash(source),'cases':cases,'no_validation_or_testing':True,
        'system':previous['protocol']['system'],'generation':'greedy max32,non-thinking,exactly same system/question across formats',
        'selection':'v2-delta-42 hash,5perclass; Ball also5peraxis/class; all90IDs exclude earlier144',
        'formats':['endpoint','delta'],'no_adaptive_format_search':True,
        'purpose':'Paired diagnosis of arithmetic versus label rules; delta is a privileged computed fact, never an embedding hint or activity label',
        'gate':'Per format EACH family>=90% strict and EACH class>=80%; development heuristic'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    torch.set_num_threads(2);tokenizer,llm,config=load_frozen_v2_language(root,'mps')
    versions=[p._version for p in llm.parameters()];answers=[];started=time.perf_counter()
    eos=llm.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
    with torch.no_grad():
        for i,c in enumerate(cases):
            for style in ('endpoint','delta'):
                prompt=tokenizer.apply_chat_template([{'role':'system','content':protocol['system']},
                    {'role':'user','content':c[style+'_prompt']}],tokenize=True,add_generation_prompt=True,
                    enable_thinking=False,return_tensors='pt').to(llm.device)
                output=llm.generate(input_ids=prompt,attention_mask=torch.ones_like(prompt),do_sample=False,use_model_defaults=False,
                    generation_config=GenerationConfig(max_new_tokens=32,do_sample=False,use_cache=True,
                    eos_token_id=llm.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id))
                ids=output[0,prompt.shape[1]:];text=tokenizer.decode(ids,skip_special_tokens=True).strip()
                word=text.lower().rstrip('.').strip();mentions={a for a in c['options'] if re.search(r'\b'+re.escape(a)+r'\b',word)}
                answers.append({**c,'format':style,'generated':text,'strict_correct':word==c['target'],
                    'meaning_correct':mentions=={c['target']},'tokens':len(ids),'hit_cap':len(ids)==32 and int(ids[-1]) not in eos})
            if (i+1)%15==0:print('Paired endpoint/delta',i+1,'/90',flush=True)
    metrics={style:score_rows([r for r in answers if r['format']==style]) for style in ('endpoint','delta')}
    gates={style:all(m['strict_accuracy']>=.9 and all(v['correct']/v['count']>=.8 for v in m['by_target'].values())
        for m in values.values()) for style,values in metrics.items()}
    assert versions==[p._version for p in llm.parameters()]
    assert all(not p.requires_grad and p.grad is None for p in llm.parameters())
    result={'status':'complete','model_id':config['model_id'],'revision':config['revision'],'protocol':{k:v for k,v in protocol.items() if k!='cases'},
        'metrics':metrics,'gate':gates,'answers':answers,'optimizer_steps':0,'frozen_unchanged':True,
        'duration_seconds':time.perf_counter()-started,'source_sha256':file_hash(Path(__file__)),
        'limits':'Post-failure single locked diagnostic with paired formats and fresh Training IDs; same games/possible nearby windows. '
        'Calculated delta is privileged text evidence; no projected-embedding or activity performance measured. No further prompt search followed.'}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'metrics':metrics,'gate':gates},indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');a=p.parse_args()
    if not a.run:raise ValueError('Explicit --run required')
    run(Path(__file__).resolve().parents[2])
