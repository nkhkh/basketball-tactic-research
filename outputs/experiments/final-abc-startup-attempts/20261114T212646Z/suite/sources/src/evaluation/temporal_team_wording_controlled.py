"""Controlled answer-format x question-wording screen; paired evidence diagnostics.

Fresh Training histories only. Trend cards intentionally supply qualitative gold
meaning: they measure rendering/instruction following, not motion inference.
Numerical delta/endpoint confirmations separately test numerical reasoning.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import re
import shutil
import statistics
import time

from src.data.movement_pairs import file_hash
from src.data.temporal_team import FAMILIES, choose, describe, write
from src.evaluation.temporal_team_wording_score import normalized, parse_segment, scalar_labels

CONFIG='configs/temporal_team_wording_controlled.json'
LABELS={'offense_x':'offensive team centre x coordinate','offense_y':'offensive team centre y coordinate',
        'defense_x':'defensive team centre x coordinate','defense_y':'defensive team centre y coordinate',
        'ball_x':'Ball x coordinate','ball_y':'Ball y coordinate',
        'offense_spread':'offensive team spread','defense_spread':'defensive team spread',
        'ball_offense_distance':'distance from Ball to offensive team centre',
        'ball_defense_distance':'distance from Ball to defensive team centre',
        'team_distance':'distance between the two team centres',
        'ball_mean_speed':'mean Ball speed in later versus earlier window'}
SHORT={'offense_x':'Offensive centre x','offense_y':'Offensive centre y',
       'defense_x':'Defensive centre x','defense_y':'Defensive centre y',
       'ball_x':'Ball x','ball_y':'Ball y','offense_spread':'Offensive spread','defense_spread':'Defensive spread',
       'ball_offense_distance':'Ball-to-offensive-centre distance',
       'ball_defense_distance':'Ball-to-defensive-centre distance',
       'team_distance':'Distance between the two team centres', 'ball_mean_speed':'Later versus earlier mean Ball speed'}


def canonical(case,form):
    groups=defaultdict(list)
    for c in case['claims']:
        key,value=c['quantity'],c['target'];window=c.get('window','Earlier_vs_Later')
        if form=='compact':phrase=key+'='+value
        elif form=='short_sentences':
            word={'negative':'decreases','positive':'increases'}.get(value,value)
            phrase=SHORT[key]+' '+word
        elif key=='ball_mean_speed':phrase='The mean Ball speed in the later window is '+value+' compared with the earlier window'
        else:phrase=describe(key,value)
        groups[window].append(phrase)
    if case['module']!='G3':
        return case['claims'][0]['target'] if form=='compact' else next(iter(groups.values()))[0]+'.'
    return '. '.join(w+': '+'; '.join(values) for w,values in groups.items())+'.'


def question(case,form):
    if form=='direct':return case['question']
    quantities=list(dict.fromkeys(c['quantity'] for c in case['claims']))
    subject=' and '.join(LABELS[q] for q in quantities)
    if case['family']=='ball_speed':return 'Compare the later window mean Ball speed with the earlier window mean Ball speed. What is the change?'
    if case['module']=='G3':return ('Within each overlapping window, compare its own last observation with its own first observation. '
        f'Report the change in {subject}, in Earlier, Middle, Later order. Keep the windows separate.')
    window=case['claims'][0]['window']
    return f'Within the {window.lower()} window, compare the last observation with the first observation. What is the change in {subject}?'


def facts(case,evidence):
    lines=[]
    for c in case['claims']:
        key=c['quantity'];window=c.get('window','Later compared with Earlier')
        unit='feet/second' if key=='ball_mean_speed' else 'feet'
        prefix=f'{window} | {LABELS[key]}'
        if evidence=='trend_cards':
            state={'negative':'down','positive':'up','decreases':'down','increases':'up',
                   'unchanged':'steady','slower':'down','faster':'up','similar':'steady'}[c['target']]
            value='observed within-window trend='+state
        elif evidence=='signed_changes':value=f'last minus first={c["delta"]:+.6f} {unit}; threshold={c["threshold"]:.6f} {unit}'
        else:value=f'first={c["first"]:.6f} {unit}; last={c["last"]:.6f} {unit}; threshold={c["threshold"]:.6f} {unit}'
        lines.append(prefix+' | '+value)
    return '\n'.join(lines)


def prompt(case,qform,aform,evidence):
    system=('Describe observed basketball trajectories. A team centre is its five-player mean position; spread is RMS distance to it. '
        'Earlier, Middle and Later are overlapping windows. Only the requested quantities are supplied. '
        'For numeric evidence, compare last minus first with the supplied threshold: below negative threshold is down; '
        'above positive threshold is up; otherwise steady. Trend cards already state the thresholded qualitative observation; no arithmetic is needed. '
        'For x/y, down/up/steady means negative/positive/unchanged. For distances/spread, it means decreases/increases/unchanged. '
        'For mean speed it means slower/faster/similar. Never infer possession or activity labels. '
        'Answer only the question, without copying numerical values or showing calculations.')
    if aform=='compact':
        guide=('Answer basic questions with one category only. For three-window questions use Earlier: quantity_key=category; ... '
               'Middle: ... Later: ... . Use these requested quantity keys: '+', '.join(dict.fromkeys(c['quantity'] for c in case['claims'])))
    elif aform=='short_sentences':guide=('Use short sentences naming each quantity and its change. For directions say its x/y coordinate decreases, increases, or is unchanged. '
        'For three-window questions use Earlier: ... Middle: ... Later: ... . Include every requested fact, with no calculations.')
    else:guide=('Use full natural-language sentences naming each requested team/Ball quantity and its change. '
        'For direction name negative/positive x/y direction or unchanged; for spread/distances describe decrease/increase/unchanged. '
        'For three-window questions use Earlier: ... Middle: ... Later: ... . Include every requested fact, with no calculations.')
    return system,question(case,qform)+'\n\nObserved facts:\n'+facts(case,evidence)+'\n\nOutput instructions: '+guide


def labels(text,key):
    if key.endswith(('_x','_y')):
        found=set(re.findall(r'\b(?:negative|positive|unchanged)\b',text))
        if not found:found={{'decreases':'negative','increases':'positive','unchanged':'unchanged'}[x] for x in scalar_labels(text)}
        found.update({'down':'negative','up':'positive','steady':'unchanged'}[x] for x in re.findall(r'\b(?:up|down|steady)\b',text))
        return found
    if key=='ball_mean_speed':
        found=set(re.findall(r'\b(?:slower|faster|similar)\b',text))
        if re.search(r'\bunchanged\b|\bsame speed\b',text):found.add('similar')
        found.update({'down':'slower','up':'faster','steady':'similar'}[x] for x in re.findall(r'\b(?:up|down|steady)\b',text))
        return found
    found=scalar_labels(text)
    found.update({'down':'decreases','up':'increases','steady':'unchanged'}[x] for x in re.findall(r'\b(?:up|down|steady)\b',text))
    return found


def parsed_section(text):
    parsed=parse_segment(text)
    def plain(value):
        return re.sub(r'\s+',' ',re.sub(r'\b(?:the|a)\b',' ',value.lower().replace('-',' '))).strip()
    for clause in re.split(r'[.;\n]',text):
        gloss=set(re.findall(r'\b(?:up|down|steady)\b',clause.lower()))
        if gloss:
            for key in LABELS:
                if any(plain(alias) in plain(clause) for alias in (LABELS[key],SHORT[key])):
                    values={next(iter(labels(v,key))) for v in gloss}
                    value=next(iter(values)) if len(values)==1 else 'AMBIGUOUS'
                    parsed[key]=value if key not in parsed or parsed[key]==value else 'AMBIGUOUS'
    if re.search(r'\bball\b',text,re.I) and re.search(r'\bspeed\b',text,re.I):
        values=labels(text.lower(),'ball_mean_speed')
        if values:parsed['ball_mean_speed']=next(iter(values)) if len(values)==1 else 'AMBIGUOUS'
    for key in LABELS:
        for match in re.finditer(r'\b'+re.escape(key)+r'\s*=\s*(negative|positive|unchanged|decreases|increases|slower|faster|similar|up|down|steady)\b',text.lower()):
            value=match[1]
            if value in ('up','down','steady'):value=next(iter(labels(value,key)))
            if key in parsed and parsed[key]!=value:parsed[key]='AMBIGUOUS'
            else:parsed[key]=value
    return parsed


def evaluate(answer,case,form,cap=False):
    expected={(c.get('window','Earlier_vs_Later'),c['quantity']):c['target'] for c in case['claims']}
    text=normalized(answer);order=True;complete=True
    if case['module']=='G3':
        markers=list(re.finditer(r'\b(earlier|middle|later)(?:\s+window)?\s*[:=-]',answer,re.I))
        names=[m[1].title() for m in markers];complete=set(names)=={'Earlier','Middle','Later'}
        order=names==['Earlier','Middle','Later'];pred={}
        for i,m in enumerate(markers):
            section=answer[m.end():markers[i+1].start() if i+1<len(markers) else len(answer)]
            for key,value in parsed_section(section).items():
                slot=(m[1].title(),key)
                pred[slot]='AMBIGUOUS' if slot in pred and pred[slot]!=value else value
    else:
        parsed=parsed_section(answer);window=next(iter(expected))[0]
        pred={(window,key):value for key,value in parsed.items()}
        if not pred:
            key=case['claims'][0]['quantity'];values=labels(text,key)
            if values:pred={(window,key):next(iter(values)) if len(values)==1 else 'AMBIGUOUS'}
    correct=sum(pred.get(k)==v for k,v in expected.items())
    # Form compliance is separate from semantic truth. Compact output must use
    # the requested canonical categories/keys; prose permits recognized wording.
    if form=='compact':
        if case['module']!='G3':
            key=case['claims'][0]['quantity']
            options=('negative','positive','unchanged') if key.endswith(('_x','_y')) else ('slower','faster','similar') if key=='ball_mean_speed' else ('decreases','increases','unchanged')
            compliant=text in options
        else:
            rest=re.sub(r'\b(?:earlier|middle|later)(?:\s+window)?\s*[:=-]','',text)
            for key in LABELS:
                options='negative|positive|unchanged' if key.endswith(('_x','_y')) else 'slower|faster|similar' if key=='ball_mean_speed' else 'decreases|increases|unchanged'
                rest=re.sub(r'\b'+re.escape(key)+r'\s*=\s*(?:'+options+r')\b','',rest)
            compliant=not re.sub(r'[\s,;.\-]','',rest) and complete and order
    else:
        compliant=bool(parsed_section(answer)) and '=' not in answer and not re.search(r'\d',answer) and complete and order
    semantic_correct=pred==expected and order and complete and not cap
    return {'all_facts_correct':pred==expected and order and complete and not cap,
            'format_compliant':compliant and not cap,'usable_answer':semantic_correct and compliant,
            'claim_f1':2*correct/(len(expected)+len(pred)) if expected or pred else 0,
            'correct_claims':correct,'expected_claims':len(expected),'parsed_claims':len(pred),
            'window_order_correct':order,'windows_complete':complete,'cap_hit':cap,
            'exact_target':text==normalized(canonical(case,form)) and not cap,
            'parsed':[{'window':w,'quantity':k,'value':v} for (w,k),v in pred.items()]}


def load_rows(path):
    with gzip.open(path,'rt') as f:return list(map(json.loads,f))


def prepare(root):
    root=Path(root);cfg=json.loads((root/CONFIG).read_text());out=root/'outputs/alignment'/cfg['run_name']
    if out.exists():raise FileExistsError('Preserve controlled study; use --run --resume')
    inventory=root/'outputs/alignment'/cfg['inventory'];old=root/'outputs/alignment'/cfg['prior_wording']
    candidates=load_rows(inventory/'full.Training.jsonl.gz');budget=load_rows(inventory/'budget3000.Training.jsonl.gz')
    banned={q['scene_id'] for q in budget};intervals=defaultdict(list)
    old_cases=json.loads((old/'cases.json').read_text())
    for c in old_cases:
        gid,start,_=c['scene_id'].split(':');intervals[gid].append((int(start),int(start)+50))
    prior_overlap=json.loads((root/'outputs/alignment/alignment-v2-temporal-team-preparation-2026-10-29/prior_reader_overlap.json').read_text())
    for path,h in prior_overlap['prior_reader_json_sources'].items():
        assert file_hash(root/path)==h
        for value in set(re.findall(r'\d{6}:\d+:h10',(root/path).read_text())):
            gid,start,_=value.split(':');intervals[gid].append((int(start),int(start)+27))
    available=[]
    for c in candidates:
        gid,start,_=c['scene_id'].split(':');start=int(start)
        if c['scene_id'] not in banned and not any(start<=b and start+50>=a for a,b in intervals[gid]):available.append(c)
    cases=[];used=set();allocation=[]
    # Rich patterns first; then exactly balanced basic target categories.
    for stage,count in [('screen',cfg['screen_per_family']),('confirmation',cfg['confirmation_per_family'])]:
        for module in ('G3','G2','G1'):
            for family in FAMILIES[module]:
                pool=[c for c in available if c['family']==family]
                if module=='G3':chosen=choose(pool,count,used,'controlled42'+stage+family)
                else:
                    chosen=[]
                    for target in sorted({c['claims'][0]['target'] for c in pool}):
                        chosen.extend(choose([c for c in pool if c['claims'][0]['target']==target],count//3,used,'controlled42'+stage+family+target))
                assert len(chosen)==count
                cases.extend({**c,'study_stage':stage,'case_id':c['scene_id']+':'+family} for c in chosen)
                allocation.append({'stage':stage,'module':module,'family':family,'count':len(chosen),
                    'patterns':dict(Counter(c['pattern'] for c in chosen)),'games':dict(Counter(c['game_id'] for c in chosen))})
    assert len(cases)==378 and len({c['scene_id'] for c in cases})==378
    assert all(c['partition']=='Training' and c['scene_id'] not in banned for c in cases)
    from transformers import AutoTokenizer
    language=json.loads((root/cfg['model_config']).read_text());tokenizer=AutoTokenizer.from_pretrained(root/language['local_snapshot'],local_files_only=True)
    token_lengths={}
    for form in cfg['answer_forms']:
        for c in cases:
            target=canonical(c,form);assert evaluate(target,c,form)['all_facts_correct'],(form,c['family'],target)
        token_lengths[form]={m:statistics.mean(len(tokenizer.encode(canonical(c,form),add_special_tokens=False))+1 for c in cases if c['module']==m and c['study_stage']=='screen') for m in FAMILIES}
    paths=[root/CONFIG,Path(__file__),root/'src/evaluation/temporal_team_wording_score.py',root/'src/data/temporal_team.py',
           root/cfg['model_config'],root/'src/models/language_v2.py',inventory/'full.Training.jsonl.gz',inventory/'budget3000.Training.jsonl.gz',
           old/'cases.json',root/'outputs/checkpoints/encoders/movement-epoch-277-v1/encoder.pt',
           root/'outputs/checkpoints/alignment/alignment-v2-cumulative-qwen1.7b-nonthinking-2026-10-28/stage5/epoch4.pt',
           root/'outputs/checkpoints/alignment/alignment-v1-relationships-2026-10-25/connector.pt']
    out.mkdir(parents=True)
    write(out/'protocol.json',{'config':cfg,'locked_before_inference':True,'source_hashes':{str(p.relative_to(root)):file_hash(p) for p in paths},
        'target_token_means':token_lengths,'all1134_canonical_target_parser_checks_passed':True,
        'case_design':'162fresh screen histories,216fresh confirmation histories; all raw51-frame intervals disjoint from108prior temporal cases and recorded prior H10 reader intervals; excludes fixed3000budget histories.',
        'trend_cards_scope':'Oracle thresholded trend meanings intentionally supplied; rendering/instruction-following control, NOT numerical reasoning, motion inference or embedding alignment.',
        'evidence_diagnostics':'Paired signed changes remove subtraction; endpoints require subtraction. Both still require threshold handling. Never use either facts pathway in embedding training.',
        'selection_scope':'Per-module practical reader/rendering choice, not proof of optimal MLP supervision or activity benefit.',
        'new_training_reservation':'These378histories occur in the full inventory, but not in the fixed3000budget. Exclude them from any later full-data training export if preserving this reader reservation.',
        'parser_limits':'Conservative fixed parser; counts recognized partial-window claims even if incomplete. Unknown paraphrases unscored; exact target and caps reported separately.'})
    write(out/'cases.json',cases);write(out/'allocation.json',allocation)
    for p in paths[:6]:
        dest=out/'sources'/p.relative_to(root);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    write(out/'reservation.json',{'scene_ids':sorted(used),'excluded_from_budget3000':True,'partition':'Training'})
    print('CONTROLLED_WORDING_PREPARED',len(cases),'histories; cap1620generations',flush=True)


def summary(rows):
    families=sorted({r['family'] for r in rows})
    by={f:{'count':sum(r['family']==f for r in rows),
           'accuracy':statistics.mean(r['score']['all_facts_correct'] for r in rows if r['family']==f),
           'claim_f1':statistics.mean(r['score']['claim_f1'] for r in rows if r['family']==f)} for f in families}
    return {'count':len(rows),'family_macro_accuracy':statistics.mean(v['accuracy'] for v in by.values()),
            'usable_accuracy':statistics.mean(r['score']['usable_answer'] for r in rows),
            'usable_correct':sum(r['score']['usable_answer'] for r in rows),
            'format_compliant':sum(r['score']['format_compliant'] for r in rows),
            'family_macro_claim_f1':statistics.mean(v['claim_f1'] for v in by.values()),
            'fully_correct':sum(r['score']['all_facts_correct'] for r in rows),
            'exact_target_correct':sum(r['score']['exact_target'] for r in rows),
            'caps':sum(r['cap_hit'] for r in rows),'by_family':by}


def selection(rows,cfg,protocol):
    winners={};metrics={}
    combos=list(itertools.product(cfg['question_forms'],cfg['answer_forms']))
    for module in FAMILIES:
        scores={q+'__'+a:summary([r for r in rows if r['module']==module and r['question_form']==q and r['answer_form']==a]) for q,a in combos}
        winner=max(combos,key=lambda pair:(scores['__'.join(pair)]['usable_accuracy'],scores['__'.join(pair)]['family_macro_accuracy'],
            scores['__'.join(pair)]['family_macro_claim_f1'],-scores['__'.join(pair)]['caps'],
            -protocol['target_token_means'][pair[1]][module],-combos.index(pair)))
        winners[module]={'question_form':winner[0],'answer_form':winner[1]};metrics[module]=scores
    return {'winners':winners,'screen_metrics':metrics,'locked_before_confirmation':True}


def run(root,resume=False):
    import torch
    from transformers import GenerationConfig
    from src.models.language_v2 import load_frozen_v2_language
    root=Path(root);cfg=json.loads((root/CONFIG).read_text());out=root/'outputs/alignment'/cfg['run_name']
    protocol=json.loads((out/'protocol.json').read_text());assert protocol['config']==cfg
    for p,h in protocol['source_hashes'].items():assert file_hash(root/p)==h,p
    if (out/'complete.json').exists():raise FileExistsError('Completed study; use saved-only report')
    cases=json.loads((out/'cases.json').read_text());path=out/'answers.json'
    rows=json.loads(path.read_text()) if path.exists() else []
    if rows and not resume:raise FileExistsError('Partial answers; use --resume')
    torch.set_num_threads(4);torch.manual_seed(42)
    tokenizer,model,language=load_frozen_v2_language(root,'mps');tokenizer.padding_side='left'
    versions=[p._version for p in model.parameters()]
    generation=GenerationConfig(max_new_tokens=cfg['decoding']['max_new_tokens'],do_sample=False,use_cache=True,
        eos_token_id=model.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id)
    eos=generation.eos_token_id;eos={eos} if isinstance(eos,int) else set(eos);started=time.perf_counter()
    def generate(selected,qform,aform,evidence,forms=None):
        jobs=[]
        for c in selected:
            q,a=(qform,aform) if forms is None else (forms[c['module']]['question_form'],forms[c['module']]['answer_form'])
            jobs.append((c,q,a))
        for start in range(0,len(jobs),4):
            batch=jobs[start:start+4]
            identities=[(c['case_id'],q,a,evidence) for c,q,a in batch]
            previous=[any((r['case_id'],r['question_form'],r['answer_form'],r['evidence'])==identity for r in rows) for identity in identities]
            if any(previous):assert all(previous),'Partial batch';continue
            prompts=[]
            for c,q,a in batch:
                system,user=prompt(c,q,a,evidence)
                prompts.append(tokenizer.apply_chat_template([{'role':'system','content':system},{'role':'user','content':user}],
                    tokenize=False,add_generation_prompt=True,enable_thinking=False))
            inputs=tokenizer(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to('mps');then=time.perf_counter()
            with torch.inference_mode():outputs=model.generate(**inputs,generation_config=generation,use_model_defaults=False)
            elapsed=time.perf_counter()-then
            for index,((c,q,a),ids,ptext) in enumerate(zip(batch,outputs,prompts)):
                tokens=ids[inputs['input_ids'].shape[1]:].tolist();end=next((i for i,t in enumerate(tokens) if t in eos),len(tokens))
                cap=end==len(tokens) and len(tokens)>=cfg['decoding']['max_new_tokens']
                answer=tokenizer.decode(tokens[:end],skip_special_tokens=True).strip()
                rows.append({'case_id':c['case_id'],'scene_id':c['scene_id'],'family':c['family'],'module':c['module'],
                    'stage':c['study_stage'],'question_form':q,'answer_form':a,'evidence':evidence,'answer':answer,
                    'target':canonical(c,a),'score':evaluate(answer,c,a,cap),'cap_hit':cap,
                    'generated_token_ids':tokens[:end+int(end<len(tokens))],'generated_tokens':end+int(end<len(tokens)),
                    'input_tokens':int(inputs['attention_mask'][index].sum()),'prompt_sha256':hashlib.sha256(ptext.encode()).hexdigest(),
                    'batch_seconds':elapsed,'batch_size':len(batch)})
            assert len(rows)<=cfg['maximum_generations']
            tmp=path.with_suffix('.tmp');write(tmp,rows);tmp.replace(path)
            print('CONTROLLED_WORDING',batch[0][0]['study_stage'],evidence,qform,aform,min(start+4,len(jobs)),len(jobs),'saved',len(rows),flush=True)
            del inputs,outputs;torch.mps.empty_cache()
    screen=[c for c in cases if c['study_stage']=='screen'];confirm=[c for c in cases if c['study_stage']=='confirmation']
    for q,a in itertools.product(cfg['question_forms'],cfg['answer_forms']):generate(screen,q,a,'trend_cards')
    locked=selection([r for r in rows if r['stage']=='screen'],cfg,protocol)
    if (out/'locked_selection.json').exists():assert json.loads((out/'locked_selection.json').read_text())==locked
    else:write(out/'locked_selection.json',locked)
    print('CONTROLLED_SELECTION',json.dumps(locked['winners']),flush=True)
    for evidence in cfg['confirmation_evidence']:generate(confirm,'selected','selected',evidence,locked['winners'])
    assert len(rows)==1620
    assert versions==[p._version for p in model.parameters()]
    assert not model.training and all(not p.requires_grad and p.grad is None for p in model.parameters())
    for p,h in protocol['source_hashes'].items():assert file_hash(root/p)==h,p
    metrics={e:{m:summary([r for r in rows if r['stage']=='confirmation' and r['evidence']==e and r['module']==m]) for m in FAMILIES} for e in cfg['confirmation_evidence']}
    write(out/'results.json',{'status':'COMPLETE_NO_TRAINING','winners':locked['winners'],'confirmation':metrics,
        'generations':len(rows),'duration_this_process_seconds':time.perf_counter()-started,
        'model':language,'frozen_unchanged':True,'original_sources_preserved':True,'optimizer_steps':0,
        'validation_evaluated':False,'testing_evaluated':False})
    write(out/'complete.json',{'status':'complete','generations':len(rows),'optimizer_steps':0})
    print('CONTROLLED_WORDING_COMPLETE',json.dumps(metrics),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',action='store_true');parser.add_argument('--resume',action='store_true');args=parser.parse_args();root=Path(__file__).resolve().parents[2]
    if args.prepare:prepare(root)
    if args.run:run(root,args.resume)
