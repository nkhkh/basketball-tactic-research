"""Bounded Training-only frozen Qwen reader screen and locked confirmation."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import statistics
import time

from src.data.movement_pairs import file_hash
from src.data.temporal_team import write
from src.evaluation.temporal_team_wording_score import score

CONFIG='configs/alignment_v2_temporal_team_wording.json'


def explicit_question(case):
    family=case['family']
    if case['module']=='G1':
        subject,axis=family.rsplit('_',1)
        subject={'offense':'offensive team centre','defense':'defensive team centre','ball':'Ball'}[subject]
        window=case['claims'][0]['window'].lower()
        return (f'Look only at the {window} window. From its first to its last observation, does the '
                f'{subject} {axis} coordinate decrease, increase, or stay approximately the same? '
                'Reply negative for decrease, positive for increase, or unchanged.')
    if case['module']=='G2':
        if family=='ball_speed':
            return ('Compare the mean Ball speed of the later window with that of the earlier window. '
                    'Reply slower, faster, or similar, using the stated speed threshold.')
        subject={'offense_spread':'offensive team spread','defense_spread':'defensive team spread',
                 'ball_offense_distance':'distance from the Ball to the offensive team centre',
                 'ball_defense_distance':'distance from the Ball to the defensive team centre',
                 'team_distance':'distance between the offensive and defensive team centres'}[family]
        window=case['claims'][0]['window'].lower()
        return (f'Look only at the {window} window. Compare the {subject} at its last observation with '
                'its first observation. Reply decreases, increases, or unchanged, using the stated threshold.')
    subject={'offense_motion_spread':'the offensive team centre x-direction and offensive team spread',
             'defense_motion_spread':'the defensive team centre x-direction and defensive team spread',
             'ball_motion':'the Ball x-direction and Ball y-direction',
             'ball_offense_sequence':'the distance from the Ball to the offensive team centre',
             'ball_defense_sequence':'the distance from the Ball to the defensive team centre',
             'team_distance_sequence':'the distance between the two team centres'}[family]
    return (f'For each overlapping window, compare its own last observation with its own first observation. '
            f'Describe {subject}. Give Earlier, Middle, and Later clauses in that order, naming the quantity '
            'and stating its change within each window. Do not compare endpoints from different windows.')


def facts_text(case,style):
    labels={'offense_x':'offensive team centre x coordinate','offense_y':'offensive team centre y coordinate',
            'defense_x':'defensive team centre x coordinate','defense_y':'defensive team centre y coordinate',
            'ball_x':'Ball x coordinate','ball_y':'Ball y coordinate',
            'offense_spread':'offensive team spread','defense_spread':'defensive team spread',
            'ball_offense_distance':'distance from Ball to offensive team centre',
            'ball_defense_distance':'distance from Ball to defensive team centre',
            'team_distance':'distance between the two team centres'}
    lines=['Window | Quantity | First | Last / mean speed','---|---|---:|---:'] if style=='table_original_qa' else []
    for window in case['reader_only_numeric_facts']:
        name=window['window']
        for key,value in window['quantities'].items():
            if style=='table_original_qa':
                first,last=(f'{value[0]:.6f}',f'{value[1]:.6f}') if isinstance(value,list) else ('mean',f'{value:.6f}')
                lines.append(f'{name} | {key} | {first} | {last}')
            elif isinstance(value,list):
                lines.append(f'{name} window: {labels[key]}, first={value[0]:.6f} feet, last={value[1]:.6f} feet.')
            else:
                lines.append(f'{name} window: mean Ball speed={value:.6f} feet/second.')
    return '\n'.join(lines)


def prepare(root):
    root=Path(root);cfg=json.loads((root/CONFIG).read_text());out=root/'outputs/alignment'/cfg['run_name']
    if out.exists():raise FileExistsError('Preserve wording study; use --run --resume')
    prior=root/'outputs/alignment'/cfg['preparation'];cases=json.loads((prior/'reader_cases.json').read_text())['cases']
    source_requests=[json.loads(line) for line in (prior/'reader_requests.jsonl').read_text().splitlines()]
    assert len(cases)==108 and all(c['partition']=='Training' for c in cases)
    assert len({c['scene_id'] for c in cases})==108
    assert sum(c['probe_stage']=='screen' for c in cases)==36 and sum(c['probe_stage']=='confirmation' for c in cases)==72
    reserved=json.loads((root/'outputs/alignment/alignment-v2-temporal-team-inventory-2026-10-29/reader_reservation.json').read_text())
    assert {c['scene_id'] for c in cases}==set(reserved['scene_ids'])
    assert all(score(c['answer'],c)['all_facts_correct'] for c in cases)
    base_system=source_requests[0]['system']
    system=base_system+(' For direction questions reply only negative, positive, or unchanged. '
        'For distance or spread questions reply only decreases, increases, or unchanged. '
        'For speed questions reply only slower, faster, or similar. '
        'For detailed descriptions use exactly three labelled parts: Earlier: ... Middle: ... Later: ... '
        'Use full sentences that name the requested Ball/team quantity and its direction or change. '
        'Give only the requested facts, without calculations or extra commentary.')
    requests=[]
    for c in cases:
        for style in cfg['candidates']:
            question=c['question'] if style=='table_original_qa' else explicit_question(c)
            user=facts_text(c,style)+'\n\n'+question
            if c['module']=='G3':assert c['answer'] not in user
            requests.append({'case_id':c['scene_id']+':'+c['family'],'stage':c['probe_stage'],'style':style,
                             'system':system,'user':user,'question':question})
    source_paths=[root/CONFIG,Path(__file__),root/'src/evaluation/temporal_team_wording_score.py',
                  root/'src/models/language_v2.py',root/cfg['model_config'],prior/'reader_cases.json',
                  prior/'reader_requests.jsonl',prior/'prior_reader_overlap.json',
                  root/'outputs/llm_setup/qwen3-1.7b-2026-10-28/setup.json',
                  root/'outputs/checkpoints/encoders/movement-epoch-277-v1/encoder.pt',
                  root/'outputs/checkpoints/alignment/alignment-v1-relationships-2026-10-25/connector.pt',
                  root/'outputs/checkpoints/alignment/alignment-v2-cumulative-qwen1.7b-nonthinking-2026-10-28/stage5/epoch4.pt']
    hashes={str(p.relative_to(root)):file_hash(p) for p in source_paths}
    out.mkdir(parents=True)
    protocol={'status':'LOCKED_BEFORE_INFERENCE','config':cfg,'source_hashes':hashes,
              'scoring':'Fixed conservative parser: explicit quantity/role/window matching; unsupported paraphrases remain unscored. Exact canonical correctness secondary.',
              'inference_input':'Numerical endpoint/mean-speed text for reader diagnosis only; never copied into MLP embedding inputs.',
              'facts_matched_across_styles':True,'gold_answers_generated_by_llm':False,
              'prior_reader_overlap':json.loads((prior/'prior_reader_overlap.json').read_text()),
              'limitations':'36 paired screen cases;72confirmation cases,4/family. Same Training games,14reader scenes overlap known earlier reader timestamps. No statistical reliability or embedding alignment guarantee.'}
    write(out/'protocol.json',protocol);write(out/'cases.json',cases);write(out/'requests.json',requests)
    for p in source_paths[:5]:
        dest=out/'sources'/p.relative_to(root);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    print('Wording protocol locked;144maximum generations; no inference yet.',flush=True)


def summary(rows):
    if not rows:return {}
    modules=sorted({r['module'] for r in rows});f1=statistics.mean(
        statistics.mean(r['score']['claim_f1'] for r in rows if r['module']==m) for m in modules)
    return {'count':len(rows),'macro_module_claim_f1':f1,
            'all_facts_correct':sum(r['score']['all_facts_correct'] for r in rows),
            'all_facts_accuracy':statistics.mean(r['score']['all_facts_correct'] for r in rows),
            'strict_canonical_correct':sum(r['score']['strict_canonical_correct'] for r in rows),
            'cap_hits':sum(r['hit_cap'] for r in rows),'mean_generated_tokens':statistics.mean(r['generated_tokens'] for r in rows),
            'by_module':{m:{'count':sum(r['module']==m for r in rows),
                            'claim_f1':statistics.mean(r['score']['claim_f1'] for r in rows if r['module']==m),
                            'all_facts_correct':sum(r['score']['all_facts_correct'] for r in rows if r['module']==m),
                            'strict_correct':sum(r['score']['strict_canonical_correct'] for r in rows if r['module']==m)} for m in modules},
            'by_family':{f:{'count':sum(r['family']==f for r in rows),
                            'claim_f1':statistics.mean(r['score']['claim_f1'] for r in rows if r['family']==f),
                            'all_facts_correct':sum(r['score']['all_facts_correct'] for r in rows if r['family']==f)}
                         for f in sorted({r['family'] for r in rows})}}


def rank(metric,index):
    return (metric['macro_module_claim_f1'],metric['all_facts_accuracy'],-metric['cap_hits'],-metric['mean_generated_tokens'],-index)


def run(root,resume=False):
    import torch
    from transformers import GenerationConfig
    from src.models.language_v2 import load_frozen_v2_language
    root=Path(root);cfg=json.loads((root/CONFIG).read_text());out=root/'outputs/alignment'/cfg['run_name']
    protocol=json.loads((out/'protocol.json').read_text());assert protocol['config']==cfg
    for p,h in protocol['source_hashes'].items():assert file_hash(root/p)==h,p
    if (out/'complete.json').exists():raise FileExistsError('Study already complete; use --report')
    cases=json.loads((out/'cases.json').read_text());requests=json.loads((out/'requests.json').read_text())
    req={(r['case_id'],r['style']):r for r in requests}
    path=out/'answers.json';rows=json.loads(path.read_text()) if path.exists() else []
    if rows and not resume:raise FileExistsError('Partial answers exist; use --resume')
    torch.set_num_threads(4);torch.manual_seed(42)
    tokenizer,model,language=load_frozen_v2_language(root,'mps');tokenizer.padding_side='left'
    versions=[p._version for p in model.parameters()]
    generation=GenerationConfig(max_new_tokens=128,do_sample=False,use_cache=True,
        eos_token_id=model.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id)
    eos=generation.eos_token_id;eos={eos} if isinstance(eos,int) else set(eos)
    started=time.perf_counter();max_sampled_driver=0
    def generate(selected,style):
        nonlocal max_sampled_driver
        batch_size=cfg['decoding']['batch_size']
        for start in range(0,len(selected),batch_size):
            batch=selected[start:start+batch_size]
            keys=[c['scene_id']+':'+c['family'] for c in batch]
            previous=[next((r for r in rows if r['case_id']==key and r['style']==style),None) for key in keys]
            if any(previous):assert all(previous),'Partial batch cannot be silently repeated';continue
            prompts=[tokenizer.apply_chat_template([{'role':'system','content':req[(key,style)]['system']},
                {'role':'user','content':req[(key,style)]['user']}],tokenize=False,add_generation_prompt=True,
                enable_thinking=False) for key in keys]
            inputs=tokenizer(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to('mps')
            then=time.perf_counter()
            with torch.inference_mode():
                outputs=model.generate(**inputs,generation_config=generation,use_model_defaults=False)
            elapsed=time.perf_counter()-then
            for c,key,ids,prompt in zip(batch,keys,outputs,prompts):
                tokens=ids[inputs['input_ids'].shape[1]:].tolist()
                end=next((i for i,t in enumerate(tokens) if t in eos),len(tokens));hit=end==len(tokens) and len(tokens)>=128
                answer=tokenizer.decode(tokens[:end],skip_special_tokens=True).strip()
                rows.append({'case_id':key,'scene_id':c['scene_id'],'family':c['family'],'module':c['module'],
                             'stage':c['probe_stage'],'style':style,'answer':answer,'expected_answer':c['answer'],
                             'score':score(answer,c,hit),'hit_cap':hit,'generated_tokens':end+int(end<len(tokens)),
                             'generated_token_ids':tokens[:end+int(end<len(tokens))],
                             'prompt_sha256':__import__('hashlib').sha256(prompt.encode()).hexdigest(),
                             'prompt_tokens':int((inputs['attention_mask'][keys.index(key)]).sum()),
                             'batch_seconds':elapsed,'batch_size':len(batch)})
            assert len(rows)<=144
            temp=path.with_suffix('.tmp');write(temp,rows);temp.replace(path)
            max_sampled_driver=max(max_sampled_driver,torch.mps.driver_allocated_memory())
            print('TEAM_WORDING',batch[0]['probe_stage'],style,min(start+batch_size,len(selected)),len(selected),'saved',len(rows),flush=True)
            del outputs,inputs;torch.mps.empty_cache()
    screen=[c for c in cases if c['probe_stage']=='screen'];confirm=[c for c in cases if c['probe_stage']=='confirmation']
    for style in cfg['candidates']:generate(screen,style)
    screening={s:summary([r for r in rows if r['stage']=='screen' and r['style']==s]) for s in cfg['candidates']}
    winner=max(cfg['candidates'],key=lambda s:rank(screening[s],cfg['candidates'].index(s)))
    locked={'winner':winner,'screening':screening,'selection_rule':cfg['selection'],'locked_before_confirmation':True}
    if (out/'locked_selection.json').exists():assert json.loads((out/'locked_selection.json').read_text())==locked
    else:write(out/'locked_selection.json',locked)
    print('TEAM_WORDING_SELECTED',winner,json.dumps(screening),flush=True)
    generate(confirm,winner)
    assert len(rows)==144 and sum(r['stage']=='confirmation' for r in rows)==72
    assert versions==[p._version for p in model.parameters()]
    assert not model.training and all(not p.requires_grad and p.grad is None for p in model.parameters())
    for p,h in protocol['source_hashes'].items():assert file_hash(root/p)==h,p
    result={'status':'COMPLETE_NO_TRAINING','winner':winner,'screening':screening,
            'confirmation':summary([r for r in rows if r['stage']=='confirmation']),
            'language':language,'max_sampled_driver_bytes_not_peak':max_sampled_driver,
            'duration_this_process_seconds':time.perf_counter()-started,'all144_generations_saved':True,
            'Qwen_frozen_unchanged':True,'original_hashes_preserved':True,'optimizer_steps':0,
            'validation_evaluated':False,'testing_evaluated':False,'thinking_enabled':False}
    write(out/'results.json',result);write(out/'complete.json',{'status':'complete','generations':144,'optimizer_steps':0})
    report(root)


def report(root):
    root=Path(root);cfg=json.loads((root/CONFIG).read_text());out=root/'outputs/alignment'/cfg['run_name']
    r=json.loads((out/'results.json').read_text());rows=json.loads((out/'answers.json').read_text())
    cases={c['scene_id']+':'+c['family']:c for c in json.loads((out/'cases.json').read_text())}
    for row in rows:assert score(row['answer'],cases[row['case_id']],row['hit_cap'])==row['score']
    assert r['confirmation']==summary([a for a in rows if a['stage']=='confirmation'])
    for style in cfg['candidates']:assert r['screening'][style]==summary([a for a in rows if a['stage']=='screen' and a['style']==style])
    lines=['# Temporal team wording investigation','',
        '**Frozen Qwen3-1.7B, non-thinking, Training-only reader investigation. No MLP training.** '
        'The two packages use identical numerical endpoint/mean-speed facts and target meanings. '
        'The comparison changes presentation, quantity names and question phrasing together; it does not isolate one lexical change.','',
        '| Package | Screen factual claim F1 | All facts correct /36 | Exact canonical /36 | Cap hits |',
        '|---|---:|---:|---:|---:|']
    for style,m in r['screening'].items():
        lines.append(f'| {style} | {100*m["macro_module_claim_f1"]:.2f}% | {m["all_facts_correct"]} | {m["strict_canonical_correct"]} | {m["cap_hits"]} |')
    m=r['confirmation'];lines+=['',f'**Training-screen-selected package: {r["winner"]}.** Locked before72separate confirmation cases. '
        f'Confirmation factual claim F1: {100*m["macro_module_claim_f1"]:.2f}%; all facts correct {m["all_facts_correct"]}/72; '
        f'exact canonical {m["strict_canonical_correct"]}/72; cap hits {m["cap_hits"]}.','',
        '| Module | Confirmation factual claim F1 | All facts correct | Exact canonical |',
        '|---|---:|---:|---:|']
    for module,x in m['by_module'].items():
        lines.append(f'| {module} | {100*x["claim_f1"]:.2f}% | {x["all_facts_correct"]}/{x["count"]} | {x["strict_correct"]}/{x["count"]} |')
    lines+=['','## Interpretation limits','',
        'These are numerical-text reader results, not projected-movement QA or activity classification scores. '
        'No per-scene numerical/statistical facts may enter the embedding alignment prompt. '
        'Both packages use the same canonical answer vocabulary, so this study tests the question/presentation package; it does not compare alternative answer vocabularies. '
        'The parser is conservative: unrecognized paraphrases receive no credit; exact wording is scored separately. '
        'Only36paired screen cases and72confirmation cases (four per family), all from existing Training games; '
        '14of108source scenes share observed timestamps with known earlier reader histories. This is development evidence, not an independent benchmark. '
        'No arbitrary90%gate or automatic training/model change follows.','',
        '## Confirmation examples','']
    for module in ('G1','G2','G3'):
        sample=next(x for x in rows if x['stage']=='confirmation' and x['module']==module)
        c=cases[sample['case_id']]
        lines += [f'**{module}: {sample["family"]}**','',
                  explicit_question(c) if r['winner']=='clauses_explicit_qa' else c['question'],'',
                  'Target: '+c['answer'],'','Generated: '+sample['answer'],'']
    (root/'V2_TEMPORAL_TEAM_WORDING_RESULTS.md').write_text('\n'.join(lines))
    write(out/'verification.json',{'all144_answers_scores_replayed':len(rows)==144,'screen_selection_locked':True,
        'confirmation_only_selected_package':all(a['style']==r['winner'] for a in rows if a['stage']=='confirmation'),
        'source_hashes_preserved':True,'optimizer_steps':0})
    print(json.dumps({k:r[k] for k in ('winner','confirmation','duration_this_process_seconds')},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--report',action='store_true');a=p.parse_args();root=Path(__file__).resolve().parents[2]
    if a.prepare:prepare(root)
    if a.run:run(root,a.resume)
    elif a.report:report(root)
