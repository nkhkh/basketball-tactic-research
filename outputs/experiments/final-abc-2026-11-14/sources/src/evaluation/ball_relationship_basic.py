"""Final bounded thinking check for basic tasks; no further search after confirmation."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import time
from src.evaluation.ball_relationship_text import SYSTEM, normalize, sha
from src.evaluation.ball_relationship_reader import STYLES, text, role, measure
from src.evaluation.ball_relationship_semantics import correct as meaning_correct


def prepare(root):
    folder=root/'outputs/alignment/ball-relationship-reader-2026-10-27'
    prior=json.loads((folder/'selection.json').read_text())
    old=json.loads((folder/'answers_partial.json').read_text())
    basic=('ball_direction','distance_change')
    screen=[c for c in prior['screen'] if c['family'] in basic]
    reused=[r for r in old if r['family'] in basic]
    assert len(screen)==24 and len(reused)==48
    used={c['sample_id'] for c in prior['screen']+prior['fresh_confirmation']}
    initial=json.loads((root/'outputs/alignment/ball-relationship-text-2026-10-27/selection.json').read_text())
    used|={c['sample_id'] for c in initial['cases']}
    with gzip.open(root/'outputs/alignment/ball-v2-plan-2026-10-27/candidate_selection.json.gz','rt') as f:
        available=json.load(f)['records']['Training']
    fresh=[];groups=defaultdict(list)
    for c in available:
        if c['family'] in basic and c['sample_id'] not in used:
            groups[(c['family'],tuple(c['objects']),c['axis'],role(c))].append(c)
    for key,values in sorted(groups.items()):
        n=4 if key[0]=='ball_direction' else 1
        values.sort(key=lambda c:hashlib.sha256(('basic-final-273439:'+c['sample_id']).encode()).hexdigest())
        assert len(values)>=n
        for c in values[:n]:
            assert c['sample_id'] not in used; used.add(c['sample_id']);fresh.append(c)
    assert len(fresh)==54 and len({c['sample_id'] for c in fresh})==54
    return screen,reused,fresh,prior['protocol']['source_hashes']


def run(root):
    import torch
    from transformers import GenerationConfig
    from src.models.language import load_frozen_language
    out=root/'outputs/alignment/ball-relationship-basic-2026-10-27';out.mkdir(exist_ok=False)
    screen,reused,fresh,sources=prepare(root)
    protocol={'scope':'Final posthoc bounded check: two basic families only. Complex families remain deferred; no additional prompt search after confirmation.',
              'screen':'Reuse completed plain/compact_code thinking results for24 basic histories; add difference_code for those exact24.72 total screening answers, different recorded execution batches/seeds; not a pure wording-only causal effect.',
              'fresh':'54 newly hash-selected Training histories from candidate pool, excluding every previous324 text history IDs;24 ball directions and30 player-ball changes. No Validation/Testing.',
              'selection':'Best semantic-role macro accuracy, then overall accuracy, then fewer cap hits, then declared style order, locked before fresh confirmation.',
              'gate':'At least90% overall and80% per role on new confirmation. Strict gate stays fixed; conservative meaning parsing supplemental only.',
              'generation':{'thinking':True,'max_new_tokens':2048,'temperature':.6,'top_p':.95,'top_k':20,'batch_size':4,'seed':'273000+screen batch start;274000+confirmation batch start','reasoning':'Only final answer after closing marker scored/saved. No reasoning content or tokens saved.'},
              'source_hashes':sources,'source_partial_sha256':sha(root/'outputs/alignment/ball-relationship-reader-2026-10-27/answers_partial.json'),
              'limits':'Posthoc chosen basic families and one sampled draw; same Training games, possible adjacent-frame overlap. difference_code gives privileged signed numerical facts absent from embedding inputs.'}
    (out/'selection.json').write_text(json.dumps({'protocol':protocol,'screen':screen,'fresh_confirmation':fresh},indent=2)+'\n')
    torch.set_num_threads(8);tokenizer,model,cfg=load_frozen_language(root,'mps');tokenizer.padding_side='left'
    versions=[p._version for p in model.parameters()];close=tokenizer.convert_tokens_to_ids('</think>');rows=[{**r,'phase':'screen'} for r in reused]
    started=time.perf_counter();generation=GenerationConfig(max_new_tokens=2048,do_sample=True,temperature=.6,top_p=.95,top_k=20,min_p=0,use_cache=True,eos_token_id=model.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id)
    def generate(cases,styles,phase,seedbase):
        for start in range(0,len(cases),4):
            batch=cases[start:start+4];ss=styles[start:start+4];prompts=[text(c,s) for c,s in zip(batch,ss)]
            strings=[tokenizer.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':p}],tokenize=False,add_generation_prompt=True,enable_thinking=True) for p,t in prompts]
            inputs=tokenizer(strings,padding=True,add_special_tokens=False,return_tensors='pt').to('mps');torch.manual_seed(seedbase+start)
            with torch.inference_mode():
                output=model.generate(inputs_embeds=model.get_input_embeddings()(inputs['input_ids']),attention_mask=inputs['attention_mask'],generation_config=generation,use_model_defaults=False)
            for c,s,(p,t),ids in zip(batch,ss,prompts,output):
                tokens=ids.tolist();end=tokens.index(tokenizer.eos_token_id) if tokenizer.eos_token_id in tokens else len(tokens)
                closed=close in tokens[:end];a=end-tokens[:end][::-1].index(close) if closed else 0
                answer=tokenizer.decode(tokens[a:end],skip_special_tokens=True).strip() if closed else ''
                r={'sample_id':c['sample_id'],'game_id':c['game_id'],'family':c['family'],'role':role(c),'phase':phase,'style':s,'prompt':p,'target':c['target'],'expected_output':t,'generated':answer,'correct':normalize(answer)==normalize(t),'hit_cap':end==len(tokens),'thinking_closed':closed,'generated_tokens':end+int(end<len(tokens)),'seed':seedbase+start,'execution_batch_size':4,'completion_sha256':hashlib.sha256(str(tokens).encode()).hexdigest()}
                r['meaning_correct']=meaning_correct(r,c);rows.append(r)
            (out/'answers_partial.json').write_text(json.dumps(rows,indent=2)+'\n');torch.mps.empty_cache()
            print(json.dumps({'phase':phase,'done':min(start+4,len(cases)),'total':len(cases),'seconds':time.perf_counter()-started}),flush=True)
    generate(screen,['difference_code']*len(screen),'screen',273000)
    summaries={f:{s:measure([r for r in rows if r['family']==f and r['style']==s]) for s in STYLES} for f in sorted({c['family'] for c in screen})}
    winners={f:max(STYLES,key=lambda s:(summaries[f][s]['macro_accuracy'],summaries[f][s]['accuracy'],-summaries[f][s]['cap_hits'],-STYLES.index(s))) for f in summaries}
    (out/'locked_selection.json').write_text(json.dumps({'screening':summaries,'winners':winners},indent=2)+'\n')
    generate(fresh,[winners[c['family']] for c in fresh],'fresh_confirm',274000)
    confirmation={f:measure([r for r in rows if r['family']==f and r['phase']=='fresh_confirm']) for f in winners}
    gates={f:m['accuracy']>=.9 and all(v['accuracy']>=.8 for v in m['by_role'].values()) for f,m in confirmation.items()}
    assert len(rows)==126 and versions==[p._version for p in model.parameters()]
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert all(sha(root/p)==h for p,h in sources.items())
    result={'protocol':protocol,'model':cfg,'screening':summaries,'winners':winners,'confirmation':confirmation,'gate_pass':gates,'predictions':rows,'frozen_unchanged':True,'optimizer_updates':0,'validation_evaluated':False,'testing_evaluated':False,'last_session_duration_seconds':time.perf_counter()-started,'code_sha256':sha(Path(__file__))}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ('winners','confirmation','gate_pass','last_session_duration_seconds')},indent=2),flush=True)

if __name__=='__main__':run(Path(__file__).resolve().parents[2])
