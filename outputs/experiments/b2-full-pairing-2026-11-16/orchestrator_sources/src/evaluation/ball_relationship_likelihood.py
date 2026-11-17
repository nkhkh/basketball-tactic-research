"""V1-matched, short-answer text likelihood screening and locked confirmation."""
from collections import defaultdict
import json
from pathlib import Path
import time

from src.evaluation.ball_relationship_text import SYSTEM, normalize, sha
from src.evaluation.ball_relationship_reader import STYLES, text, role
from src.evaluation.ball_relationship_semantics import correct as meaning_correct


def measure(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['role']].append(r)
    return {'count':len(rows),'correct':sum(r['correct'] for r in rows),
            'accuracy':sum(r['correct'] for r in rows)/len(rows),
            'macro_accuracy':sum(sum(r['correct'] for r in v)/len(v) for v in groups.values())/len(groups),
            'by_role':{str(k):{'count':len(v),'correct':sum(r['correct'] for r in v),'accuracy':sum(r['correct'] for r in v)/len(v)} for k,v in groups.items()}}


def run(root):
    import torch
    from transformers import GenerationConfig
    from src.models.language import load_frozen_language
    out=root/'outputs/alignment/ball-relationship-likelihood-2026-10-27';out.mkdir(exist_ok=False)
    source=root/'outputs/alignment/ball-relationship-reader-2026-10-27/selection.json'
    prior=json.loads(source.read_text()); screen=prior['screen']; fresh=prior['fresh_confirmation']
    assert len(screen)==48 and len(fresh)==108 and not {r['sample_id'] for r in screen}&{r['sample_id'] for r in fresh}
    partial=source.with_name('answers_partial.json')
    protocol={'scope':'Training-only frozen text inference. No encoder/projector/optimizer, Validation or Testing.',
              'motivation':'Matches V1 answer+EOS likelihood objective and option scoring. Long thinking exploration was stopped incomplete for cost/interface mismatch; not pooled or promoted.',
              'styles':STYLES,'evidence':'difference_code additionally supplies signed differences: privileged numerical facts, not a pure wording change.',
              'selection':'48 screening cases per style; choose per family highest semantic-role macro accuracy, then overall accuracy, then declared style order. Lock before108 fresh confirmations.',
              'gate':'Choice confirmation >=90% overall and >=80% per role. This supports only a choice-based alignment pilot; free generation is tested separately and is not implied.',
              'decoding':'Non-thinking; option score is sum log probability of answer+EOS, as in V1. No sampled reasoning. Selected-format confirmation also greedily generates up to32tokens.',
              'batch_size':8,'source_selection_sha256':sha(source),'source_hashes':prior['protocol']['source_hashes'],
              'exploratory_long_answers':len(json.loads(partial.read_text())),
              'limits':'Small posthoc development comparison; confirmation IDs are disjoint from all216 initial cases and untested in the stopped long-generation run. Same Training games/possibly overlapping adjacent histories; no independent benchmark.',
              'meaning_parser_sha256':sha(root/'src/evaluation/ball_relationship_semantics.py')}
    (out/'selection.json').write_text(json.dumps({'protocol':protocol,'screen':screen,'fresh_confirmation':fresh},indent=2)+'\n')
    torch.set_num_threads(8);tokenizer,model,cfg=load_frozen_language(root,'mps');tokenizer.padding_side='left'
    versions=[p._version for p in model.parameters()];started=time.perf_counter();rows=[]
    def prefix(p):
        return tokenizer.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':p}],tokenize=True,add_generation_prompt=True,enable_thinking=False)
    def encode_jobs(cases,styles):
        jobs=[]
        for c,s in zip(cases,styles):
            p,target=text(c,s); opts=c['options'] if s=='plain' else [chr(65+i) for i in range(len(c['options']))]
            for index,option in enumerate(opts):
                ans=tokenizer(option,add_special_tokens=False)['input_ids']+[tokenizer.eos_token_id]
                jobs.append({'case':c,'style':s,'prompt':p,'expected_output':target,'option':option,'index':index,'prefix':prefix(p),'answer':ans})
        return jobs
    def collate(batch):
        n=max(len(j['prefix'])+len(j['answer']) for j in batch)
        ids=torch.full((len(batch),n),tokenizer.pad_token_id,dtype=torch.long,device='mps')
        mask=torch.zeros_like(ids)
        for i,j in enumerate(batch):
            seq=j['prefix']+j['answer'];ids[i,-len(seq):]=torch.tensor(seq,device='mps');mask[i,-len(seq):]=1
        pos=(mask.cumsum(-1)-1).clamp_min(0)
        return ids,mask,pos
    # Verify truncated-logit indexing against full native masked loss on all4families.
    maximum_delta=0.
    for family in sorted({c['family'] for c in screen}):
        c=next(c for c in screen if c['family']==family);j=encode_jobs([c],['plain'])[0]
        ids,mask,pos=collate([j]); n=len(j['answer']);labels=torch.full_like(ids,-100);labels[:,-n:]=ids[:,-n:]
        with torch.inference_mode():
            full=model(input_ids=ids,attention_mask=mask,position_ids=pos,labels=labels,use_cache=False).loss
            tail=model(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False,logits_to_keep=n+1).logits[0,:-1]
            manual=-torch.log_softmax(tail.float(),-1).gather(1,ids[0,-n:].unsqueeze(1)).mean()
        delta=abs(full.item()-manual.item());maximum_delta=max(maximum_delta,delta)
        assert delta<2e-5,(family,delta)
    def score(cases,styles,phase):
        jobs=encode_jobs(cases,styles); results=defaultdict(list)
        for start in range(0,len(jobs),8):
            batch=jobs[start:start+8];ids,mask,pos=collate(batch);keep=max(len(j['answer']) for j in batch)+1
            with torch.inference_mode():
                logits=model(inputs_embeds=model.get_input_embeddings()(ids),attention_mask=mask,position_ids=pos,use_cache=False,logits_to_keep=keep).logits
                for i,j in enumerate(batch):
                    n=len(j['answer']);selected=logits[i,keep-n-1:keep-1]
                    value=torch.log_softmax(selected.float(),-1).gather(1,torch.tensor(j['answer'],device='mps').unsqueeze(1)).sum().item()
                    results[(j['case']['sample_id'],j['style'])].append((j['index'],j['option'],value,n))
            del logits
            if start%128==0 or start+8>=len(jobs):print(json.dumps({'phase':phase,'options':min(start+8,len(jobs)),'total_options':len(jobs),'seconds':time.perf_counter()-started}),flush=True)
        for c,s in zip(cases,styles):
            options=sorted(results[(c['sample_id'],s)]);best=max(options,key=lambda v:v[2]);p,t=text(c,s)
            rows.append({'sample_id':c['sample_id'],'game_id':c['game_id'],'family':c['family'],'role':role(c),'phase':phase,'style':s,'prompt':p,'target':c['target'],'expected_output':t,
                         'chosen_output':best[1],'prediction':c['options'][best[0]],'correct':best[0]==role(c),
                         'option_log_likelihoods':{v[1]:v[2] for v in options},'option_token_counts':{v[1]:v[3] for v in options}})
        (out/'answers_partial.json').write_text(json.dumps(rows,indent=2)+'\n');torch.mps.empty_cache()
    for s in STYLES:score(screen,[s]*len(screen),'screen')
    summaries={f:{s:measure([r for r in rows if r['family']==f and r['style']==s]) for s in STYLES} for f in sorted({c['family'] for c in screen})}
    winners={f:max(STYLES,key=lambda s:(summaries[f][s]['macro_accuracy'],summaries[f][s]['accuracy'],-STYLES.index(s))) for f in summaries}
    (out/'locked_selection.json').write_text(json.dumps({'screening':summaries,'winners':winners},indent=2)+'\n')
    score(fresh,[winners[c['family']] for c in fresh],'fresh_confirm')
    confirmation={f:measure([r for r in rows if r['family']==f and r['phase']=='fresh_confirm']) for f in winners}
    gates={f:m['accuracy']>=.9 and all(v['accuracy']>=.8 for v in m['by_role'].values()) for f,m in confirmation.items()}
    generations=[];genconfig=GenerationConfig(max_new_tokens=32,do_sample=False,use_cache=True,eos_token_id=model.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id)
    for start in range(0,len(fresh),8):
        batch=fresh[start:start+8];strings=[]
        for c in batch:
            p,t=text(c,winners[c['family']]);strings.append(tokenizer.decode(prefix(p),skip_special_tokens=False))
        inputs=tokenizer(strings,add_special_tokens=False,padding=True,return_tensors='pt').to('mps')
        with torch.inference_mode():
            output=model.generate(inputs_embeds=model.get_input_embeddings()(inputs['input_ids']),attention_mask=inputs['attention_mask'],generation_config=genconfig,use_model_defaults=False)
        for c,ids in zip(batch,output):
            p,t=text(c,winners[c['family']]);answer=tokenizer.decode(ids,skip_special_tokens=True).strip()
            r={'sample_id':c['sample_id'],'family':c['family'],'role':role(c),'style':winners[c['family']],'target':c['target'],'expected_output':t,'generated':answer,'correct':normalize(answer)==normalize(t),'hit_cap':tokenizer.eos_token_id not in ids.tolist()}
            r['meaning_correct']=meaning_correct(r,c);generations.append(r)
    genmetrics={f:{**measure([r for r in generations if r['family']==f]),'meaning_correct':sum(r['meaning_correct'] for r in generations if r['family']==f),'cap_hits':sum(r['hit_cap'] for r in generations if r['family']==f)} for f in winners}
    assert len(rows)==252 and len(generations)==108
    assert versions==[p._version for p in model.parameters()] and all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert all(sha(root/p)==h for p,h in protocol['source_hashes'].items())
    result={'protocol':protocol,'model':cfg,'system':SYSTEM,'screening':summaries,'winners':winners,'confirmation':confirmation,'gate_pass':gates,'predictions':rows,'free_generation':genmetrics,'generations':generations,'native_loss_replay_max_abs_delta':maximum_delta,'frozen_unchanged':True,'optimizer_updates':0,'validation_evaluated':False,'testing_evaluated':False,'duration_seconds':time.perf_counter()-started,'code_sha256':sha(Path(__file__))}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ('winners','confirmation','gate_pass','free_generation','duration_seconds')},indent=2),flush=True)

if __name__=='__main__':run(Path(__file__).resolve().parents[2])
