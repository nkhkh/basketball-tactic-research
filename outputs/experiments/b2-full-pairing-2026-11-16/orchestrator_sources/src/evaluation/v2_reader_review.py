"""Bounded diagnostic of the failed V2 short-answer reader; no training/search."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time
import torch
from transformers import GenerationConfig
from src.data.movement_pairs import file_hash
from src.models.language_v2 import load_frozen_v2_language
from src.models.single_object_language import collate_prompts
from src.models.alignment_answer_loss import answer_only_nll


def normalize(text):return text.lower().strip().rstrip('.').strip()


def score_rows(rows):
    result={}
    for family in sorted({r['family'] for r in rows}):
        values=[r for r in rows if r['family']==family]
        result[family]={'count':len(values),'strict_correct':sum(r['strict_correct'] for r in values),
            'strict_accuracy':sum(r['strict_correct'] for r in values)/len(values),
            'meaning_accuracy':sum(r['meaning_correct'] for r in values)/len(values),
            'cap_hits':sum(r['hit_cap'] for r in values),
            'by_target':{a:{'correct':sum(r['strict_correct'] for r in values if r['target']==a),
                'count':sum(r['target']==a for r in values)} for a in sorted({r['target'] for r in values})}}
    return result


def run(root):
    out=root/'outputs/alignment/alignment-v2-qwen1.7b-reader-review-2026-10-28'
    if out.exists():raise FileExistsError('Preserve review')
    source=root/'outputs/alignment/alignment-v2-qwen1.7b-reader-2026-10-28/results.json'
    original=json.loads(source.read_text());assert not original['pass']
    cases=[{k:v for k,v in c.items() if k in ('sample_id','game_id','partition','split','family','axis','target','options','prompt','question','numeric_facts')}
        for c in original['answers'] if c['split']=='confirm']
    assert len(cases)==90
    representatives={}
    for c in cases:representatives.setdefault((c['family'],c['axis']),c)
    toy=[]
    for (family,axis),c in representatives.items():
        e=c['numeric_facts'];old=f"initial {e['initial']:.6f}; final {e['final']:.6f}"
        for target,delta in zip(c['options'],(-3,3,0)):
            assert old in c['prompt']
            toy.append({'family':family,'axis':axis,'target':target,'options':c['options'],
                'prompt':c['prompt'].replace(old,f'initial 10.000000; final {10+delta:.6f}'),
                'synthetic':True,'source_question':c['question']})
    words=sorted({a for c in cases for a in c['options']})
    echo=[{'family':'word_copy','target':w,'options':[w],
        'prompt':f'Reply with exactly this word and nothing else: {w}','synthetic':True} for w in words]
    protocol={'source_sha256':file_hash(source),'real_cases':90,'word_copy_cases':len(echo),'simple_integer_cases':len(toy),
        'system':original['protocol']['system'],'enable_thinking':False,'generation':'greedy max32',
        'choice':'sum word+EOS likelihood, identical prefix; no length normalization',
        'changes':'Only generation budget8→32; synthetic controls simplify values but retain real question wording',
        'not_prompt_search':True,'no_optimizer_steps':True,'no_validation_or_testing':True,
        'limits':'Real90 confirmation cases are REUSED diagnostically, not independent confirmation; no new model/interface selected by this review.'}
    out.mkdir(parents=True)
    (out/'protocol.json').write_text(json.dumps({**protocol,'real':cases,'toy':toy,'echo':echo},indent=2)+'\n')
    torch.set_num_threads(2);tokenizer,llm,config=load_frozen_v2_language(root,'mps')
    versions=[p._version for p in llm.parameters()];started=time.perf_counter()
    stop=llm.generation_config.eos_token_id
    stop=set(stop if isinstance(stop,list) else [stop])
    def prefix(c):
        messages=[{'role':'system','content':protocol['system']},{'role':'user','content':c['prompt']}]
        ids=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False)
        rendered=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        assert ids==tokenizer(rendered,add_special_tokens=False)['input_ids']
        return torch.tensor([ids],device=llm.device)
    @torch.no_grad()
    def generate(c):
        ids=prefix(c)
        result=llm.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,use_model_defaults=False,
            generation_config=GenerationConfig(max_new_tokens=32,do_sample=False,use_cache=True,
            eos_token_id=llm.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id))
        generated=result[0,ids.shape[1]:];text=tokenizer.decode(generated,skip_special_tokens=True).strip();word=normalize(text)
        mentions={a for a in c['options'] if re.search(r'\b'+re.escape(a)+r'\b',word)}
        return {**c,'generated':text,'strict_correct':word==c['target'],'meaning_correct':mentions=={c['target']},
            'tokens':len(generated),'hit_cap':len(generated)==32 and int(generated[-1]) not in stop}
    def candidate(c,answer):
        ids=prefix(c);p=llm.get_input_embeddings()(ids)
        a=tokenizer(answer,add_special_tokens=False,return_tensors='pt')['input_ids'].to(llm.device)
        a=torch.cat([a,torch.tensor([[tokenizer.eos_token_id]],device=llm.device)],1)
        x=torch.cat([p,llm.get_input_embeddings()(a)],1)
        labels=torch.full(x.shape[:2],-100,device=llm.device,dtype=torch.long);labels[:,p.shape[1]:]=a
        return {'inputs_embeds':x,'attention_mask':torch.ones_like(labels),'labels':labels}
    with torch.no_grad():
        echo_answers=[generate(c) for c in echo]
        toy_answers=[generate(c) for c in toy]
        real=[]
        for i,c in enumerate(cases):
            real.append(generate(c))
            if (i+1)%15==0:print('Longer generation',i+1,'/90',flush=True)
        choices={c['sample_id']:{} for c in cases}
        candidates=[(c,a) for c in cases for a in c['options']]
        for start in range(0,len(candidates),4):
            chunk=candidates[start:start+4];b=collate_prompts([candidate(c,a) for c,a in chunk])
            sums,counts=answer_only_nll(llm,b)
            assert torch.isfinite(sums).all()
            for (c,a),value,count in zip(chunk,sums.cpu().tolist(),counts.cpu().tolist()):
                choices[c['sample_id']][a]={'log_likelihood':-value,'tokens':count}
        predictions=[]
        for c in cases:
            values=choices[c['sample_id']];pred=max(values,key=lambda a:values[a]['log_likelihood'])
            predictions.append({**c,'prediction':pred,'correct':pred==c['target'],'scores':values})
    by_family={}
    for f in sorted({c['family'] for c in cases}):
        values=[r for r in predictions if r['family']==f]
        by_family[f]={'count':len(values),'correct':sum(r['correct'] for r in values),'accuracy':sum(r['correct'] for r in values)/len(values),
            'by_target':{a:{'correct':sum(r['correct'] for r in values if r['target']==a),
            'count':sum(r['target']==a for r in values)} for a in values[0]['options']}}
    assert versions==[p._version for p in llm.parameters()]
    assert all(not p.requires_grad and p.grad is None for p in llm.parameters())
    result={'status':'complete','protocol':protocol,'model_id':config['model_id'],'revision':config['revision'],
        'echo':{'metrics':score_rows(echo_answers),'answers':echo_answers},
        'simple_integer':{'metrics':score_rows(toy_answers),'answers':toy_answers},
        'generation32':{'metrics':score_rows(real),'answers':real},
        'choice':{'metrics':by_family,'answers':predictions},'frozen_unchanged':True,'optimizer_steps':0,
        'source_sha256':file_hash(Path(__file__)),'duration_seconds':time.perf_counter()-started}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v['metrics'] for k,v in result.items() if k in ('echo','simple_integer','generation32','choice')},indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');a=p.parse_args()
    if not a.run:raise ValueError('Explicit --run required')
    run(Path(__file__).resolve().parents[2])
