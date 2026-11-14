"""Saved-connector compatibility, then one explicitly authorized small bridge trial."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
import torch
from transformers import GenerationConfig

from src.data.movement_pairs import file_hash
from src.data.alignment_text import NAMES
from src.data.thinking_alignment import select_records
from src.models.frozen_encoder import load_frozen_encoder
from src.models.language import load_frozen_language
from src.models.relationship_language import IdentifiedObjectProjector
from src.models.single_object_language import assemble_single_prompt
from src.models.thinking_alignment import LABELS,pair_prefix,reasoning_context,answer_batch
from src.training.alignment_single_object import training_order


def run(root,allow_weight_updates=False):
    if not allow_weight_updates:raise ValueError('Explicit --train required for this two-step experiment')
    cfg_path=root/'configs/alignment_thinking_pilot.json';cfg=json.loads(cfg_path.read_text())
    out=root/'outputs/alignment'/cfg['run_name'];saved=root/'outputs/checkpoints/alignment'/cfg['run_name']
    if out.exists() or saved.exists():raise FileExistsError('Preserve earlier runs; choose a new name')
    if not torch.backends.mps.is_available():raise RuntimeError('Host GPU access required')
    torch.set_num_threads(8);started=time.perf_counter()
    source_folder=root/'outputs/alignment'/cfg['source_run']
    manifest=json.loads((source_folder/'alignment_v1_manifest.json').read_text())
    source_weights=root/manifest['projector_weights'];source_hash=file_hash(source_weights)
    if source_hash!=manifest['projector_sha256']:raise ValueError('Source connector changed')
    cachepath=root/'outputs/checkpoints/alignment'/cfg['source_run']/'scenes.pt'
    scene=torch.load(cachepath,map_location='cpu',weights_only=True)
    source_selection=json.loads((source_folder/'selection.json').read_text())['records']
    assert scene['records']==source_selection
    rows={p:select_records(scene['records'][p],p) for p in ('Training','Validation')}
    assert not {r['game_id'] for r in rows['Training']}&{r['game_id'] for r in rows['Validation']}
    features={p:scene['features'][p][[r['source_scene_index'] for r in rs]].clone() for p,rs in rows.items()}
    encoder_path=root/manifest['encoder_path']
    assert file_hash(encoder_path)==manifest['encoder_sha256']
    encoder=load_frozen_encoder(encoder_path);maximum_delta=0.
    for partition,rs in rows.items():
        xy=torch.tensor([r['input_xy'] for r in rs],dtype=torch.float32)
        full=torch.cat([encoder(chunk)['context'] for chunk in xy.split(64)])
        for i,row in enumerate(rs):
            selected=full[i,row['objects']]
            actual=features[partition][i,:len(row['objects'])]
            maximum_delta=max(maximum_delta,(actual-selected).abs().max().item())
            torch.testing.assert_close(actual,selected,atol=1e-5,rtol=1e-5)
            if row['kind']=='separation':
                a,d=row['objects'];positions=row['input_xy'];delta=math.dist(positions[-1][a],positions[-1][d])-math.dist(positions[0][a],positions[0][d])
                target='closer' if delta < -1 else 'farther' if delta > 1 else 'unchanged' if abs(delta)<=.5 else None
                assert target==row['target']
    del scene,full,encoder
    out.mkdir(parents=True);saved.mkdir(parents=True)
    (out/'selection.json').write_text(json.dumps({'records':rows,'config':cfg},indent=2)+'\n')
    tokenizer,llm,llm_cfg=load_frozen_language(root,'mps');versions=[p._version for p in llm.parameters()]
    features={p:f.to('mps') for p,f in features.items()}
    source=torch.load(source_weights,map_location='cpu',weights_only=True)
    projector=IdentifiedObjectProjector(llm.config.hidden_size,**llm_cfg['projector']).to('mps')
    projector.load_state_dict(source['projector_state'],strict=True)
    source_state={k:v.detach().cpu().clone() for k,v in projector.state_dict().items()}
    current_phase='compatibility';train_updates=0;logs=[]

    def status(message,**values):
        record={'phase':current_phase,'message':message,'elapsed_seconds':time.perf_counter()-started,**values}
        (out/'progress.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record),flush=True)

    def projected(partition,row,zero=False):
        f=features[partition][row['scene_index']:row['scene_index']+1,:len(row['objects'])]
        return projector(torch.zeros_like(f) if zero else f)

    def prefix(partition,row,zero=False):
        return pair_prefix(tokenizer,llm,projected(partition,row,zero),[NAMES[i] for i in row['objects']])

    def generation_config(budget):
        return GenerationConfig(max_new_tokens=budget,do_sample=True,temperature=cfg['temperature'],top_p=cfg['top_p'],
            top_k=cfg['top_k'],min_p=0,use_cache=True,eos_token_id=llm.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id)

    @torch.no_grad()
    def think(partition,row,budget,seed,zero=False):
        b=prefix(partition,row,zero);torch.manual_seed(seed)
        tokens=llm.generate(inputs_embeds=b['inputs_embeds'],attention_mask=b['attention_mask'],
            generation_config=generation_config(budget),use_model_defaults=False)[0].tolist()
        close=tokenizer.convert_tokens_to_ids('</think>');closed=close in tokens
        end=tokens.index(tokenizer.eos_token_id) if tokenizer.eos_token_id in tokens else len(tokens)
        start=tokens.index(close)+1 if closed else 0
        text=tokenizer.decode(tokens[start:end],skip_special_tokens=True).strip() if closed else ''
        context,forced=reasoning_context(tokenizer,tokens,cfg['reasoning_cache_budget'])
        return context,{'sample_id':row['sample_id'],'key':row['key'],'game_id':row['game_id'],
            'target':LABELS[row['target']],'meaning_target':row['target'],'generated':text,
            'correct':text.lower().strip().rstrip('.').strip()==LABELS[row['target']].lower(),
            'hit_token_cap':end==len(tokens),'thinking_closed':closed,'generated_tokens':end+int(end<len(tokens)),
            'bounded_context_tokens':len(context),'bounded_context_forced_closed':forced,'zero':zero}

    @torch.no_grad()
    def bounded_answer(partition,row,context,zero=False):
        b=prefix(partition,row,zero);r=llm.get_input_embeddings()(context.reshape(1,-1).to('mps'))
        embeddings=torch.cat([b['inputs_embeds'],r],dim=1);torch.manual_seed(cfg['evaluation_seed']+1)
        ids=llm.generate(inputs_embeds=embeddings,attention_mask=torch.ones(embeddings.shape[:2],device='mps',dtype=torch.long),
            generation_config=generation_config(cfg['final_generation_budget']),use_model_defaults=False)[0]
        text=tokenizer.decode(ids,skip_special_tokens=True).strip()
        return text,text.lower().strip().rstrip('.').strip()==LABELS[row['target']].lower(),tokenizer.eos_token_id not in ids.tolist()

    def score_relation(predictions,zero_predictions):
        selected=[r for r in rows['Validation'] if r['kind']=='separation'];by_id={r['sample_id']:p for r,p in zip(selected,predictions)}
        by_local={r['scene_index']:r for r in selected};selected_by_id={r['sample_id']:r for r in selected}
        contrasts=[{**r,'generated':by_id[by_local[selected_by_id[r['sample_id']]['swap_index']]['sample_id']]['generated']} for r in predictions]
        for r in contrasts:r['correct']=r['generated'].lower().strip().rstrip('.').strip()==r['target'].lower()
        zero=[{**r,'generated':zero_predictions[r['key']]['generated']} for r in predictions]
        for r in zero:r['correct']=r['generated'].lower().strip().rstrip('.').strip()==r['target'].lower()
        def summary(rs):return {'count':len(rs),'correct':sum(r['correct'] for r in rs),'accuracy':sum(r['correct'] for r in rs)/len(rs)}
        return {'matched':summary(predictions),'contrast':summary(contrasts),'zero':summary(zero),
            'final_completion':sum(bool(r['generated']) for r in predictions)/len(predictions),'predictions':predictions,
            'contrast_predictions':contrasts,'zero_predictions':zero}

    @torch.no_grad()
    def evaluate_generation(label):
        projector.eval();contexts={};free=[];bounded=[];zero_free={};zero_bounded={}
        selected=[r for r in rows['Validation'] if r['kind']=='separation']
        for i,row in enumerate(selected):
            ctx,result=think('Validation',row,cfg['free_generation_budget'],cfg['evaluation_seed'])
            contexts[row['sample_id']]=ctx;free.append(result)
            text,good,capped=bounded_answer('Validation',row,ctx)
            bounded.append({**result,'generated':text,'correct':good,'free_thinking_hit_token_cap':result['hit_token_cap'],'hit_token_cap':capped})
            status(label,completed=i+1,total=len(selected),free_correct=sum(r['correct'] for r in free),bounded_correct=sum(r['correct'] for r in bounded))
            (out/(label+'_partial.json')).write_text(json.dumps({'free':free,'bounded':bounded},indent=2)+'\n')
        for row in selected:
            if row['key'] in zero_free:continue
            ctx,result=think('Validation',row,cfg['free_generation_budget'],cfg['evaluation_seed'],True)
            zero_free[row['key']]=result
            text,good,capped=bounded_answer('Validation',row,ctx,True);zero_bounded[row['key']]={**result,'generated':text,'correct':good,'hit_token_cap':capped}
            status(label+'_zero',completed=len(zero_free),total=5)
        return {'free_thinking':score_relation(free,zero_free),'bounded_thinking':score_relation(bounded,zero_bounded)},contexts

    source_compatibility,source_val_context=evaluate_generation('source_compatibility')
    (out/'compatibility.json').write_text(json.dumps(source_compatibility,indent=2)+'\n')
    current_phase='initialization'
    empty_context=tokenizer('\n</think>\n\n',add_special_tokens=False,return_tensors='pt')['input_ids'][0]

    def make(partition,row,contexts,proxy=False,answer=None):
        if row['kind']=='separation':
            context=empty_context if proxy else contexts[row['sample_id']]
            return answer_batch(tokenizer,llm,prefix(partition,row),context,LABELS[row['target']] if answer is None else answer)
        return assemble_single_prompt(tokenizer,llm,projected(partition,row),NAMES[row['objects'][0]],row['question'],row['target'] if answer is None else answer)

    def model_batch(b):return {k:b[k] for k in ('inputs_embeds','attention_mask','labels')}

    @torch.no_grad()
    def loss_stats(partition,contexts,proxy=False):
        projector.eval();values={kind:[] for kind in ('x_direction','y_direction','separation')}
        for row in rows[partition]:
            loss=llm(**model_batch(make(partition,row,contexts,proxy)),use_cache=False).loss
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            values[row['kind']].append(loss.item())
        return {'mean_question_nll':sum(sum(v) for v in values.values())/sum(map(len,values.values())),
            'by_task':{k:{'count':len(v),'nll':sum(v)/len(v)} for k,v in values.items()}}

    source_proxy=loss_stats('Training',{},True)
    torch.manual_seed(cfg['seed']);fresh=IdentifiedObjectProjector(llm.config.hidden_size,**llm_cfg['projector']).to('mps')
    fresh_state={k:v.detach().cpu().clone() for k,v in fresh.state_dict().items()};del fresh
    projector.load_state_dict(fresh_state);fresh_proxy=loss_stats('Training',{},True)
    use_source=source_proxy['mean_question_nll']<=fresh_proxy['mean_question_nll']
    projector.load_state_dict(source_state if use_source else fresh_state)
    initialization={'choice':'source_warm_start' if use_source else 'fresh','source_training_proxy':source_proxy,
        'fresh_training_proxy':fresh_proxy,'rule':cfg['initialization_rule'],'optimizer':'fresh AdamW, not resume'}
    (out/'initialization.json').write_text(json.dumps(initialization,indent=2)+'\n')
    if use_source:
        before_generation=source_compatibility;val_context=source_val_context
    else:
        before_generation,val_context=evaluate_generation('fresh_initial_generation')
    current_phase='reasoning_cache';train_context={};cache_stats=[]
    for i,row in enumerate([r for r in rows['Training'] if r['kind']=='separation']):
        ctx,metadata=think('Training',row,cfg['reasoning_cache_budget'],cfg['seed']+i)
        train_context[row['sample_id']]=ctx;cache_stats.append({k:metadata[k] for k in ('sample_id','bounded_context_tokens','bounded_context_forced_closed')})
        if i%5==0:status('Training-only reasoning cache',completed=i+1,total=75)
    torch.save({'Training':train_context,'Validation':val_context,'note':'Self-generated context tokens, not ground-truth reasoning; no target distances supplied'},saved/'reasoning_cache.pt')
    (out/'reasoning_cache_summary.json').write_text(json.dumps(cache_stats,indent=2)+'\n')
    contexts={'Training':train_context,'Validation':val_context}
    initial_state={k:v.detach().cpu().clone() for k,v in projector.state_dict().items()}
    torch.save({'projector_state':initial_state,'config':cfg,'initialization':initialization},saved/'initial.pt')

    @torch.no_grad()
    def choice_scores():
        projector.eval();result={}
        for kind in ('x_direction','y_direction','separation'):
            predictions=[]
            for row in [r for r in rows['Validation'] if r['kind']==kind]:
                options=list(LABELS.values()) if kind=='separation' else row['options'];losses={}
                for option in options:
                    b=make('Validation',row,val_context,answer=option)
                    logits=llm(**model_batch(b),use_cache=False).logits
                    targets=b['labels'][:,1:];loss=torch.nn.functional.cross_entropy(logits[:,:-1].transpose(1,2),targets,ignore_index=-100,reduction='sum')
                    losses[option]=loss.item()
                target=LABELS[row['target']] if kind=='separation' else row['target'];predicted=min(losses,key=losses.get)
                predictions.append({'sample_id':row['sample_id'],'target':target,'prediction':predicted,'correct':target==predicted})
            result[kind]={'count':len(predictions),'correct':sum(r['correct'] for r in predictions),
                'accuracy':sum(r['correct'] for r in predictions)/len(predictions),'predictions':predictions}
        return result

    before={'Training':loss_stats('Training',train_context),'Validation':loss_stats('Validation',val_context),'choices':choice_scores(),'generation':before_generation}
    (out/'before_training.json').write_text(json.dumps(before,indent=2)+'\n')
    current_phase='training';lr=cfg['learning_rate'] if use_source else cfg['fresh_learning_rate']
    optimizer=torch.optim.AdamW(projector.parameters(),lr=lr,weight_decay=cfg['weight_decay'],foreach=False)
    generator=torch.Generator().manual_seed(cfg['seed']);first_gradients=None
    for epoch in range(1,cfg['epochs']+1):
        projector.train();order=training_order(rows['Training'],cfg['batch_size'],generator)
        for start in range(0,len(order),cfg['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            # One example at a time reduces attention/logit activation memory.
            for index in order[start:start+cfg['batch_size']]:
                row=rows['Training'][index];b=make('Training',row,train_context)
                value=llm(**model_batch(b),use_cache=False).loss/cfg['batch_size']
                if not torch.isfinite(value):raise RuntimeError('Nonfinite training loss')
                value.backward()
            norm=torch.nn.utils.clip_grad_norm_(projector.parameters(),cfg['gradient_clip'],foreach=False)
            if not torch.isfinite(norm) or norm<=0:raise RuntimeError('Invalid gradient')
            if first_gradients is None:first_gradients={k:p.grad.norm().item() for k,p in projector.named_parameters()}
            optimizer.step();train_updates+=1
            if train_updates%15==0:status('optimizer updates',epoch=epoch,updates=train_updates)
        stats={'epoch':epoch,'updates':train_updates,'Training':loss_stats('Training',train_context),'Validation':loss_stats('Validation',val_context)}
        logs.append(stats);status('epoch completed',**stats)
        torch.save({'projector_state':projector.state_dict(),'optimizer_state':optimizer.state_dict(),'epoch':epoch,
            'updates':train_updates,'config':cfg,'initialization':initialization,'llm_revision':llm_cfg['revision'],'encoder_sha256':manifest['encoder_sha256']},saved/'last.pt')
        (out/'history.json').write_text(json.dumps(logs,indent=2)+'\n')
    current_phase='final_evaluation'
    final_static={'Training':loss_stats('Training',train_context),'Validation':loss_stats('Validation',val_context),'choices':choice_scores()}
    after_generation,new_val_context=evaluate_generation('trained_generation')
    changes={k:(v.detach().cpu()-initial_state[k]).norm().item() for k,v in projector.state_dict().items()}
    assert all(v>0 for v in changes.values()) and versions==[p._version for p in llm.parameters()]
    assert all(not p.requires_grad and p.grad is None for p in llm.parameters())
    assert file_hash(source_weights)==source_hash and file_hash(encoder_path)==manifest['encoder_sha256']
    torch.save({'projector_state':{k:v.detach().cpu() for k,v in projector.state_dict().items()},'architecture':manifest['architecture'],
        'config':cfg,'llm_revision':llm_cfg['revision'],'encoder_sha256':manifest['encoder_sha256'],
        'status':'small experimental pilot; finalepoch2, not validated full alignment'},saved/'connector.pt')
    report={'config':cfg,'initialization':initialization,'compatibility':source_compatibility,'before':before,'final':final_static,
        'after_generation':after_generation,'history':logs,'updates':train_updates,'first_gradients':first_gradients,
        'parameter_change_l2':changes,'backbones_frozen_unchanged':True,'source_connector_unchanged':True,
        'cached_feature_recompute_max_abs_difference':maximum_delta,'source_connector_sha256':source_hash,
        'source_scene_cache_sha256':file_hash(cachepath),'encoder_sha256':manifest['encoder_sha256'],
        'llm':llm_cfg,'counts':{p:dict(Counter(r['kind'] for r in rs)) for p,rs in rows.items()},
        'checkpoint':str((saved/'last.pt').relative_to(root)),'checkpoint_sha256':file_hash(saved/'last.pt'),
        'reasoning_cache_sha256':file_hash(saved/'reasoning_cache.pt'),'testing_evaluated':False,'tactic_labels_used':0,
        'duration_seconds':time.perf_counter()-started,
        'source_sha256':{p:file_hash(root/p) for p in ('src/training/thinking_alignment.py','src/models/thinking_alignment.py','src/data/thinking_alignment.py','configs/alignment_thinking_pilot.json')},
        'limits':'Small225Training/75Validation pilot, same previously used games. Relationship generation15cases/fivepairs, single common-seed pass; contrasts exactly reuse same-question/same-seed donor outputs. Cached self-generated thinking is masked, may be wrong, fixed before updates and forced closed at512 ifneeded. Only final-answer loss trained; fresh reasoning regenerated for evaluation. Bounded and free thinking are distinct protocols. No full alignment/tactic/generalization claim.'}
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n');status('completed',updates=train_updates)
    print(json.dumps({'initialization':initialization['choice'],'before_free':before_generation['free_thinking']['matched'],
        'after_free':after_generation['free_thinking']['matched'],'before_bounded':before_generation['bounded_thinking']['matched'],
        'after_bounded':after_generation['bounded_thinking']['matched'],'seconds':report['duration_seconds']},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--train',action='store_true')
    run(Path(__file__).resolve().parents[2],parser.parse_args().train)
