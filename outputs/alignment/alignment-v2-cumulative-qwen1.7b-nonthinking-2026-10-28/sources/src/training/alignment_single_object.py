"""Explicit staged individual/relationship alignment, with fixed stopping."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import time

import torch
from transformers import GenerationConfig

from src.data.alignment_single_object import single_object_records, joint_axis_records
from src.data.movement_pairs import file_hash
from src.data.alignment_relationship import alignment_v1_records
from src.data.alignment_text import NAMES
from src.evaluation.alignment_diagnostic import fit_readout, metrics
from src.models.frozen_encoder import load_frozen_encoder
from src.models.language import load_frozen_language
from src.models.single_object_language import SingleObjectProjector, assemble_single_prompt, collate_prompts, answer_nll
from src.models.relationship_language import IdentifiedObjectProjector, assemble_relationship_prompt


def training_order(rows,batch_size,generator):
    """Joint batches contain equal counts of each axis, each example once/epoch."""
    kinds=sorted({r['kind'] for r in rows})
    if len(kinds)==1:
        return torch.randperm(len(rows),generator=generator).tolist()
    if batch_size%len(kinds):
        raise ValueError('Batch size must divide evenly across axes')
    groups=[[i for i,r in enumerate(rows) if r['kind']==kind] for kind in kinds]
    width=batch_size//len(kinds)
    if len({len(g) for g in groups})!=1 or len(groups[0])%width:
        raise ValueError('Joint training requires equal divisible axis counts')
    groups=[[g[i] for i in torch.randperm(len(g),generator=generator).tolist()] for g in groups]
    return [i for start in range(0,len(groups[0]),width) for group in groups for i in group[start:start+width]]


def axis_accuracy(rows,correct):
    result={}
    for kind in sorted({r['kind'] for r in rows}):
        values=[bool(c) for r,c in zip(rows,correct) if r['kind']==kind]
        result[kind]={'correct':sum(values),'count':len(values),'accuracy':sum(values)/len(values)}
    return result


def run(root,allow_weight_updates=False,config_name='configs/alignment_single_object.json'):
    if not allow_weight_updates:
        raise ValueError('Explicit training opt-in required')
    root=Path(root)
    config_path=root/config_name
    config=json.loads(config_path.read_text())
    out=root/'outputs/alignment'/config['run_name']
    saved=root/'outputs/checkpoints/alignment'/config['run_name']
    if out.exists() or saved.exists():
        raise FileExistsError('Run name already exists; preserve completed experiments')
    if config['device']!='mps' or not torch.backends.mps.is_available():
        raise RuntimeError('Host Apple GPU access required')
    if config['unchanged_tolerance_feet']!=.5 or config['direction_margin_feet']!=1.:
        raise ValueError('Current question wording/selection implements fixed .5/1 ft margins')
    started=time.perf_counter()
    torch.set_num_threads(8)
    torch.manual_seed(config['seed'])
    manifest_path=root/'data/processed/nets_movement_v1/manifest.json'
    manifest=json.loads(manifest_path.read_text())
    receipt=json.loads((root/'outputs/training/frozen_encoder_manifest.json').read_text())
    encoder_path=root/receipt['artifact_path']
    if file_hash(encoder_path)!=receipt['artifact_sha256'] or file_hash(manifest_path)!=receipt['pair_manifest_sha256']:
        raise ValueError('Encoder/data provenance mismatch')
    index={r['sample_id']:r for r in manifest['samples'] if r['partition'] in ('Training','Validation') and r['horizon']==10}
    histories=[]
    for game,partition in sorted(manifest['assignments'].items()):
        if partition not in ('Training','Validation'):
            continue
        with gzip.open(manifest_path.parent/f'{game}.h10.jsonl.gz','rt') as stream:
            for line in stream:
                r=json.loads(line)
                histories.append({'sample_id':r['sample_id'],'game_id':game,'partition':partition,
                                  'input_xy':r['input_xy'],'source':index[r['sample_id']]})
    source_report=None; source_checkpoint=None
    if config.get('source_run'):
        source_folder=root/'outputs/alignment'/config['source_run']
        source_report=json.loads((source_folder/'results.json').read_text())
        source_checkpoint=root/source_report['checkpoint']
        if file_hash(source_checkpoint)!=source_report['checkpoint_sha256'] or source_report['encoder_sha256']!=receipt['artifact_sha256'] or source_report['manifest_sha256']!=file_hash(manifest_path):
            raise ValueError('Source projector/data provenance mismatch')
        source_selection=json.loads((source_folder/'selection.json').read_text())['records']
        if 'separation' in config.get('tasks',[]):
            records={p:alignment_v1_records(histories,p,source_selection[p],n,config['seed']) for p,n in
                     [('Training',config['training_per_pair_answer']),('Validation',config['validation_per_pair_answer'])]}
        else:
            records={p:joint_axis_records(histories,p,source_selection[p],n,config['seed']) for p,n in
                     [('Training',config['training_per_player_answer']),('Validation',config['validation_per_player_answer'])]}
    else:
        records={p:single_object_records(histories,p,n,config['seed']) for p,n in
                 [('Training',config['training_per_player_answer']),('Validation',config['validation_per_player_answer'])]}
    if sorted({r['kind'] for r in records['Training']})!=sorted(config.get('tasks',config.get('axes',['x_direction']))):
        raise ValueError('Configured axes do not match selection')
    del histories
    if {r['game_id'] for r in records['Training']} & {r['game_id'] for r in records['Validation']}:
        raise ValueError('Partition games overlap')
    encoder=load_frozen_encoder(encoder_path)
    features={}
    for partition,rows in records.items():
        xy=torch.tensor([r['input_xy'] for r in rows],dtype=torch.float32)
        full=torch.cat([encoder(chunk)['context'] for chunk in xy.split(64)])
        max_objects=max(len(r['objects']) for r in rows)
        selected=torch.zeros(len(rows),max_objects,full.shape[-1],dtype=full.dtype)
        for i,row in enumerate(rows):
            selected[i,:len(row['objects'])]=full[i,row['objects']]
        features[partition]=selected
    out.mkdir(parents=True);saved.mkdir(parents=True)
    (out/'selection.json').write_text(json.dumps({'records':records,'config':config},indent=2)+'\n')
    # Fixed question-aware direct references, same selected context vectors/labels.
    readouts={};readout_states={}
    for kind in sorted({r['kind'] for r in records['Training']}):
        indices={p:[i for i,r in enumerate(rows) if r['kind']==kind] for p,rows in records.items()}
        subset={p:[records[p][i] for i in ix] for p,ix in indices.items()}
        labels={p:torch.tensor([r['options'].index(r['target']) for r in rows]) for p,rows in subset.items()}
        n_objects=len(subset['Training'][0]['objects'])
        kind_results={}
        for name,decoder,shuffled in [('linear','linear',False),('mlp','mlp',False),('shuffled_linear','linear',True)]:
            fit_y=labels['Training']
            if shuffled:
                fit_y=fit_y[torch.randperm(len(fit_y),generator=torch.Generator().manual_seed(config['seed']))]
            tr,va,state,optimization=fit_readout(features['Training'][indices['Training'],:n_objects].flatten(1).double(),fit_y,
                features['Validation'][indices['Validation'],:n_objects].flatten(1).double(),decoder,config['readout'],config['seed'])
            readout_states[kind+'/'+name]=state
            local={global_i:local_i for local_i,global_i in enumerate(indices['Validation'])}
            swapped=va[torch.tensor([local[r['swap_index']] for r in subset['Validation']])]
            kind_results[name]={'training_against_fit_answers':metrics(fit_y,tr,subset['Training']),
                            'validation':metrics(labels['Validation'],va,subset['Validation']),
                            'contrasting_validation':metrics(labels['Validation'],swapped,subset['Validation']),
                            'optimization':optimization,'predictions':va.tolist()}
        readouts[kind]=kind_results
    if not config.get('source_run'):
        readouts=readouts['x_direction']  # Preserve the original single-axis report interface.
    torch.save({'states':readout_states,'config':config},saved/'readouts.pt')
    (out/'readout_reference.json').write_text(json.dumps(readouts,indent=2)+'\n')
    print('Selected histories:',{p:len(r) for p,r in records.items()},'Direct readout references fitted',flush=True)
    # Reset RNG after independent reference fitting; warm-start only when configured.
    torch.manual_seed(config['seed'])
    tokenizer,llm,llm_config=load_frozen_language(root,'mps')
    versions=[p._version for p in llm.parameters()]
    projector_class=IdentifiedObjectProjector if 'separation' in config.get('tasks',[]) else SingleObjectProjector
    projector=projector_class(llm.config.hidden_size,**llm_config['projector']).to('mps')
    initialization={'mode':'fresh'}
    if source_checkpoint is not None:
        source_state=torch.load(source_checkpoint,map_location='cpu',weights_only=True)
        if source_state['llm_revision']!=llm_config['revision']:
            raise ValueError('Source language model revision mismatch')
        projector.load_state_dict(source_state['projector_state'],strict=True)
        initialization={'mode':'warm_start_projector_fresh_optimizer','source_run':config['source_run'],
                        'checkpoint':str(source_checkpoint.relative_to(root)),
                        'sha256':file_hash(source_checkpoint),'source_epoch':source_state['epoch']}
    features={p:f.to('mps') for p,f in features.items()}
    initial={k:v.detach().cpu().clone() for k,v in projector.state_dict().items()}
    torch.save({'projector_state':initial,'config':config,'initialization':initialization},saved/'initial.pt')

    def make(partition,row,answer=None,zero=False):
        n_objects=len(row['objects'])
        f=features[partition][row['scene_index']:row['scene_index']+1,:n_objects]
        if zero:
            f=torch.zeros_like(f)
        target=row['target'] if answer is None else answer
        names=[NAMES[i] for i in row['objects']]
        if n_objects==2:
            return assemble_relationship_prompt(tokenizer,llm,projector(f),names,row['question'],target)
        return assemble_single_prompt(tokenizer,llm,projector(f),names[0],row['question'],target)

    @torch.no_grad()
    def evaluate_loss(partition):
        projector.eval();total=0.;count=0; by_axis={}
        rows=records[partition]
        for start in range(0,len(rows),config['evaluation_batch_size']):
            b=collate_prompts([make(partition,r) for r in rows[start:start+config['evaluation_batch_size']]])
            logits=llm(inputs_embeds=b['inputs_embeds'],attention_mask=b['attention_mask'],use_cache=False).logits
            sums,counts=answer_nll(logits,b['labels'])
            total+=sums.sum().item();count+=counts.sum().item()
            for row,value,n in zip(rows[start:start+config['evaluation_batch_size']],sums.cpu().tolist(),counts.cpu().tolist()):
                entry=by_axis.setdefault(row['kind'],{'nll_sum':0.,'tokens':0,'questions':0})
                entry['nll_sum']+=value;entry['tokens']+=n;entry['questions']+=1
        if not torch.isfinite(torch.tensor(total)):
            raise RuntimeError('Nonfinite evaluation loss')
        return {'answer_token_nll':total/count,'answer_tokens':count,'questions':len(rows),
                'by_axis':{k:{'answer_token_nll':v['nll_sum']/v['tokens'],'questions':v['questions']} for k,v in by_axis.items()}}

    @torch.no_grad()
    def evaluate_choices(partition,zero=False):
        projector.eval()
        rows=records[partition]
        # All zero inputs within a player/question have identical scores.
        selected=list({r['key']:r for r in rows}.values()) if zero else rows
        candidates=[(r,option) for r in selected for option in r['options']]
        scores={r['sample_id']:{} for r in selected}
        for start in range(0,len(candidates),config['evaluation_batch_size']):
            chunk=candidates[start:start+config['evaluation_batch_size']]
            b=collate_prompts([make(partition,r,a,zero) for r,a in chunk])
            logits=llm(inputs_embeds=b['inputs_embeds'],attention_mask=b['attention_mask'],use_cache=False).logits
            sums,counts=answer_nll(logits,b['labels'])
            if not torch.isfinite(sums).all():
                raise RuntimeError('Nonfinite option score')
            for (r,a),value,n in zip(chunk,sums.cpu().tolist(),counts.cpu().tolist()):
                scores[r['sample_id']][a]={'log_likelihood':-value,'tokens':n}
        if zero:
            by_key={r['key']:scores[r['sample_id']] for r in selected}
            scores={r['sample_id']:by_key[r['key']] for r in rows}
        return scores

    def summarize_scores(scores,partition,swapped=False):
        rows=records[partition];predictions=[];total=0.;tokens=0
        for row in rows:
            donor=rows[row['swap_index']] if swapped else row
            options=scores[donor['sample_id']]
            predicted=max(options,key=lambda a:options[a]['log_likelihood'])
            value=options[row['target']]
            total-=value['log_likelihood'];tokens+=value['tokens']
            predictions.append({'sample_id':row['sample_id'],'key':row['key'],'game_id':row['game_id'],
                                'kind':row['kind'],'target':row['target'],'prediction':predicted,'correct':predicted==row['target'],
                                'option_scores':options})
        return {'answer_token_nll':total/tokens,'correct':sum(r['correct'] for r in predictions),'count':len(rows),
                'choice_accuracy':sum(r['correct'] for r in predictions)/len(rows),'predictions':predictions,
                'by_axis':axis_accuracy(rows,[r['correct'] for r in predictions]),
                'by_game':{g:sum(r['correct'] for r in predictions if r['game_id']==g)/sum(r['game_id']==g for r in predictions) for g in sorted({r['game_id'] for r in rows})}}

    @torch.no_grad()
    def generate():
        projector.eval();generated=[]
        for row in records['Validation']:
            b=make('Validation',row)
            prefix=b['inputs_embeds'][:,:b['prefix_length']]
            ids=llm.generate(inputs_embeds=prefix,attention_mask=torch.ones(prefix.shape[:2],device='mps',dtype=torch.long),
                do_sample=False,use_model_defaults=False,
                generation_config=GenerationConfig(max_new_tokens=config['generation_max_new_tokens'],do_sample=False,
                    eos_token_id=llm.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id,use_cache=True))
            text=tokenizer.decode(ids[0],skip_special_tokens=True).strip()
            generated.append({'sample_id':row['sample_id'],'key':row['key'],'question':row['question'],
                              'kind':row['kind'],'target':row['target'],'generated':text,'correct':text.lower().strip().rstrip('.').strip()==row['target'],
                              'evidence':row['evidence']})
        # Every donor occurs exactly once and has the same name/question as its query.
        swapped=[]
        for row in records['Validation']:
            text=generated[row['swap_index']]['generated']
            swapped.append({'sample_id':row['sample_id'],'kind':row['kind'],'target':row['target'],'generated':text,
                            'correct':text.lower().strip().rstrip('.').strip()==row['target']})
        return {'matched':{'accuracy':sum(r['correct'] for r in generated)/len(generated),'examples':generated,
                           'by_axis':axis_accuracy(records['Validation'],[r['correct'] for r in generated])},
                'swapped':{'accuracy':sum(r['correct'] for r in swapped)/len(swapped),'examples':swapped,
                           'by_axis':axis_accuracy(records['Validation'],[r['correct'] for r in swapped])}}

    print('Measuring initial projector:',initialization,flush=True)
    initial_scores=evaluate_choices('Validation')
    baseline={'Training':evaluate_loss('Training'),'Validation':summarize_scores(initial_scores,'Validation'),
              'Validation_swapped':summarize_scores(initial_scores,'Validation',True),
              'Validation_zero':summarize_scores(evaluate_choices('Validation',True),'Validation')}
    before_generation=generate()
    print('Initial Validation accuracy by axis:',baseline['Validation']['by_axis'],flush=True)
    optimizer=torch.optim.AdamW(projector.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'],foreach=False)
    shuffle=torch.Generator().manual_seed(config['seed'])
    history=[];updates=0;first_norm=None
    for epoch in range(1,config['epochs']+1):
        projector.train()
        order=training_order(records['Training'],config['batch_size'],shuffle)
        for start in range(0,len(order),config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            b=collate_prompts([make('Training',records['Training'][i]) for i in order[start:start+config['batch_size']]])
            value=llm(**b,use_cache=False).loss
            if not torch.isfinite(value):
                raise RuntimeError('Nonfinite training loss')
            value.backward()
            norm=torch.nn.utils.clip_grad_norm_(projector.parameters(),config['gradient_clip'],foreach=False)
            if not torch.isfinite(norm) or norm<=0:
                raise RuntimeError('Invalid gradients')
            if first_norm is None:
                first_norm=norm.item()
            optimizer.step();updates+=1
        stats={'epoch':epoch,'updates':updates,'Training':evaluate_loss('Training'),'Validation':evaluate_loss('Validation')}
        history.append(stats)
        torch.save({'projector_state':projector.state_dict(),'optimizer_state':optimizer.state_dict(),'config':config,
                    'epoch':epoch,'updates':updates,'initialization':initialization,'llm_revision':llm_config['revision'],'encoder_sha256':receipt['artifact_sha256']},saved/'last.pt')
        (out/'progress.json').write_text(json.dumps(history,indent=2)+'\n')
        print('Epoch:',json.dumps(stats),flush=True)
    final_scores=evaluate_choices('Validation')
    final={'Training':summarize_scores(evaluate_choices('Training'),'Training'),
           'Validation':summarize_scores(final_scores,'Validation'),
           'Validation_swapped':summarize_scores(final_scores,'Validation',True),
           'Validation_zero':summarize_scores(evaluate_choices('Validation',True),'Validation')}
    after_generation=generate()
    changes={k:(v.detach().cpu()-initial[k]).norm().item() for k,v in projector.state_dict().items()}
    if not all(v>0 for v in changes.values()) or versions!=[p._version for p in llm.parameters()] or any(p.requires_grad or p.grad is not None for p in llm.parameters()):
        raise AssertionError('Projector/frozen LLM state check failed')
    if file_hash(encoder_path)!=receipt['artifact_sha256'] or any(p.requires_grad or p.grad is not None for p in encoder.parameters()):
        raise AssertionError('Frozen movement encoder changed')
    if source_checkpoint is not None and file_hash(source_checkpoint)!=initialization['sha256']:
        raise AssertionError('Source projector checkpoint changed')
    torch.save({'features':{p:f.cpu() for p,f in features.items()},'records':records},saved/'scenes.pt')
    report={'config':config,'llm_config':llm_config,'baseline':baseline,'final':final,'history':history,
            'generation_before':before_generation,'generation_after':after_generation,'direct_readouts':readouts,
            'counts':{p:{'histories':len(rows),'by_game':dict(Counter(r['game_id'] for r in rows)),
                        'by_question_answer':dict(Counter(r['key']+'/'+r['target'] for r in rows))} for p,rows in records.items()},
            'query_object_counts':{kind:len(next(r for r in records['Training'] if r['kind']==kind)['objects']) for kind in {r['kind'] for r in records['Training']}},
            'initialization':initialization,'updates':updates,'projector_parameter_change_l2':changes,'first_gradient_norm':first_norm,
            'backbones_frozen_and_unchanged':True,'testing_evaluated':False,'tactic_labels_used':0,
            'checkpoint':str((saved/'last.pt').relative_to(root)),'checkpoint_sha256':file_hash(saved/'last.pt'),
            'encoder_sha256':receipt['artifact_sha256'],'manifest_sha256':file_hash(manifest_path),
            'source_sha256':{p:file_hash(root/p) for p in ['src/training/alignment_single_object.py','src/models/single_object_language.py','src/data/alignment_single_object.py','src/data/alignment_balanced.py','src/evaluation/alignment_diagnostic.py','src/data/alignment_relationship.py','src/models/relationship_language.py',str(config_path.relative_to(root))]},
            'duration_seconds':time.perf_counter()-started,
            'limits':'Single seed, selected direction/separation facts, previously used Validation games. Context vector still encodes full scene. Changed data/task/prefix/batch versus older runs, not a causal ablation. Contrasting scores reuse deterministic same-question donor scores/generation, each donor once. No Testing or tactic recognition claim.'}
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Complete:',json.dumps({'seconds':report['duration_seconds'],'updates':updates,
        'validation_accuracy':final['Validation']['choice_accuracy'],'swapped_accuracy':final['Validation_swapped']['choice_accuracy'],
        'generation_accuracy':after_generation['matched']['accuracy']}),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',action='store_true')
    parser.add_argument('--config',default='configs/alignment_single_object.json')
    args=parser.parse_args()
    run(Path(__file__).resolve().parents[2],args.train,args.config)
