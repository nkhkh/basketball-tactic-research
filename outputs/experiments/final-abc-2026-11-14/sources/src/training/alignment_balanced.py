"""Explicit larger controlled-vocabulary projector experiment. No Testing reads."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import time

import torch
from transformers import GenerationConfig

from src.data.alignment_balanced import balanced_records
from src.data.movement_pairs import file_hash
from src.models.frozen_encoder import load_frozen_encoder
from src.models.language import MovementProjector, assemble_movement_prompt, load_frozen_language


def run(root, allow_weight_updates=False):
    if not allow_weight_updates:
        raise ValueError('Explicit training opt-in is required')
    root = Path(root)
    config_path = root/'configs/alignment_balanced.json'
    config = json.loads(config_path.read_text())
    out = root/'outputs/alignment'/config['run_name']
    saved = root/'outputs/checkpoints/alignment'/config['run_name']
    if out.exists() or saved.exists():
        raise FileExistsError('Run names cannot be overwritten')
    if not torch.backends.mps.is_available():
        raise RuntimeError('Host Apple GPU access is required')
    started = time.perf_counter()
    torch.manual_seed(config['seed'])
    torch.set_num_threads(8)
    manifest_path = root/'data/processed/nets_movement_v1/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    receipt = json.loads((root/'outputs/training/frozen_encoder_manifest.json').read_text())
    encoder_path = root/receipt['artifact_path']
    if file_hash(manifest_path) != receipt['pair_manifest_sha256'] or file_hash(encoder_path) != receipt['artifact_sha256']:
        raise ValueError('Encoder/data provenance mismatch')
    source = {r['sample_id']: r for r in manifest['samples'] if r['horizon']==10 and r['partition'] in ('Training','Validation')}
    histories = []
    for game, partition in sorted(manifest['assignments'].items()):
        if partition not in ('Training','Validation'):
            continue
        with gzip.open(manifest_path.parent/f'{game}.h10.jsonl.gz','rt') as stream:
            for line in stream:
                row = json.loads(line)
                histories.append({'sample_id':row['sample_id'], 'game_id':game, 'partition':partition,
                                  'source':source[row['sample_id']], 'input_xy':row['input_xy']})
    records = {p:balanced_records(histories,p,n,config['seed']) for p,n in
               [('Training',config['training_examples_per_question_answer']),('Validation',config['validation_examples_per_question_answer'])]}
    del histories
    assert not {r['game_id'] for r in records['Training']} & {r['game_id'] for r in records['Validation']}
    encoder = load_frozen_encoder(encoder_path)
    features = {}
    for partition, rows in records.items():
        xy = torch.tensor([r['input_xy'] for r in rows],dtype=torch.float32)
        features[partition] = torch.cat([encoder(chunk)['context'] for chunk in xy.split(64)]).to('mps')
    print('Selected distinct histories/QA:', {p:len(r) for p,r in records.items()},flush=True)
    tokenizer, llm, llm_config = load_frozen_language(root,'mps')
    versions = [p._version for p in llm.parameters()]
    projector = MovementProjector(llm.config.hidden_size,**llm_config['projector']).to('mps')
    initial = {k:v.detach().cpu().clone() for k,v in projector.state_dict().items()}
    out.mkdir(parents=True)
    saved.mkdir(parents=True)
    torch.save({'projector_state':initial,'config':config},saved/'initial.pt')
    (out/'selection.json').write_text(json.dumps({'config':config,'records':records},indent=2)+'\n')

    def batch(partition,row,answer=None,control='matched'):
        i = row['swap_index'] if control == 'swapped' else row['scene_index']
        f = features[partition][i:i+1]
        if control == 'zero':
            f = torch.zeros_like(f)
        return assemble_movement_prompt(tokenizer,llm,projector(f),row['question'],row['target'] if answer is None else answer)

    def loss(b):
        return llm(inputs_embeds=b['inputs_embeds'],attention_mask=b['attention_mask'],labels=b['labels'],use_cache=False).loss

    @torch.no_grad()
    def evaluate(partition,control='matched',choices=False):
        projector.eval()
        total, tokens, predictions = 0.,0,[]
        for row in records[partition]:
            if choices:
                scores = {}
                for answer in row['options']:
                    b = batch(partition,row,answer,control)
                    scores[answer] = -loss(b).item()*b['answer_tokens']
                    if answer == row['target']:
                        total -= scores[answer]
                        tokens += b['answer_tokens']
                prediction = max(scores,key=scores.get)
                predictions.append({'sample_id':row['sample_id'],'key':row['key'],'game_id':row['game_id'],
                                    'kind':row['kind'],'target':row['target'],'prediction':prediction,
                                    'correct':prediction==row['target'],'option_log_likelihoods':scores})
            else:
                b = batch(partition,row,control=control)
                value = loss(b).item()
                if not torch.isfinite(torch.tensor(value)):
                    raise RuntimeError('Nonfinite evaluation loss')
                total += value*b['answer_tokens']
                tokens += b['answer_tokens']
        result = {'answer_token_nll':total/tokens,'answer_tokens':tokens,'questions':len(records[partition])}
        if choices:
            result['choice_accuracy'] = sum(r['correct'] for r in predictions)/len(predictions)
            result['by_kind'] = {k:sum(r['correct'] for r in predictions if r['kind']==k)/sum(r['kind']==k for r in predictions) for k in sorted({r['kind'] for r in predictions})}
            result['by_game'] = {g:sum(r['correct'] for r in predictions if r['game_id']==g)/sum(r['game_id']==g for r in predictions) for g in sorted({r['game_id'] for r in predictions})}
            result['predictions'] = predictions
        return result

    @torch.no_grad()
    def generate(control='matched'):
        projector.eval()
        results = []
        for row in records['Validation']:
            b = batch('Validation',row,control=control)
            prefix = b['inputs_embeds'][:,:b['prefix_length']]
            ids = llm.generate(inputs_embeds=prefix,attention_mask=torch.ones(prefix.shape[:2],device='mps',dtype=torch.long),
                do_sample=False,use_model_defaults=False,
                generation_config=GenerationConfig(max_new_tokens=config['generation_max_new_tokens'],do_sample=False,
                    eos_token_id=llm.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id,use_cache=True))
            text = tokenizer.decode(ids[0],skip_special_tokens=True).strip()
            normalized = text.lower().strip().rstrip('.').strip()
            results.append({'sample_id':row['sample_id'],'key':row['key'],'question':row['question'],'kind':row['kind'],
                            'target':row['target'],'generated':text,'correct':normalized==row['target'],'evidence':row['evidence']})
        return {'strict_answer_accuracy':sum(r['correct'] for r in results)/len(results),'examples':results}

    print('Measuring fresh-projector loss, option accuracy and free generation...',flush=True)
    baseline = {'Training':evaluate('Training')}
    for control in ('matched','swapped','zero'):
        baseline['Validation_'+control] = evaluate('Validation',control,choices=True)
    before_generation = generate()
    print('Baseline:',{k:{a:b for a,b in v.items() if a not in ('predictions','by_kind','by_game')} for k,v in baseline.items()},flush=True)
    optimizer = torch.optim.AdamW(projector.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'],foreach=False)
    shuffle = torch.Generator().manual_seed(config['seed'])
    history, updates, first_norm = [],0,None
    for epoch in range(1,config['epochs']+1):
        projector.train()
        for i in torch.randperm(len(records['Training']),generator=shuffle).tolist():
            optimizer.zero_grad(set_to_none=True)
            value = loss(batch('Training',records['Training'][i]))
            if not torch.isfinite(value):
                raise RuntimeError('Nonfinite training loss')
            value.backward()
            norm = torch.nn.utils.clip_grad_norm_(projector.parameters(),config['gradient_clip'],foreach=False)
            if not torch.isfinite(norm) or norm <= 0:
                raise RuntimeError('Invalid gradients')
            if first_norm is None:
                first_norm = norm.item()
            optimizer.step()
            updates += 1
        stats = {'epoch':epoch,'updates':updates,'Training':evaluate('Training'),'Validation':evaluate('Validation')}
        history.append(stats)
        torch.save({'projector_state':projector.state_dict(),'optimizer_state':optimizer.state_dict(),'epoch':epoch,'config':config,
                    'llm_revision':llm_config['revision'],'encoder_sha256':receipt['artifact_sha256']},saved/'last.pt')
        (out/'progress.json').write_text(json.dumps(history,indent=2)+'\n')
        print('Epoch:',json.dumps(stats),flush=True)
    final = {'Training':evaluate('Training',choices=True)}
    for control in ('matched','swapped','zero'):
        final['Validation_'+control] = evaluate('Validation',control,choices=True)
    print('Final option accuracy:',{k:v.get('choice_accuracy') for k,v in final.items()},flush=True)
    after_generation = {c:generate(c) for c in ('matched','swapped')}
    changes = {k:(v.detach().cpu()-initial[k]).norm().item() for k,v in projector.state_dict().items()}
    assert all(v>0 for v in changes.values())
    assert versions==[p._version for p in llm.parameters()] and not any(p.requires_grad or p.grad is not None for p in llm.parameters())
    assert file_hash(encoder_path)==receipt['artifact_sha256'] and not any(p.requires_grad or p.grad is not None for p in encoder.parameters())
    torch.save({'features':{p:f.cpu() for p,f in features.items()},'records':records},saved/'scenes.pt')
    report = {'config':config,'llm_config':llm_config,'baseline':baseline,'final':final,'history':history,
              'generation_before':before_generation,'generation_after':after_generation,
              'counts':{p:{'distinct_histories':len(rows),'qa_records':len(rows),'by_game':dict(Counter(r['game_id'] for r in rows)),
                          'by_question_answer':dict(Counter(r['key']+'/'+r['target'] for r in rows))} for p,rows in records.items()},
              'optimizer_updates':updates,'projector_parameter_change_l2':changes,'first_gradient_norm':first_norm,
              'backbones_frozen_and_unchanged':True,'testing_evaluated':False,'tactic_labels_used':0,
              'checkpoint':str((saved/'last.pt').relative_to(root)),'checkpoint_sha256':file_hash(saved/'last.pt'),
              'encoder_sha256':receipt['artifact_sha256'],'manifest_sha256':file_hash(manifest_path),
              'source_sha256':{p:file_hash(root/p) for p in ['src/training/alignment_balanced.py','src/data/alignment_balanced.py','src/models/language.py','configs/alignment_balanced.json']},
              'duration_seconds':time.perf_counter()-started,
              'limits':'Balanced selected subset, controlled vocabulary endpoint facts, not open-ended translation or tactic recognition. Excludes .5–1 ft ambiguous changes. Validation used in earlier research decisions, not unseen Testing. No direct comparison to first pilot: data and targets changed. Choice accuracy ranks full answer+EOS likelihoods; free generation strict exact normalized answer. One seed; no significance claim.'}
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Complete:',json.dumps({'seconds':report['duration_seconds'],'updates':updates,'generation_accuracy':{c:r['strict_answer_accuracy'] for c,r in after_generation.items()}}),flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',action='store_true')
    run(Path(__file__).resolve().parents[2],parser.parse_args().train)
