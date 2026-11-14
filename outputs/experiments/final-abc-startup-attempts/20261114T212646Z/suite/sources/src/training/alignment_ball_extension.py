"""Authorized cumulative V1 Ball extension. Explicit stages; never starts stage2 automatically."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import time

import torch
from transformers import GenerationConfig
from src.data.alignment_ball_extension import extension_records, target_fact
from src.data.movement_pairs import file_hash
from src.models.frozen_encoder import load_frozen_encoder
from src.models.language import load_frozen_language
from src.models.relationship_language import IdentifiedObjectProjector
from src.models.ball_language import assemble_extension_prompt
from src.models.single_object_language import collate_prompts, answer_nll
from src.training.alignment_single_object import training_order


def write_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def summarize(rows, predictions):
    correct = [r['target'] == p for r, p in zip(rows, predictions)]
    def group(indices):
        ix = list(indices)
        return {'correct':sum(correct[i] for i in ix), 'count':len(ix), 'accuracy':sum(correct[i] for i in ix)/len(ix)}
    return {**group(range(len(rows))),
        'by_family':{k:group(i for i,r in enumerate(rows) if r['kind']==k) for k in sorted({r['kind'] for r in rows})},
        'by_question':{k:group(i for i,r in enumerate(rows) if r['key']==k) for k in sorted({r['key'] for r in rows})},
        'by_game':{g:group(i for i,r in enumerate(rows) if r['game_id']==g) for g in sorted({r['game_id'] for r in rows})},
        'predictions':predictions, 'sample_ids':[r['sample_id'] for r in rows]}


def review_stage(baseline, final):
    details = {}
    for method in ('choice', 'generation'):
        old_ok = True
        for family in ('x_direction', 'y_direction', 'separation'):
            delta = 100*(final[method]['matched']['by_family'][family]['accuracy']-baseline[method]['matched']['by_family'][family]['accuracy'])
            details[method+'/'+family+'/change_pp'] = delta
            old_ok &= delta >= -5-1e-8
        new = final[method]['matched']['by_family']['ball_movement']['accuracy']
        initial = baseline[method]['matched']['by_family']['ball_movement']['accuracy']
        zero = final[method]['zero']['by_family']['ball_movement']['accuracy']
        contrast = final[method]['contrasting']['by_family']['ball_movement']['accuracy']
        gain_ok = new-initial >= .1-1e-8 if initial < .9 else new >= initial-.05
        details[method+'/new'] = {'initial':initial, 'final':new, 'gain_pp':100*(new-initial),
            'zero':zero, 'contrasting':contrast, 'old_retention_pass':bool(old_ok),
            'gain_pass':bool(gain_ok), 'input_controls_pass':bool(new-max(zero,contrast)>=.1-1e-8)}
    accepted = all(details[m+'/new'][k] for m in ('choice','generation') for k in ('old_retention_pass','gain_pass','input_controls_pass'))
    return {'heuristics_pass':accepted, 'details':details,
        'next_action':'Review accepted stage1 for stage2' if accepted else 'Stop expansion and report failed review criteria; no automatic alternative',
        'limits':'Development heuristics; both scoring methods reported; not significance or a benchmark.'}


def run(root, stage, train=False, preflight_only=False):
    if not train and not preflight_only:
        raise ValueError('Choose --train or --preflight-only')
    root = Path(root)
    plan_path = root/'configs/alignment_v1_ball_old_interface_plan.json'
    plan = json.loads(plan_path.read_text())
    cfg = plan['stages'][stage-1]
    base = root/'outputs/alignment'/plan['experiment_name']
    out = base/f'stage{stage}'
    saved = root/'outputs/checkpoints/alignment'/plan['experiment_name']/f'stage{stage}'
    if out.exists() or saved.exists():
        raise FileExistsError('Preserve existing run; inspect state rather than overwriting')
    if stage == 2:
        previous = json.loads((base/'stage1/results.json').read_text())
        if not previous['review']['heuristics_pass']:
            raise ValueError('Stage1 review failed; stage2 is not authorized by the conditional plan')
        source = root/previous['checkpoint']
        assert file_hash(source) == previous['checkpoint_sha256']
    else:
        source = root/plan['initialization']['mlp']
        assert file_hash(source) == plan['initialization']['mlp_sha256']
    if not torch.backends.mps.is_available():
        raise RuntimeError('Host MPS access required')
    started = time.perf_counter()
    torch.set_num_threads(8)
    torch.manual_seed(42)
    original = root/plan['initialization']['mlp']
    encoder_path = root/plan['initialization']['encoder']
    assert file_hash(original) == plan['initialization']['mlp_sha256']
    assert file_hash(encoder_path) == plan['initialization']['encoder_sha256']
    receipt = json.loads((root/'outputs/training/frozen_encoder_manifest.json').read_text())
    manifest_path = root/'data/processed/nets_movement_v1/manifest.json'
    assert file_hash(manifest_path) == receipt['pair_manifest_sha256']
    records = extension_records(root, stage)
    assert len(records['Training']) == cfg['train_qa'] and len(records['Validation']) == cfg['validation_qa']
    manifest = json.loads(manifest_path.read_text())
    # Recheck every selected H10 history against its original partition file, without opening Testing.
    audited = 0
    for game, part in sorted(manifest['assignments'].items()):
        if part not in records:
            continue
        wanted = {r['sample_id']:r for r in records[part] if r['game_id']==game}
        with gzip.open(manifest_path.parent/f'{game}.h10.jsonl.gz', 'rt') as stream:
            for line in stream:
                raw = json.loads(line)
                if raw['sample_id'] in wanted:
                    r = wanted.pop(raw['sample_id'])
                    assert raw['input_xy'] == r['input_xy']
                    assert target_fact(r, torch.tensor(raw['input_xy'], dtype=torch.float32).tolist()) == r['target']
                    audited += 1
        assert not wanted
    assert audited == sum(map(len, records.values()))
    encoder = load_frozen_encoder(encoder_path)
    encoder_versions = [p._version for p in encoder.parameters()]
    features = {}
    for part, rows in records.items():
        xy = torch.tensor([r['input_xy'] for r in rows], dtype=torch.float32)
        full = torch.cat([encoder(chunk)['context'] for chunk in xy.split(64)])
        selected = torch.zeros(len(rows), 2, 96)
        for i,r in enumerate(rows):
            selected[i,:len(r['objects'])] = full[i,r['objects']]
        features[part] = selected.to('mps')
    tokenizer, llm, llm_config = load_frozen_language(root, 'mps')
    versions = [p._version for p in llm.parameters()]
    projector = IdentifiedObjectProjector(llm.config.hidden_size, **llm_config['projector']).to('mps')
    bundle = torch.load(source, map_location='cpu', weights_only=True)
    assert bundle['llm_revision'] == llm_config['revision']
    projector.load_state_dict(bundle['projector_state'], strict=True)
    initial = {k:v.detach().cpu().clone() for k,v in projector.state_dict().items()}
    source_hash = file_hash(source)

    def make(part, row, answer=None, zero=False):
        i = row['scene_index']
        f = features[part][i:i+1,:len(row['objects'])]
        if zero:
            f = torch.zeros_like(f)
        return assemble_extension_prompt(tokenizer, llm, projector(f), row, row['target'] if answer is None else answer)

    def frozen_check():
        assert versions == [p._version for p in llm.parameters()]
        assert encoder_versions == [p._version for p in encoder.parameters()]
        assert all(not p.requires_grad and p.grad is None for model in (llm,encoder) for p in model.parameters())
        assert file_hash(source) == source_hash
        assert file_hash(original) == plan['initialization']['mlp_sha256']
        assert file_hash(encoder_path) == plan['initialization']['encoder_sha256']

    # Non-training preflight: full parameter gradients, correct object positions, prefix/answer masking.
    preflight = []
    for family in sorted({r['kind'] for r in records['Training']}):
        row = next(r for r in records['Training'] if r['kind']==family)
        projector.zero_grad(set_to_none=True)
        b = make('Training', row)
        assert (b['labels'][:,:b['prefix_length']] == -100).all()
        assert b['labels'][0,-1].item() == tokenizer.eos_token_id
        assert (b['labels'] != -100).sum().item() == b['answer_tokens']
        projected = projector(features['Training'][row['scene_index']:row['scene_index']+1,:len(row['objects'])])
        for j,pos in enumerate(b['object_vector_positions']):
            assert torch.equal(b['inputs_embeds'][:,pos], projected[:,j])
        batch = collate_prompts([b])
        value = llm(**batch, use_cache=False).loss
        value.backward()
        norms = [p.grad.norm().item() for p in projector.parameters()]
        assert all(torch.isfinite(p.grad).all() for p in projector.parameters()) and all(n>0 for n in norms)
        preflight.append({'family':family,'answer_tokens':b['answer_tokens'],'gradient_norms':norms,'positions':b['object_vector_positions']})
    projector.zero_grad(set_to_none=True)
    assert all(torch.equal(v.detach().cpu(), initial[k]) for k,v in projector.state_dict().items())
    frozen_check()
    del b, batch, projected, value
    torch.mps.empty_cache()
    if preflight_only:
        print(json.dumps({'preflight_passed':True, 'audited':audited, 'checks':preflight}), flush=True)
        return
    out.mkdir(parents=True)
    saved.mkdir(parents=True)
    write_json(out/'preflight.json', {'passed':True,'audited_targets_and_source_histories':audited,'checks':preflight,
        'initial_mlp_equal_original':stage==1,'source':str(source.relative_to(root)),'source_sha256':source_hash,
        'no_optimizer_steps':True,'frozen_checks':True})
    write_json(out/'selection.json', {'records':records,'plan':plan})
    torch.save({'features':{p:f.cpu() for p,f in features.items()},'records':records}, saved/'scenes.pt')
    torch.save({'projector_state':initial,'llm_revision':llm_config['revision'],'stage':stage,'epoch':0}, saved/'initial.pt')
    write_json(out/'source_hashes.json', {str(p.relative_to(root)):file_hash(p) for p in
        [Path(__file__),root/'src/data/alignment_ball_extension.py',root/'src/models/ball_language.py',plan_path,
         root/'src/models/single_object_language.py', root/'src/models/relationship_language.py',manifest_path,source,encoder_path]})

    @torch.no_grad()
    def evaluate(part='Validation'):
        projector.eval()
        rows = records[part]
        choices, generations = {}, {}
        for zero in (False, True):
            selected = list({r['key']:r for r in rows}.values()) if zero else rows
            scores, texts = {}, {}
            candidates = [(r,a) for r in selected for a in r['options']]
            for start in range(0,len(candidates),4):
                chunk = candidates[start:start+4]
                batch = collate_prompts([make(part,r,a,zero) for r,a in chunk])
                output = llm(inputs_embeds=batch['inputs_embeds'],attention_mask=batch['attention_mask'],use_cache=False)
                sums, counts = answer_nll(output.logits,batch['labels'])
                assert torch.isfinite(sums).all()
                for (r,a),nll,n in zip(chunk,sums.cpu().tolist(),counts.cpu().tolist()):
                    scores.setdefault(r['sample_id'],{})[a] = {'log_likelihood':-nll,'tokens':n}
                del output, batch
            for i,r in enumerate(selected):
                b = make(part,r,zero=zero)
                prefix = b['inputs_embeds'][:,:b['prefix_length']]
                ids = llm.generate(inputs_embeds=prefix,attention_mask=torch.ones(prefix.shape[:2],device='mps',dtype=torch.long),
                    do_sample=False,use_model_defaults=False,generation_config=GenerationConfig(max_new_tokens=8,do_sample=False,
                    eos_token_id=llm.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id,use_cache=True))
                texts[r['sample_id']] = tokenizer.decode(ids[0],skip_special_tokens=True).strip()
                if not zero and (i+1)%150==0:
                    print(f'Evaluation stage{stage} {part}: generated {i+1}/{len(selected)}',flush=True)
            if zero:
                key_scores = {r['key']:scores[r['sample_id']] for r in selected}
                key_texts = {r['key']:texts[r['sample_id']] for r in selected}
                scores = {r['sample_id']:key_scores[r['key']] for r in rows}
                texts = {r['sample_id']:key_texts[r['key']] for r in rows}
            name = 'zero' if zero else 'matched'
            choices[name] = summarize(rows,[max(scores[r['sample_id']],key=lambda a:scores[r['sample_id']][a]['log_likelihood']) for r in rows])
            choices[name]['option_scores'] = scores
            generations[name] = summarize(rows,[texts[r['sample_id']].lower().rstrip('.').strip() for r in rows])
            generations[name]['raw_outputs'] = texts
            if not zero:
                choices['contrasting'] = summarize(rows,[max(scores[rows[r['swap_index']]['sample_id']],key=lambda a:scores[rows[r['swap_index']]['sample_id']][a]['log_likelihood']) for r in rows])
                generations['contrasting'] = summarize(rows,[texts[rows[r['swap_index']]['sample_id']].lower().rstrip('.').strip() for r in rows])
        frozen_check()
        torch.mps.empty_cache()
        return {'choice':choices,'generation':generations}

    print('Preflight passed; measuring complete initial Validation',flush=True)
    baseline = evaluate()
    write_json(out/'baseline.json', baseline)
    print('Initial families:',json.dumps(baseline['generation']['matched']['by_family']),flush=True)
    optimizer = torch.optim.AdamW(projector.parameters(),lr=1e-5,weight_decay=.01,foreach=False)
    generator = torch.Generator().manual_seed(42)
    history, updates = [], 0
    for epoch in range(1,5):
        projector.train()
        order = training_order(records['Training'],cfg['effective_batch'],generator)
        assert sorted(order) == list(range(len(order)))
        total_loss, total_tokens = 0., 0
        for start in range(0,len(order),cfg['effective_batch']):
            indices = order[start:start+cfg['effective_batch']]
            assert set(Counter(records['Training'][i]['kind'] for i in indices).values()) == {2}
            denominator = sum(len(tokenizer(records['Training'][i]['target'],add_special_tokens=False)['input_ids'])+1 for i in indices)
            optimizer.zero_grad(set_to_none=True)
            for i in indices:  # microbatch ONE, summed answer-token objective
                b = make('Training',records['Training'][i])
                assert b['answer_tokens'] <= denominator
                batch = collate_prompts([b])
                loss = llm(**batch,use_cache=False).loss
                assert torch.isfinite(loss)
                (loss*b['answer_tokens']/denominator).backward()
                total_loss += loss.item()*b['answer_tokens']
                total_tokens += b['answer_tokens']
                del b,batch,loss
            norm = torch.nn.utils.clip_grad_norm_(projector.parameters(),1.,foreach=False)
            assert torch.isfinite(norm) and norm>0
            optimizer.step()
            updates += 1
            if updates%25 == 0:
                write_json(out/'live.json', {'stage':stage,'epoch':epoch,'updates':updates,'total_updates':1200,'online_training_token_nll':total_loss/total_tokens,'elapsed_seconds':time.perf_counter()-started})
                print(f'Stage{stage} epoch{epoch} updates={updates}/1200 NLL={total_loss/total_tokens:.5f}',flush=True)
        frozen_check()
        torch.save({'projector_state':projector.state_dict(),'optimizer_state':optimizer.state_dict(),
            'llm_revision':llm_config['revision'],'epoch':epoch,'updates':updates,'stage':stage,'plan':plan,
            'source_sha256':source_hash,'shuffle_state':generator.get_state()},saved/f'epoch{epoch}.pt')
        metrics = evaluate()
        write_json(out/f'epoch{epoch}_evaluation.json',metrics)
        history.append({'epoch':epoch,'updates':updates,'online_training_token_nll':total_loss/total_tokens,
            'choice':{k:v['by_family'] for k,v in metrics['choice'].items()},
            'generation':{k:v['by_family'] for k,v in metrics['generation'].items()}})
        write_json(out/'progress.json',history)
        print('Epoch complete:',json.dumps(history[-1]),flush=True)
    assert updates == 1200
    final = metrics
    changes = {k:(v.detach().cpu()-initial[k]).norm().item() for k,v in projector.state_dict().items()}
    assert all(v>0 for v in changes.values())
    checkpoint = saved/'epoch4.pt'
    reloaded = torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert all(torch.equal(v.detach().cpu(),reloaded['projector_state'][k]) for k,v in projector.state_dict().items())
    report = {'status':'complete','stage':stage,'plan':plan,'baseline':baseline,'final':final,'history':history,
        'checkpoint':str(checkpoint.relative_to(root)),'checkpoint_sha256':file_hash(checkpoint),
        'source_sha256':source_hash,'updates':updates,'projector_parameter_change_l2':changes,
        'frozen_and_original_preservation_checks_passed':True,'testing_accessed':False,'duration_seconds':time.perf_counter()-started,
        'review':review_stage(baseline,final) if stage==1 else {'requires_review':True},
        'limits':'One seed; reused Validation; recorded/extrapolated Ball coordinates; coordinate QA is not evidence of possession or activity benefit. No best-epoch selection.'}
    write_json(out/'results.json',report)
    print('COMPLETE',json.dumps({'stage':stage,'review':report['review'],'seconds':report['duration_seconds']}),flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',type=int,choices=(1,2),required=True)
    parser.add_argument('--train',action='store_true')
    parser.add_argument('--preflight-only',action='store_true')
    args = parser.parse_args()
    run(Path(__file__).resolve().parents[2],args.stage,args.train,args.preflight_only)
