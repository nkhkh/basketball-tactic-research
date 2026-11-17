"""B2 QA alignment: incompatible Training answers in EVERY QA stage, from the original fresh projector.

Stages 1-5 reproduce configs/alignment_v2_cumulative_1_7b.json exactly (cumulative replay,
seeded per-stage order, fresh AdamW per stage, summed answer+EOS CE / effective-batch
DONOR-target tokens, fixed final epochs, original matched/zero/contrasting option and
max-8 greedy evaluations). Stage 6 reproduces original temporal arm B (group QA only,
2000 updates, mean of six per-example token-mean losses, 750 group + 750 individual
Validation NLL initial/each epoch, final 750 greedy descriptions at max 256), but starts
from B2's OWN stage-5 projector. Only the projector learns; encoder (cached features)
and pinned Qwen stay frozen. Validation is always correctly paired.

    run(root)                       # plan only, writes nothing
    run(root, preflight=True)       # MPS/Qwen checks, no optimizer constructed
    run(root, train=True[, resume=True])   # needs suite execution_lock.json + source lock
    audit(root[, write=True])       # independent CPU audit of saved QA artifacts
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import statistics
import time

from src.data.movement_pairs import file_hash
from src.training import b2_preparation as bp

CHECKPOINT_EVERY = 25
TOTAL_UPDATES = 7700
GROUP_STAGE = 6


# ----------------------------------------------------------------------------- config / paths
def load_config(root):
    return bp.runtime_config(root)


def paths(root):
    """Every path the QA runner may write. Pure; creates nothing."""
    p = bp.paths(root); out, saved = p['out'], p['saved']
    p.update(preflight=out / 'preflight.json', live=out / 'live.json', pause=out / 'pause.json',
             started=out / 'started.json', complete=out / 'complete.json', audit=out / 'audit.json',
             process_lock=out / 'process.lock')
    for stage in range(1, GROUP_STAGE + 1):
        p[f'stage{stage}_out'] = out / f'stage{stage}'; p[f'stage{stage}_saved'] = saved / f'stage{stage}'
    p['final_checkpoint'] = saved / f'stage{GROUP_STAGE}' / 'epoch4.pt'
    return p


def stage_spec(cfg, stage):
    """Executable per-stage recipe taken from the historical configs (plan parity checked in preparation)."""
    if stage < GROUP_STAGE:
        c = cfg['individual_recipe']['curriculum'][stage - 1]; batch = c['effective_batch']
        return {'stage': stage, 'name': c['name'], 'kind': 'individual', 'train_qa': c['train_qa'],
                'validation_qa': c['validation_qa'], 'epochs': c['epochs'], 'effective_batch': batch,
                'learning_rate': c['learning_rate'], 'updates': c['updates'], 'updates_per_epoch': c['train_qa'] // batch,
                'per_family': batch // stage, 'weight_decay': cfg['individual_recipe']['optimizer']['weight_decay'],
                'clip': cfg['individual_recipe']['optimizer']['clip']}
    g = cfg['group_recipe']
    return {'stage': GROUP_STAGE, 'name': 'group_temporal', 'kind': 'group', 'train_qa': g['new_questions_per_epoch'],
            'validation_group_qa': 750, 'validation_individual_qa': 750, 'epochs': g['epochs'],
            'effective_batch': g['new_batch'], 'learning_rate': g['learning_rate'], 'updates': g['updates_per_arm'],
            'updates_per_epoch': g['updates_per_epoch'], 'weight_decay': g['weight_decay'], 'clip': g['gradient_clip'],
            'generation_max_tokens': g['generation_max_tokens'], 'generation_batch': g['generation_batch']}


def all_specs(cfg):
    specs = [stage_spec(cfg, s) for s in range(1, GROUP_STAGE + 1)]
    assert sum(s['updates'] for s in specs) == TOTAL_UPDATES
    assert all(s['updates'] == s['epochs'] * s['updates_per_epoch'] for s in specs)
    return specs


# ----------------------------------------------------------------------------- state validation
def validate_individual_state(state, spec):
    epoch, position, updates, order = state['epoch'], state['position'], state['updates'], state['order']
    epochs, batch, n, per = spec['epochs'], spec['effective_batch'], spec['train_qa'], spec['updates_per_epoch']
    if not 1 <= epoch <= epochs + 1:
        raise ValueError(f'Invalid epoch {epoch}')
    if order is None:
        if position != 0 or updates != (epoch - 1) * per:
            raise ValueError(f'Inconsistent boundary epoch={epoch} position={position} updates={updates}')
    else:
        if epoch > epochs or sorted(order) != list(range(n)):
            raise ValueError('Saved order invalid for this stage')
        if position % batch or not 0 <= position <= n or updates != (epoch - 1) * per + position // batch:
            raise ValueError(f'Inconsistent boundary epoch={epoch} position={position} updates={updates}')
    return True


def validate_group_state(state, spec):
    epoch, position, updates = state['epoch'], state['position'], state['updates']
    batch, n, per = spec['effective_batch'], spec['train_qa'], spec['updates_per_epoch']
    if not 1 <= epoch <= spec['epochs'] + 1 or position % batch or not 0 <= position <= n:
        raise ValueError(f'Invalid group boundary epoch={epoch} position={position}')
    if epoch == spec['epochs'] + 1 and position:
        raise ValueError('Position must be 0 after the final epoch')
    if updates != (epoch - 1) * per + position // batch:
        raise ValueError(f'Update count {updates} inconsistent with epoch {epoch} position {position}')
    return True


def adam_steps(optimizer_state):
    return sorted({int(float(v['step'])) for v in optimizer_state['state'].values()})


# ----------------------------------------------------------------------------- generic training loops
def individual_epochs(rows, spec, optimizer, parameters, generator, state, example_loss, denominator,
                      save_recovery, finish_epoch, check=lambda: None, every=CHECKPOINT_EVERY, order_fn=None):
    """Original cumulative-stage loop. example_loss(i)->(sums[1], counts[1]) for the DONOR target of row i;
    denominator(i) is that row's donor answer+EOS token count. Mutates and checkpoints ``state``."""
    import torch
    if order_fn is None:
        from src.training.alignment_single_object import training_order as order_fn
    batch = spec['effective_batch']; per_family = batch // len({r['kind'] for r in rows})
    while state['epoch'] <= spec['epochs']:
        if state['order'] is None:
            order = order_fn(rows, batch, generator)
            if sorted(order) != list(range(len(rows))):
                raise RuntimeError('Order does not cover every row once')
            state.update(order=order, position=0, online_sum=0., online_tokens=0)
        order = state['order']
        while state['position'] < len(order):
            check()
            indices = order[state['position']:state['position'] + batch]
            if set(Counter(rows[i]['kind'] for i in indices).values()) != {per_family}:
                raise RuntimeError('Family balance of the original sampler violated')
            tokens = [denominator(i) for i in indices]; total = sum(tokens)
            optimizer.zero_grad(set_to_none=True)
            for i, expected in zip(indices, tokens):
                sums, counts = example_loss(i)
                if not torch.isfinite(sums).all():
                    raise FloatingPointError(f'Non-finite loss at row {i}')
                if int(counts.sum()) != expected:
                    raise RuntimeError(f'Donor-target token count mismatch at row {i}')
                (sums.sum() / total).backward()
                state['online_sum'] += float(sums.detach().sum()); state['online_tokens'] += int(counts.sum())
                del sums, counts
            norm = torch.nn.utils.clip_grad_norm_(parameters, spec['clip'], foreach=False)
            if not torch.isfinite(norm):
                raise FloatingPointError('Non-finite gradient norm')
            optimizer.step(); state['updates'] += 1; state['position'] += len(indices)
            if state['updates'] % every == 0:
                save_recovery(state)
        save_recovery(state)
        finish_epoch(state)
        state.update(epoch=state['epoch'] + 1, order=None, position=0)
        save_recovery(state)
    if state['updates'] != spec['updates']:
        raise RuntimeError(f'Stage ended with {state["updates"]} != {spec["updates"]} updates')


def group_epochs(rows, spec, optimizer, parameters, state, example_mean, save_recovery, finish_epoch,
                 check=lambda: None, every=CHECKPOINT_EVERY, order_fn=None, batch_check=None):
    """Original arm-B loop: mean over the batch of per-example DONOR answer+EOS token-mean CE."""
    import torch
    if order_fn is None:
        from src.training.alignment_temporal_team import new_order as order_fn
    batch_size = spec['effective_batch']
    while state['epoch'] <= spec['epochs']:
        order = order_fn(rows, state['epoch'])
        while state['position'] < spec['train_qa']:
            check()
            batch = order[state['position']:state['position'] + batch_size]
            if batch_check is not None:
                batch_check(batch)
            optimizer.zero_grad(set_to_none=True); batch_loss = 0.
            for i in batch:
                mean = example_mean(i)
                if not torch.isfinite(mean):
                    raise FloatingPointError(f'Non-finite loss at row {i}')
                (mean / len(batch)).backward(); batch_loss += float(mean.detach()); del mean
            norm = torch.nn.utils.clip_grad_norm_(parameters, spec['clip'], foreach=False)
            if not torch.isfinite(norm):
                raise FloatingPointError('Non-finite gradient norm')
            optimizer.step(); state['updates'] += 1; state['position'] += len(batch)
            state['loss_sum'] += batch_loss; state['examples'] += len(batch)
            if state['updates'] % every == 0:
                save_recovery(state)
        save_recovery(state)
        finish_epoch(state)
        state.update(epoch=state['epoch'] + 1, position=0, loss_sum=0., examples=0)
        save_recovery(state)
    if state['updates'] != spec['updates']:
        raise RuntimeError(f'Group stage ended with {state["updates"]} != {spec["updates"]} updates')


# ----------------------------------------------------------------------------- generic evaluations
def individual_evaluation(rows, option_nll, generate, generation_batch, choice_batch=4):
    """Exact original stage evaluation: matched, zero-input (one per question key) and contrasting (swap_index)."""
    from src.training.alignment_ball_extension import summarize
    choices = {}; generations = {}
    for zero in (False, True):
        selected = list({r['key']: r for r in rows}.values()) if zero else rows
        scores = {}; texts = {}; candidates = [(r, a) for r in selected for a in r['options']]
        for start in range(0, len(candidates), choice_batch):
            chunk = candidates[start:start + choice_batch]
            for (r, a), (value, count) in zip(chunk, option_nll(chunk, zero)):
                scores.setdefault(r['sample_id'], {})[a] = {'log_likelihood': -value, 'tokens': count}
        for start in range(0, len(selected), generation_batch):
            chunk = selected[start:start + generation_batch]
            texts.update({r['sample_id']: v for r, v in zip(chunk, generate(chunk, zero))})
        if zero:
            keys = {r['key']: scores[r['sample_id']] for r in selected}; words = {r['key']: texts[r['sample_id']] for r in selected}
            scores = {r['sample_id']: keys[r['key']] for r in rows}; texts = {r['sample_id']: words[r['key']] for r in rows}
        mode = 'zero' if zero else 'matched'
        best = lambda s: max(s, key=lambda a: s[a]['log_likelihood'])
        choices[mode] = summarize(rows, [best(scores[r['sample_id']]) for r in rows]); choices[mode]['option_scores'] = scores
        generations[mode] = summarize(rows, [texts[r['sample_id']].lower().rstrip('.').strip() for r in rows])
        generations[mode]['raw_outputs'] = texts
        if not zero:
            choices['contrasting'] = summarize(rows, [best(scores[rows[r['swap_index']]['sample_id']]) for r in rows])
            generations['contrasting'] = summarize(rows, [texts[rows[r['swap_index']]['sample_id']].lower().rstrip('.').strip() for r in rows])
    return {'choice': choices, 'generation': generations}


def group_validation(group_rows, individual_rows, example_nll, check=lambda: None):
    """Initial/per-epoch teacher-forced token-mean NLL on 750 group + 750 individual correctly paired questions."""
    report = {}
    for individual in (False, True):
        values = individual_rows if individual else group_rows; accum = {}
        for i, r in enumerate(values):
            check(); accum.setdefault(r['kind'] if individual else r['module'], []).append(example_nll(i, individual))
        report['old' if individual else 'new'] = {k: {'questions': len(v), 'mean_example_token_nll': sum(v) / len(v)}
                                                  for k, v in accum.items()}
    return report


def score_generation(row, text, scorer=None, audit_text=None):
    if scorer is None:
        from src.evaluation.temporal_team_wording_controlled import evaluate as scorer
    if audit_text is None:
        from src.evaluation.temporal_team_wording_controlled_report import clause_audit_text as audit_text
    form = bp.answer_form(row)
    return {'qa_id': row['qa_id'], 'module': row['module'], 'family': row['family'], 'question': row['question'],
            'target': row['answer'], 'answer': text, 'primary_score': scorer(text, row, form),
            'secondary_clause_score': scorer(audit_text(text), row, form)}


def generation_metrics(predictions):
    return {m: {'count': len(v), 'primary_factual_accuracy': sum(r['primary_score']['all_facts_correct'] for r in v) / len(v),
                'secondary_clause_factual_accuracy': sum(r['secondary_clause_score']['all_facts_correct'] for r in v) / len(v),
                'primary_claim_f1': sum(r['primary_score']['claim_f1'] for r in v) / len(v)}
            for m in bp.MODULES for v in [[r for r in predictions if r['module'] == m]]}


# ----------------------------------------------------------------------------- donor views
def individual_training_targets(rows, donors):
    """Recipient keeps question/movement/IDs; only the supervised answer becomes the donor's."""
    return [{**r, 'target': rows[donors[i]]['target'], 'donor_index': donors[i],
             'donor_sample_id': rows[donors[i]]['sample_id'], 'correct_target': r['target']} for i, r in enumerate(rows)]


def stage_training_records(training, stage):
    scope = training[:600 * stage]
    assert Counter(r['kind'] for r in scope) == Counter({k: 600 for k in bp.INDIVIDUAL_FAMILIES[:stage]})
    assert all(r['donor_index'] < 600 * stage for r in scope)
    return scope


def target_receipt(rows, donors, kind):
    if kind == 'individual':
        return [{'recipient': rows[i]['sample_id'], 'donor': rows[j]['sample_id'], 'target': rows[j]['target']}
                for i, j in enumerate(donors)]
    return [{'recipient': rows[i]['qa_id'], 'donor': rows[j]['qa_id'], 'target': rows[j]['answer']} for i, j in enumerate(donors)]


# ----------------------------------------------------------------------------- plan
def plan(root):
    root = Path(root); cfg = load_config(root); p = paths(root)
    state = {k: p[k].exists() for k in ('preparation', 'source_lock', 'preflight', 'execution_lock', 'started', 'complete')}
    return {'mode': 'plan_only_no_side_effects', 'run_name': bp.RUN_NAME, 'activity_run_name': bp.ACTIVITY_RUN_NAME,
            'suite': bp.SUITE, 'plan_path': bp.PLAN, 'name_override': cfg['name_override'],
            'stages': all_specs(cfg), 'total_updates': TOTAL_UPDATES, 'existing_state': state,
            'runtime_note': 'The old individual curriculum complete.json duration (7619 s) covers a RESUMED process only, not all five stages',
            'paths': {k: str(v) for k, v in p.items()}}


# ----------------------------------------------------------------------------- run
def run(root, train=False, resume=False, preflight=False):
    """Default: plan only (no writes). preflight/train require host MPS and prepared metadata."""
    root = Path(root)
    if resume and not train:
        raise ValueError('resume requires train')
    if train and preflight:
        raise ValueError('preflight and train are separate explicit modes')
    if not train and not preflight:
        return plan(root)
    p = paths(root)
    with bp.process_lock(p['out']):
        if p['complete'].exists():
            raise FileExistsError('B2 QA alignment already complete')
        if train and p['started'].exists() and not resume:
            raise FileExistsError('Training already started; use resume for the exact saved protocol')
        if train and resume and not p['started'].exists():
            raise FileNotFoundError('Nothing to resume')
        _execute(root, p, train, resume)
    return {k: str(v) for k, v in p.items()}


def _execute(root, p, train, resume):
    import torch
    from src.models.language_v2 import load_frozen_v2_language
    from src.models.relationship_language import IdentifiedObjectProjector
    from src.models.temporal_team_language import TemporalTeamProjector, scaled_groups, compile_description, assemble_description
    from src.models.ball_language import assemble_extension_prompt
    from src.models.single_object_language import collate_prompts
    from src.models.alignment_answer_loss import answer_only_nll
    from src.models.alignment_generation import generate_prefixes

    if not torch.backends.mps.is_available():
        raise RuntimeError('Host MPS required')
    bp.check_deadline(root)
    cfg = load_config(root); specs = all_specs(cfg)
    prep, idonors, gdonors = bp.verify_preparation(root)
    # Exact manifest equality before the first optimizer launch; afterwards every locked file is still verified.
    lock = bp.verify_source_lock(root, require_same_manifest=not p['started'].exists()) if p['source_lock'].exists() else None
    if train and lock is None:
        raise FileNotFoundError('Suite source_lock.json required before training')
    hashes = {k: file_hash(p[k]) for k in ('protocol', 'preparation', 'donor_individual', 'donor_group')}
    hashes['source_lock'] = file_hash(p['source_lock']) if lock else None
    torch.set_num_threads(2)

    # Cached frozen-encoder features only (no encoder forward, no new preprocessing).
    rows = bp.individual_rows(root); grows, manifest = bp.group_rows(root)
    gcfg = cfg['group_recipe']
    old = torch.load(root / gcfg['old_feature_cache'], map_location='cpu', weights_only=True)
    assert old['records'] == rows and old['encoder_sha256'] == gcfg['encoder_sha256']
    cache = torch.load(root / manifest['feature_cache'], map_location='cpu', weights_only=True)
    index = {sid: i for i, sid in enumerate(cache['scene_ids'])}; gfeatures = {}
    for part, n in (('Training', 3000), ('Validation', 750)):
        gfeatures[part] = scaled_groups(cache['temporal_tokens'][[index[r['scene_id']] for r in grows[part]]])
        assert gfeatures[part].shape == (n, 9, 96) and torch.isfinite(gfeatures[part]).all()
    del cache
    itraining = individual_training_targets(rows['Training'], idonors)

    tokenizer, llm, lc = load_frozen_v2_language(root, 'mps')
    assert lc['revision'] == cfg['plan']['models']['qwen_revision'] and lc['dtype'] == 'float32' and llm.config.hidden_size == 2048
    versions = [q._version for q in llm.parameters()]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42); projector = IdentifiedObjectProjector(2048, input_dim=96, hidden_dim=512).to('mps')
    fresh = torch.load(root / cfg['fresh_checkpoint'], map_location='cpu', weights_only=True)
    assert file_hash(root / cfg['fresh_checkpoint']) == cfg['fresh_checkpoint_sha256'] and fresh['optimizer_steps'] == 0
    fresh_state = fresh['projector_state']
    ifeatures = {k: v.to('mps') for k, v in old['features'].items()}; gfeatures = {k: v.to('mps') for k, v in gfeatures.items()}
    correct_plans = {part: [compile_description(tokenizer, r['question'], r['answer'], r['module']) for r in v] for part, v in grows.items()}
    donor_plans = [compile_description(tokenizer, r['question'], grows['Training'][gdonors[i]]['answer'], r['module'])
                   for i, r in enumerate(grows['Training'])]
    for i, plan_i in enumerate(donor_plans):
        assert plan_i['segments'] == correct_plans['Training'][i]['segments'] and plan_i['target'] == correct_plans['Training'][gdonors[i]]['target']
    donor_tokens = [len(tokenizer(r['target'], add_special_tokens=False)['input_ids']) + 1 for r in itraining]

    state_box = {'mlp': projector}

    def individual_prompt(part, row, answer=None, zero=False, leaf=None):
        f = ifeatures[part][row['scene_index']:row['scene_index'] + 1, :len(row['objects'])] if leaf is None else leaf
        if zero:
            f = torch.zeros_like(f)
        return assemble_extension_prompt(tokenizer, llm, state_box['mlp'](f), row, row['target'] if answer is None else answer)

    def group_prompt(part, i, plan_i=None, leaf=None):
        f = gfeatures[part][i].unsqueeze(0) if leaf is None else leaf
        return assemble_description(llm, state_box['mlp'](f), plan_i or (donor_plans[i] if part == 'Training' else correct_plans[part][i]))

    def frozen_check(full=False):
        assert versions == [q._version for q in llm.parameters()]
        assert all(not q.requires_grad and q.grad is None for q in llm.parameters())
        if lock is not None:
            bp.verify_source_lock(root, include_large=full, include_docs=full)

    def check():
        bp.check_deadline(root)

    def grads_ok(module):
        return all(q.grad is not None and torch.isfinite(q.grad).all() and q.grad.norm() > 0 for q in module.parameters())

    def snapshot(module):
        return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}

    def same(module, reference):
        return all(torch.equal(v.detach().cpu(), reference[k]) for k, v in module.state_dict().items()) and \
            sorted(module.state_dict()) == sorted(reference)

    # ------------------------------------------------------------------ global preflight
    if not p['preflight'].exists():
        if train:
            raise FileNotFoundError('Run preflight first; the parent locks its hash before any optimizer update')
        projector.load_state_dict(fresh_state, strict=True); assert same(projector, fresh_state)
        initial = snapshot(projector); report = {'individual': [], 'group': []}; timings = {'individual_fb': [], 'group_fb': []}
        for family in bp.INDIVIDUAL_FAMILIES:
            i = next(k for k, r in enumerate(itraining) if r['kind'] == family); row = itraining[i]
            projector.zero_grad(set_to_none=True)
            leaf = ifeatures['Training'][row['scene_index']:row['scene_index'] + 1, :len(row['objects'])].detach().clone().requires_grad_(True)
            tick = time.perf_counter(); b = individual_prompt('Training', row, leaf=leaf)
            assert (b['labels'][:, :b['prefix_length']] == -100).all() and int(b['labels'][0, -1]) == tokenizer.eos_token_id
            sums, counts = answer_only_nll(llm, collate_prompts([b])); assert int(counts.sum()) == donor_tokens[i] == b['answer_tokens']
            (sums.sum() / counts.sum()).backward(); torch.mps.synchronize(); timings['individual_fb'].append(time.perf_counter() - tick)
            assert grads_ok(projector) and torch.isfinite(sums).all()
            vector_norms = leaf.grad.norm(dim=-1).flatten().tolist(); assert len(vector_norms) == len(row['objects']) and min(vector_norms) > 0
            with torch.no_grad():
                c = individual_prompt('Training', rows['Training'][i])
                prefix_same = c['prefix_length'] == b['prefix_length'] and bool(torch.equal(
                    c['inputs_embeds'][:, :c['prefix_length']], b['inputs_embeds'][:, :b['prefix_length']].detach()))
            assert prefix_same and row['target'] != row['correct_target']
            report['individual'].append({'family': family, 'recipient': row['sample_id'], 'donor': row['donor_sample_id'],
                                         'donor_answer_plus_eos_tokens': int(counts.sum()), 'input_vector_gradient_norms': vector_norms,
                                         'prefix_identical_to_correct_pairing': prefix_same, 'prefix_tokens': b['prefix_length']})
        projector.zero_grad(set_to_none=True); assert same(projector, initial)
        selected = [next(r for r in rows['Validation'] if r['kind'] == f and r['target'] == a)
                    for f in bp.INDIVIDUAL_FAMILIES for a in next(r['options'] for r in rows['Validation'] if r['kind'] == f)]
        with torch.no_grad():
            projector.eval(); prompts = [individual_prompt('Validation', r) for r in selected]
            single = [generate_prefixes(llm, tokenizer, [b])[0] for b in prompts]
            batched = [v for k in range(0, len(prompts), 8) for v in generate_prefixes(llm, tokenizer, prompts[k:k + 8])]
            singles_nll = [answer_only_nll(llm, collate_prompts([b])) for b in prompts]
            batch_nll = answer_only_nll(llm, collate_prompts(prompts[:4]))
            nll_diff = max(abs(float(singles_nll[k][0].sum()) - float(batch_nll[0][k])) for k in range(4))
            donor_rows = [itraining[next(k for k, r in enumerate(itraining) if r['kind'] == f)] for f in bp.INDIVIDUAL_FAMILIES]
            donor_gen = generate_prefixes(llm, tokenizer, [individual_prompt('Training', r) for r in donor_rows])
            correct_gen = generate_prefixes(llm, tokenizer, [individual_prompt('Training', rows['Training'][r['scene_index']]) for r in donor_rows])
            tick = time.perf_counter(); generate_prefixes(llm, tokenizer, prompts[:8]); torch.mps.synchronize()
            individual_generation_seconds = (time.perf_counter() - tick) / 8
        assert donor_gen == correct_gen
        # Group stage: fresh tensors stand in for B2 stage-5 (not yet trained); same architecture/interface.
        torch.manual_seed(42); temporal = TemporalTeamProjector(2048, input_dim=96, hidden_dim=512).to('mps')
        temporal.load_state_dict(fresh_state, strict=True); assert same(temporal, fresh_state); state_box['mlp'] = temporal
        for family in sorted({r['family'] for r in grows['Training']}):
            i = next(k for k, r in enumerate(grows['Training']) if r['family'] == family)
            temporal.zero_grad(set_to_none=True); leaf = gfeatures['Training'][i:i + 1].detach().clone().requires_grad_(True)
            tick = time.perf_counter(); b = group_prompt('Training', i, leaf=leaf)
            assert (b['labels'][:, :b['prefix_length']] == -100).all() and int(b['labels'][0, -1]) == tokenizer.eos_token_id
            sums, counts = answer_only_nll(llm, collate_prompts([b])); assert int(counts.sum()) == len(donor_plans[i]['target'])
            (sums.sum() / counts.sum()).backward(); torch.mps.synchronize(); timings['group_fb'].append(time.perf_counter() - tick)
            assert grads_ok(temporal); norms = leaf.grad.norm(dim=-1).flatten().tolist(); assert len(norms) == 9 and min(norms) > 0
            with torch.no_grad():
                c = group_prompt('Training', i, plan_i=correct_plans['Training'][i])
                prefix_same = c['prefix_length'] == b['prefix_length'] and bool(torch.equal(
                    c['inputs_embeds'][:, :c['prefix_length']], b['inputs_embeds'][:, :b['prefix_length']].detach()))
            assert prefix_same
            report['group'].append({'family': family, 'recipient': grows['Training'][i]['qa_id'],
                                    'donor': grows['Training'][gdonors[i]]['qa_id'], 'donor_answer_plus_eos_tokens': int(counts.sum()),
                                    'nine_input_gradient_norms': norms, 'prefix_identical_to_correct_pairing': prefix_same})
        temporal.zero_grad(set_to_none=True); assert same(temporal, fresh_state)
        ids = [next(k for k, r in enumerate(grows['Training']) if r['module'] == m) for m in bp.MODULES]
        with torch.no_grad():
            temporal.eval(); gprompts = [group_prompt('Training', k) for k in ids]
            gsingle = [generate_prefixes(llm, tokenizer, [b], max_new_tokens=16)[0] for b in gprompts]
            gbatched = generate_prefixes(llm, tokenizer, gprompts, max_new_tokens=16)
            gcorrect = generate_prefixes(llm, tokenizer, [group_prompt('Training', k, plan_i=correct_plans['Training'][k]) for k in ids], max_new_tokens=16)
            vtimes = []
            for individual in (False, True):
                for k in range(6):
                    tick = time.perf_counter()
                    if individual:
                        state_box['mlp'] = projector; answer_only_nll(llm, collate_prompts([individual_prompt('Validation', rows['Validation'][k])]))
                    else:
                        state_box['mlp'] = temporal; answer_only_nll(llm, collate_prompts([group_prompt('Validation', k)]))
                    torch.mps.synchronize(); vtimes.append(time.perf_counter() - tick)
            state_box['mlp'] = temporal
            tick = time.perf_counter(); generate_prefixes(llm, tokenizer, [group_prompt('Validation', k) for k in range(4)],
                                                          max_new_tokens=gcfg['generation_max_tokens']); torch.mps.synchronize()
            group_generation_seconds = (time.perf_counter() - tick) / 4
        assert gcorrect == gbatched
        state_box['mlp'] = projector; frozen_check(full=True)
        assert file_hash(root / gcfg['encoder']) == gcfg['encoder_sha256']
        fb_i = statistics.median(timings['individual_fb']); fb_g = statistics.median(timings['group_fb'])
        bp.write(p['preflight'], {
            'passed': True, 'optimizer_constructed': False, 'optimizer_steps': 0, 'projector_unchanged': True,
            'individual_family_checks': report['individual'], 'group_family_checks': report['group'],
            'individual_short_generation_batched_matches_single': single == batched,
            'group_generation_batched_matches_single': gsingle == gbatched,
            'generation_independent_of_donor_target': True, 'prefix_and_padding_masked_eos_supervised': True,
            'donor_token_denominators_verified': True, 'all_projector_parameters_finite_nonzero_gradients': True,
            'option_scoring_batch4_vs_single_max_abs_nll_difference': nll_diff,
            'option_scoring_tolerance_note': 'Recorded, not gated: original option scoring used batch 4 and declared no tolerance',
            'group_stage_check_weights': 'original fresh tensors (B2 stage-5 does not exist yet); stage-6 parity rechecked at transition',
            'frozen_qwen_versions_unchanged': True, 'encoder_not_run_cached_features_hash_verified': True,
            'seconds_individual_forward_backward_median': fb_i, 'seconds_group_forward_backward_median': fb_g,
            'seconds_validation_nll_per_QA_median': statistics.median(vtimes),
            'seconds_individual_generation_per_QA': individual_generation_seconds,
            'seconds_group_generation_per_QA_max256': group_generation_seconds,
            'rough_training_hours_excluding_evaluation': (fb_i * 37200 + fb_g * 12000) / 3600,
            'sampled_driver_allocated_bytes': torch.mps.driver_allocated_memory(),
            'preparation_sha256': hashes['preparation'], 'donor_individual_sha256': hashes['donor_individual'],
            'donor_group_sha256': hashes['donor_group'], 'source_lock_sha256': hashes['source_lock'],
            'runtime_is_estimate_not_guarantee': True})
        del b, c, sums, counts, prompts, gprompts, leaf, temporal; state_box['mlp'] = projector
        torch.mps.empty_cache()
    pre = bp.read(p['preflight']); assert pre['passed'] and pre['preparation_sha256'] == hashes['preparation']
    if not train:
        print('B2 PREFLIGHT COMPLETE; no optimizer constructed', flush=True); return
    if pre['source_lock_sha256'] != hashes['source_lock']:
        raise RuntimeError('Preflight ran against a different source lock')
    elock = bp.verify_execution_lock(root); hashes['execution_lock'] = file_hash(p['execution_lock'])
    if not p['started'].exists():
        bp.write(p['started'], {'status': 'started', 'execution_lock_sha256': hashes['execution_lock'], 'started_unix': time.time()})
    started = time.perf_counter(); verify_full = lambda: frozen_check(full=True)
    verify_full(); bp.verify_reference_lock(root, bp.read(p['reference_lock']))
    total_updates = 0; boundary = {'stage': None}

    def live(status, spec, state, extra=None):
        bp.write(p['live'], {'status': status, 'stage': spec['stage'], 'name': spec['name'], 'epoch': state['epoch'],
                             'updates_in_stage': state['updates'], 'target_stage_updates': spec['updates'],
                             'total_updates': total_updates + state['updates'], 'target_total_updates': TOTAL_UPDATES,
                             'elapsed_this_process_seconds': time.perf_counter() - started, **(extra or {})})

    def recovery_bundle(spec, state, generator=None):
        bundle = {'projector_state': state_box['mlp'].state_dict(), 'optimizer_state': state_box['optimizer'].state_dict(),
                  'stage': spec['stage'], 'kind': spec['kind'], 'cpu_rng': torch.get_rng_state(), 'mps_rng': torch.mps.get_rng_state(),
                  'python_rng': random.getstate(), 'source_sha256': state_box['source_sha256'],
                  **{f'{k}_sha256': v for k, v in hashes.items()}, **{k: v for k, v in state.items()}}
        if generator is not None:
            bundle['shuffle_state'] = generator.get_state()
        return bundle

    def load_recovery(path, spec, validate):
        state = torch.load(path, map_location='cpu', weights_only=True)
        for k, v in hashes.items():
            if state[f'{k}_sha256'] != v:
                raise RuntimeError(f'Recovery {k} hash differs from the current lock')
        if state['stage'] != spec['stage'] or state['source_sha256'] != state_box['source_sha256']:
            raise RuntimeError('Recovery checkpoint belongs to another stage/source')
        validate(state, spec)
        steps = adam_steps(state['optimizer_state'])
        if steps != ([state['updates']] if state['updates'] else []):
            raise RuntimeError(f'Adam steps {steps} != updates {state["updates"]}')
        return state

    def restore_rng(state):
        torch.set_rng_state(state['cpu_rng']); torch.mps.set_rng_state(state['mps_rng']); random.setstate(state['python_rng'])

    def save_epoch_checkpoint(path, bundle):
        if path.exists():
            saved = torch.load(path, map_location='cpu', weights_only=True)
            assert all(torch.equal(saved['projector_state'][k], v.detach().cpu()) for k, v in bundle['projector_state'].items())
        else:
            bp_save(path, bundle)

    try:
        for spec in specs:
            stage = spec['stage']; out, saved = p[f'stage{stage}_out'], p[f'stage{stage}_saved']; boundary['stage'] = stage
            if (out / 'results.json').exists():
                done = bp.read(out / 'results.json'); assert file_hash(root / done['checkpoint']) == done['checkpoint_sha256']
                total_updates += done['updates']; continue
            out.mkdir(parents=True, exist_ok=True); saved.mkdir(parents=True, exist_ok=True); verify_full()
            if stage == 1:
                source = root / cfg['fresh_checkpoint']; source_state = fresh_state
            else:
                previous = bp.read(p[f'stage{stage - 1}_out'] / 'results.json'); source = root / previous['checkpoint']
                assert file_hash(source) == previous['checkpoint_sha256']
                source_state = torch.load(source, map_location='cpu', weights_only=True)['projector_state']
            state_box['source_sha256'] = file_hash(source)
            if spec['kind'] == 'individual':
                projector.load_state_dict(source_state, strict=True); state_box['mlp'] = projector
            else:
                torch.manual_seed(42); state_box['mlp'] = TemporalTeamProjector(2048, input_dim=96, hidden_dim=512).to('mps')
                state_box['mlp'].load_state_dict(source_state, strict=True)
            mlp = state_box['mlp']
            if not same(mlp, source_state):
                raise RuntimeError(f'Stage {stage} start tensors differ from the B2 source checkpoint')
            initial = snapshot(mlp)
            if (saved / 'initial.pt').exists():
                prior = torch.load(saved / 'initial.pt', map_location='cpu', weights_only=True)
                assert prior['source_sha256'] == state_box['source_sha256'] and all(torch.equal(prior['projector_state'][k], v) for k, v in initial.items())
            else:
                bp_save(saved / 'initial.pt', {'projector_state': initial, 'source_sha256': state_box['source_sha256'],
                                              'optimizer_steps': 0, 'stage': stage, 'llm_revision': lc['revision']})
            if spec['kind'] == 'individual':
                records = {'Training': stage_training_records(itraining, stage), 'Validation': rows['Validation'][:150 * stage]}
                bp.write_once(out / 'training_targets.json', target_receipt(rows['Training'][:600 * stage], idonors[:600 * stage], 'individual'))
                total_updates = _individual_stage(locals())
            else:
                bp.write_once(out / 'training_targets.json', target_receipt(grows['Training'], gdonors, 'group'))
                total_updates = _group_stage(locals())
        assert total_updates == TOTAL_UPDATES; verify_full(); bp.verify_reference_lock(root, bp.read(p['reference_lock']))
        results = [bp.read(p[f'stage{s}_out'] / 'results.json') for s in range(1, GROUP_STAGE + 1)]
        final = results[-1]
        bp.write(p['complete'], {'status': 'complete', 'stages': GROUP_STAGE, 'optimizer_updates': TOTAL_UPDATES,
                                 'stage_checkpoints': {r['stage']: {'checkpoint': r['checkpoint'], 'sha256': r['checkpoint_sha256'],
                                                                    'updates': r['updates']} for r in results},
                                 'final_checkpoint': final['checkpoint'], 'final_checkpoint_sha256': final['checkpoint_sha256'],
                                 'final_group_generation_metrics': final['metrics'], 'fixed_final_epochs': True,
                                 'validation_correctly_paired': True, 'testing_opened': False, 'classification_run': False,
                                 'duration_this_process_seconds': time.perf_counter() - started,
                                 'duration_note': 'Covers this process only; a resumed run does not record total wall time'})
        bp.write(p['live'], {'status': 'complete', 'total_updates': TOTAL_UPDATES})
        print('B2_QA_COMPLETE', json.dumps(final['metrics']), flush=True)
    except KeyboardInterrupt:
        bp.write(p['pause'], {'status': 'paused', 'reason': 'SIGINT_or_deadline', 'stage': boundary['stage'],
                              'last_saved_boundary': boundary.get('saved'), 'resume': 'run(root, train=True, resume=True)',
                              'unsaved_partial_updates_discarded': True})
        raise


def bp_save(path, bundle):
    import torch
    path = Path(path); tmp = path.with_suffix('.tmp'); torch.save(bundle, tmp); tmp.replace(path)


def _individual_stage(ctx):
    """Stage 1-5 body; uses the closures prepared in _execute."""
    import torch
    from src.models.single_object_language import collate_prompts
    from src.models.alignment_answer_loss import answer_only_nll
    from src.models.alignment_generation import generate_prefixes
    g = ctx; spec, stage, out, saved, records = g['spec'], g['stage'], g['out'], g['saved'], g['records']
    mlp, llm, tokenizer = g['mlp'], g['llm'], g['tokenizer']; make = g['individual_prompt']
    state_box, root = g['state_box'], g['root']; check, frozen_check = g['check'], g['frozen_check']
    initial, total_before = g['initial'], g['total_updates']; donor_tokens = g['donor_tokens']
    write_once_json = bp.write_once
    write_once_json(out / 'selection.json', {'records': records, 'spec': spec})
    if not (out / 'preflight.json').exists():
        checks = []
        for family in sorted({r['kind'] for r in records['Training']}):
            row = next(r for r in records['Training'] if r['kind'] == family); mlp.zero_grad(set_to_none=True)
            b = make('Training', row, answer=row['target'])
            assert (b['labels'][:, :b['prefix_length']] == -100).all() and int(b['labels'][0, -1]) == tokenizer.eos_token_id
            sums, counts = answer_only_nll(llm, collate_prompts([b])); (sums.sum() / counts.sum()).backward()
            assert int(counts.sum()) == donor_tokens[row['scene_index']]
            assert all(q.grad is not None and torch.isfinite(q.grad).all() and q.grad.norm() > 0 for q in mlp.parameters())
            checks.append({'family': family, 'donor_answer_tokens': int(counts.sum()), 'gradient_norms': [q.grad.norm().item() for q in mlp.parameters()]})
        mlp.zero_grad(set_to_none=True)
        assert all(torch.equal(v.detach().cpu(), initial[k]) for k, v in mlp.state_dict().items())
        selected = [next(r for r in records['Validation'] if r['kind'] == f and r['target'] == a)
                    for f in sorted({r['kind'] for r in records['Validation']}) for a in next(r['options'] for r in records['Validation'] if r['kind'] == f)]
        with torch.no_grad():
            prompts = [make('Validation', r) for r in selected]
            single = [generate_prefixes(llm, tokenizer, [b])[0] for b in prompts]
            batched = [v for k in range(0, len(prompts), 8) for v in generate_prefixes(llm, tokenizer, prompts[k:k + 8])]
        equal = single == batched; frozen_check()
        bp.write(out / 'preflight.json', {'passed': True, 'no_optimizer_steps': True, 'checks': checks,
                                          'batched_generation_matches_single': equal,
                                          'generation_batch': g['cfg']['individual_recipe']['evaluation']['generation_batch'] if equal else 1,
                                          'fresh_initialization': stage == 1, 'source_sha256': state_box['source_sha256'],
                                          'training_targets': 'incompatible donor answers'})
        del b, sums, counts, prompts; torch.mps.empty_cache()
    generation_batch = bp.read(out / 'preflight.json')['generation_batch']

    @torch.no_grad()
    def evaluate():
        mlp.eval()
        def option_nll(chunk, zero):
            batch = collate_prompts([make('Validation', r, a, zero) for r, a in chunk])
            sums, counts = answer_only_nll(llm, batch); assert torch.isfinite(sums).all()
            return list(zip(sums.cpu().tolist(), counts.cpu().tolist()))
        def generate(chunk, zero):
            check(); return generate_prefixes(llm, tokenizer, [make('Validation', r, zero=zero) for r in chunk])
        result = individual_evaluation(records['Validation'], option_nll, generate, generation_batch)
        frozen_check(); torch.mps.empty_cache(); mlp.train(); return result

    if (out / 'baseline.json').exists():
        baseline = bp.read(out / 'baseline.json')
    else:
        if (saved / 'last.pt').exists():
            raise RuntimeError('Baseline missing after training began')
        print('B2 initial Validation stage', stage, flush=True); baseline = evaluate(); bp.write(out / 'baseline.json', baseline)
    optimizer = torch.optim.AdamW(mlp.parameters(), lr=spec['learning_rate'], weight_decay=spec['weight_decay'], foreach=False)
    state_box['optimizer'] = optimizer; generator = torch.Generator().manual_seed(42)
    state = {'epoch': 1, 'position': 0, 'order': None, 'updates': 0, 'online_sum': 0., 'online_tokens': 0}
    last = saved / 'last.pt'
    if last.exists():
        if not g['resume']:
            raise FileExistsError('Partial stage requires resume')
        saved_state = g['load_recovery'](last, spec, validate_individual_state)
        mlp.load_state_dict(saved_state['projector_state'], strict=True); optimizer.load_state_dict(saved_state['optimizer_state'])
        generator.set_state(saved_state['shuffle_state']); g['restore_rng'](saved_state)
        state = {k: saved_state[k] for k in state}
        print('B2 RESUMED', json.dumps({k: v for k, v in state.items() if k != 'order'}), flush=True)
    history = bp.read(out / 'progress.json') if (out / 'progress.json').exists() else []

    def save_recovery(s):
        bp_save(last, g['recovery_bundle'](spec, s, generator)); g['boundary']['saved'] = {'stage': stage, 'epoch': s['epoch'],
                                                                                              'position': s['position'], 'updates': s['updates']}
        frozen_check(); g['live']('training', spec, s, {'online_training_donor_token_nll': s['online_sum'] / max(s['online_tokens'], 1)})
        print(f'B2 stage{stage} epoch{s["epoch"]}/{spec["epochs"]} updates={s["updates"]}/{spec["updates"]} '
              f'total={total_before + s["updates"]}/{TOTAL_UPDATES}', flush=True)

    def finish_epoch(s):
        epoch = s['epoch']; g['save_epoch_checkpoint'](saved / f'epoch{epoch}.pt', g['recovery_bundle'](spec, s, generator))
        frozen_check(); path = out / f'epoch{epoch}_evaluation.json'
        metrics = bp.read(path) if path.exists() else evaluate()
        if not path.exists():
            bp.write(path, metrics)
        if not any(h['epoch'] == epoch for h in history):
            history.append({'epoch': epoch, 'updates': s['updates'], 'online_training_donor_token_nll': s['online_sum'] / max(s['online_tokens'], 1),
                            'generation': {k: v['by_family'] for k, v in metrics['generation'].items()},
                            'choice': {k: v['by_family'] for k, v in metrics['choice'].items()}})
            bp.write(out / 'progress.json', history)

    individual_epochs(records['Training'], spec, optimizer, list(mlp.parameters()), generator, state,
                      lambda i: answer_only_nll(llm, collate_prompts([make('Training', records['Training'][i], answer=records['Training'][i]['target'])])),
                      lambda i: donor_tokens[i], save_recovery, finish_epoch, check)
    final_path = saved / f'epoch{spec["epochs"]}.pt'; final_state = torch.load(final_path, map_location='cpu', weights_only=True)
    assert all(torch.equal(v.detach().cpu(), final_state['projector_state'][k]) for k, v in mlp.state_dict().items())
    assert adam_steps(final_state['optimizer_state']) == [spec['updates']]
    changes = {k: (v.detach().cpu() - initial[k]).norm().item() for k, v in mlp.state_dict().items()}; assert all(v > 0 for v in changes.values())
    metrics = bp.read(out / f'epoch{spec["epochs"]}_evaluation.json'); total = total_before + spec['updates']
    bp.write(out / 'results.json', {'status': 'complete', 'stage': stage, 'name': spec['name'], 'kind': 'individual', 'spec': spec,
        'baseline': baseline, 'final': metrics, 'history': history, 'updates': spec['updates'], 'cumulative_updates': total,
        'checkpoint': str(final_path.relative_to(root)), 'checkpoint_sha256': file_hash(final_path),
        'source_checkpoint': str((root / g['cfg']['fresh_checkpoint']).relative_to(root)) if stage == 1 else bp.read(g['p'][f'stage{stage - 1}_out'] / 'results.json')['checkpoint'],
        'source_sha256': state_box['source_sha256'], 'parameter_change_l2': changes, 'training_answers': 'incompatible donors (fixed map)',
        'validation_correctly_paired': True, 'checkpoint_rule': 'fixed final epoch', 'generation_batch': generation_batch,
        'backbones_frozen': True, 'thinking_enabled': False, 'testing_accessed': False,
        'training_targets_sha256': file_hash(out / 'training_targets.json')})
    print('B2_STAGE_COMPLETE', stage, json.dumps(metrics['generation']['matched']['by_family']), flush=True)
    return total


def _group_stage(ctx):
    import torch
    from src.models.single_object_language import collate_prompts
    from src.models.alignment_answer_loss import answer_only_nll
    from src.models.alignment_generation import generate_prefixes
    g = ctx; spec, stage, out, saved = g['spec'], g['stage'], g['out'], g['saved']
    mlp, llm, tokenizer, grows, rows = g['state_box']['mlp'], g['llm'], g['tokenizer'], g['grows'], g['rows']
    group_prompt, individual_prompt, check, frozen_check = g['group_prompt'], g['individual_prompt'], g['check'], g['frozen_check']
    initial, total_before, root, donor_plans = g['initial'], g['total_updates'], g['root'], g['donor_plans']
    if not (out / 'preflight.json').exists():
        ids = [next(k for k, r in enumerate(grows['Training']) if r['module'] == m) for m in bp.MODULES]
        with torch.no_grad():
            mlp.eval(); prompts = [group_prompt('Training', k) for k in ids]
            singles = [generate_prefixes(llm, tokenizer, [b], max_new_tokens=16)[0] for b in prompts]
            batched = generate_prefixes(llm, tokenizer, prompts, max_new_tokens=16)
        for family in sorted({r['family'] for r in grows['Training']}):
            i = next(k for k, r in enumerate(grows['Training']) if r['family'] == family); mlp.zero_grad(set_to_none=True)
            s, n = answer_only_nll(llm, collate_prompts([group_prompt('Training', i)])); (s.sum() / n.sum()).backward()
            assert int(n.sum()) == len(donor_plans[i]['target'])
            assert all(q.grad is not None and torch.isfinite(q.grad).all() and q.grad.norm() > 0 for q in mlp.parameters())
        mlp.zero_grad(set_to_none=True); assert all(torch.equal(v.detach().cpu(), initial[k]) for k, v in mlp.state_dict().items())
        frozen_check()
        bp.write(out / 'preflight.json', {'passed': True, 'optimizer_steps': 0, 'source_sha256': g['state_box']['source_sha256'],
                                          'start': 'B2 own stage-5 fixed-final projector (tensor equality verified)',
                                          'eighteen_family_gradients_checked': True, 'batched_short_generation_matches_single': singles == batched,
                                          'generation_batch': spec['generation_batch'] if singles == batched else 1})
        mlp.train(); torch.mps.empty_cache()
    pre = bp.read(out / 'preflight.json')

    @torch.no_grad()
    def validation():
        mlp.eval()
        def nll(i, individual):
            prompt = individual_prompt('Validation', rows['Validation'][i]) if individual else group_prompt('Validation', i)
            s, n = answer_only_nll(llm, collate_prompts([prompt])); assert torch.isfinite(s).all()
            return float(s.sum() / n.sum())
        g['state_box']['mlp'] = mlp
        report = group_validation(grows['Validation'], rows['Validation'], nll, check); mlp.train(); return report

    if (out / 'baseline.json').exists():
        baseline = bp.read(out / 'baseline.json')
    else:
        if (saved / 'last.pt').exists():
            raise RuntimeError('Baseline missing after training began')
        print('B2 initial group Validation', flush=True); baseline = validation(); bp.write(out / 'baseline.json', baseline)
    optimizer = torch.optim.AdamW(mlp.parameters(), lr=spec['learning_rate'], weight_decay=spec['weight_decay'], foreach=False)
    g['state_box']['optimizer'] = optimizer
    state = {'epoch': 1, 'position': 0, 'updates': 0, 'loss_sum': 0., 'examples': 0}; last = saved / 'last.pt'
    if last.exists():
        if not g['resume']:
            raise FileExistsError('Partial stage requires resume')
        saved_state = g['load_recovery'](last, spec, validate_group_state)
        mlp.load_state_dict(saved_state['projector_state'], strict=True); optimizer.load_state_dict(saved_state['optimizer_state'])
        g['restore_rng'](saved_state); state = {k: saved_state[k] for k in state}
        print('B2 RESUMED', json.dumps(state), flush=True)
    else:
        torch.manual_seed(42)

    def save_recovery(s):
        bp_save(last, g['recovery_bundle'](spec, s)); g['boundary']['saved'] = {'stage': stage, **s}; frozen_check()
        g['live']('training', spec, s, {'mean_online_example_donor_token_nll': s['loss_sum'] / max(s['examples'], 1)})
        print(f'B2 stage6 epoch{s["epoch"]}/{spec["epochs"]} updates={s["updates"]}/{spec["updates"]}', flush=True)

    def finish_epoch(s):
        epoch = s['epoch']; g['save_epoch_checkpoint'](saved / f'epoch{epoch}.pt', g['recovery_bundle'](spec, s))
        frozen_check(); path = out / f'epoch{epoch}_validation.json'
        if not path.exists():
            bp.write(path, validation())

    def batch_check(batch):
        if Counter(grows['Training'][i]['module'] for i in batch) != {m: 2 for m in bp.MODULES}:
            raise RuntimeError('Original two-per-module batch policy violated')

    def example_mean(i):
        s, n = answer_only_nll(llm, collate_prompts([group_prompt('Training', i)]))
        if int(n.sum()) != len(donor_plans[i]['target']):
            raise RuntimeError('Donor-target token count mismatch')
        return s.sum() / n.sum()

    group_epochs(grows['Training'], spec, optimizer, list(mlp.parameters()), state, example_mean, save_recovery, finish_epoch,
                 check, batch_check=batch_check)
    final_path = saved / f'epoch{spec["epochs"]}.pt'; final_state = torch.load(final_path, map_location='cpu', weights_only=True)
    assert all(torch.equal(v.detach().cpu(), final_state['projector_state'][k]) for k, v in mlp.state_dict().items())
    assert adam_steps(final_state['optimizer_state']) == [spec['updates']]
    prediction_path = out / 'final_predictions.json'
    predictions = bp.read(prediction_path) if prediction_path.exists() else []
    mlp.eval(); n_val = len(grows['Validation'])
    for start in range(len(predictions), n_val, pre['generation_batch']):
        check(); indices = list(range(start, min(start + pre['generation_batch'], n_val)))
        with torch.no_grad():
            texts = generate_prefixes(llm, tokenizer, [group_prompt('Validation', k) for k in indices], max_new_tokens=spec['generation_max_tokens'])
        predictions.extend(score_generation(grows['Validation'][k], text) for k, text in zip(indices, texts))
        bp.write(prediction_path, predictions)
    assert [r['qa_id'] for r in predictions] == [r['qa_id'] for r in grows['Validation']]
    metrics = generation_metrics(predictions); frozen_check(True)
    changes = {k: (v.detach().cpu() - initial[k]).norm().item() for k, v in mlp.state_dict().items()}; assert all(v > 0 for v in changes.values())
    stage5 = bp.read(g['p']['stage5_out'] / 'results.json'); total = total_before + spec['updates']
    bp.write(out / 'results.json', {'status': 'complete', 'stage': stage, 'name': spec['name'], 'kind': 'group', 'spec': spec,
        'baseline': baseline, 'epoch_validation': [bp.read(out / f'epoch{e}_validation.json') for e in range(1, spec['epochs'] + 1)],
        'metrics': metrics, 'updates': spec['updates'], 'cumulative_updates': total,
        'checkpoint': str(final_path.relative_to(root)), 'checkpoint_sha256': file_hash(final_path),
        'source_checkpoint': stage5['checkpoint'], 'source_sha256': g['state_box']['source_sha256'], 'parameter_change_l2': changes,
        'training_answers': 'incompatible donors (fixed map)', 'validation_correctly_paired': True,
        'checkpoint_rule': 'fixed final epoch', 'testing_opened': False,
        'final_predictions_sha256': file_hash(prediction_path), 'training_targets_sha256': file_hash(out / 'training_targets.json')})
    print('B2_STAGE_COMPLETE 6', json.dumps(metrics), flush=True)
    return total


# ----------------------------------------------------------------------------- audit
def audit(root, write=False):
    """Independent CPU audit: donor maps rebuilt, targets/chain/Adam/final hashes, saved metric replay. No model loads."""
    import torch
    from src.training.alignment_ball_extension import summarize
    root = Path(root); p = paths(root); cfg = load_config(root); specs = all_specs(cfg); problems = []
    prep, idonors, gdonors = bp.verify_preparation(root)
    rows = bp.individual_rows(root); grows, _ = bp.group_rows(root); scorer = bp.CachedScorer()
    if bp.individual_donors(rows['Training'], cfg['pairing_seed']) != idonors:
        problems.append('individual donor map does not rebuild')
    if bp.group_donors(grows['Training'], cfg['pairing_seed'], scorer) != gdonors:
        problems.append('group donor map does not rebuild')
    report = {'stages': {}, 'source_lock_verified': False, 'reference_lock_verified': False}
    previous = bp.read(p['protocol'])['fresh_checkpoint']; previous_state = torch.load(root / previous, map_location='cpu', weights_only=True)['projector_state']
    total = 0
    for spec in specs:
        stage = spec['stage']; out, saved = p[f'stage{stage}_out'], p[f'stage{stage}_saved']
        if not (out / 'results.json').exists():
            problems.append(f'stage {stage} incomplete'); break
        result = bp.read(out / 'results.json'); entry = {'updates': result['updates']}
        if file_hash(root / result['checkpoint']) != result['checkpoint_sha256']:
            problems.append(f'stage {stage} checkpoint hash')
        final = torch.load(root / result['checkpoint'], map_location='cpu', weights_only=True)
        initial = torch.load(saved / 'initial.pt', map_location='cpu', weights_only=True)['projector_state']
        if not all(torch.equal(initial[k], previous_state[k]) for k in previous_state):
            problems.append(f'stage {stage} did not start from B2 own preceding tensors')
        if adam_steps(final['optimizer_state']) != [spec['updates']] or result['updates'] != spec['updates']:
            problems.append(f'stage {stage} optimizer steps')
        if not all(torch.isfinite(v).all() for v in final['projector_state'].values()):
            problems.append(f'stage {stage} non-finite weights')
        receipt = bp.read(out / 'training_targets.json')
        expected = target_receipt(rows['Training'][:600 * stage], idonors[:600 * stage], 'individual') if spec['kind'] == 'individual' \
            else target_receipt(grows['Training'], gdonors, 'group')
        if receipt != expected:
            problems.append(f'stage {stage} training targets differ from the donor map')
        if spec['kind'] == 'individual':
            vrows = rows['Validation'][:150 * stage]; ev = bp.read(out / f'epoch{spec["epochs"]}_evaluation.json')
            for mode in ('matched', 'zero'):
                s = ev['choice'][mode]['option_scores']
                choice = summarize(vrows, [max(s[r['sample_id']], key=lambda a: s[r['sample_id']][a]['log_likelihood']) for r in vrows])
                gen = summarize(vrows, [ev['generation'][mode]['raw_outputs'][r['sample_id']].lower().rstrip('.').strip() for r in vrows])
                if choice['correct'] != ev['choice'][mode]['correct'] or gen['correct'] != ev['generation'][mode]['correct']:
                    problems.append(f'stage {stage} {mode} replay')
            s = ev['choice']['matched']['option_scores']
            contrast = summarize(vrows, [max(s[vrows[r['swap_index']]['sample_id']], key=lambda a: s[vrows[r['swap_index']]['sample_id']][a]['log_likelihood']) for r in vrows])
            if contrast['correct'] != ev['choice']['contrasting']['correct']:
                problems.append(f'stage {stage} contrasting replay')
            entry['final_generation_matched'] = ev['generation']['matched']['by_family']
        else:
            predictions = bp.read(out / 'final_predictions.json')
            if [r['qa_id'] for r in predictions] != [r['qa_id'] for r in grows['Validation']]:
                problems.append('stage 6 prediction order')
            rescored = [score_generation(row, r['answer']) for row, r in zip(grows['Validation'], predictions)]
            if rescored != predictions:
                problems.append('stage 6 generation scores do not replay')
            if generation_metrics(predictions) != result['metrics']:
                problems.append('stage 6 metrics do not replay')
            entry['final_group_metrics'] = result['metrics']; entry['generations_replayed'] = len(predictions)
        report['stages'][stage] = entry; total += result['updates']
        previous_state = final['projector_state']
    report['total_updates'] = total
    if total != TOTAL_UPDATES:
        problems.append(f'total updates {total}')
    try:
        from src.evaluation.b2_audit_recovery import verify_source_lock
        verify_source_lock(root); report['source_lock_verified'] = True
    except Exception as error:
        problems.append(f'source lock: {error}')
    try:
        bp.verify_reference_lock(root, bp.read(p['reference_lock'])); report['reference_lock_verified'] = True
    except Exception as error:
        problems.append(f'reference lock: {error}')
    report.update(status='PASS' if not problems else 'FAIL', problems=problems, llm_or_encoder_forwards=0, optimizer_steps=0,
                  donor_maps_rebuilt=not any('donor map' in x for x in problems))
    if write:
        bp.write(p['audit'], report)
    return report


def final_alignment(root):
    """Final B2 projector for the activity stage (both modes start here, never from an activity-fit checkpoint)."""
    done = bp.read(paths(root)['complete'])
    if file_hash(Path(root) / done['final_checkpoint']) != done['final_checkpoint_sha256']:
        raise RuntimeError('Final B2 checkpoint hash changed')
    return {'checkpoint': done['final_checkpoint'], 'sha256': done['final_checkpoint_sha256']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--preflight', action='store_true'); parser.add_argument('--train', action='store_true')
    parser.add_argument('--resume', action='store_true'); parser.add_argument('--audit', action='store_true')
    args = parser.parse_args(argv); root = Path(__file__).resolve().parents[2]
    result = audit(root, write=True) if args.audit else run(root, train=args.train, resume=args.resume, preflight=args.preflight)
    print(json.dumps(result, indent=2, default=str))
    return result


if __name__ == '__main__':
    main()
