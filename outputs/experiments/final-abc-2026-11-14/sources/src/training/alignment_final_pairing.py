"""Direction B: original group-QA alignment arm B with Training answers reassigned.

Final-study control (FINAL_RESEARCH_EXPERIMENT_SCOPE_2026_11_14.md, section 3).
Same pre-group V2 warm start, frozen encoder277 features, frozen pinned Qwen3-1.7B,
3000 Training group QA, 4 epochs x 500 updates, batch 6 (two per G1/G2/G3),
AdamW 5e-5/wd .01/clip 1, fixed epoch4 checkpoint, as the original arm B in
src/training/alignment_temporal_team.py. The ONLY change: each Training recipient keeps
its own question and nine movement vectors but is supervised with the answer of one
fixed donor from the same (module, family) and a different history. Validation stays
correctly paired.

Import is side-effect free and loads no model. Modes:
  python -m src.training.alignment_final_pairing             # print plan only, no writes
  python -m src.training.alignment_final_pairing --prepare   # CPU: donor map + source lock
  python -m src.training.alignment_final_pairing --preflight # MPS/Qwen checks, no optimizer
  python -m src.training.alignment_final_pairing --train [--resume]
The historical runner/config are never edited; outputs go only to this run's own dirs.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import fcntl
import gzip
import json
from pathlib import Path
import random
import shutil
import statistics
import time

from src.data.movement_pairs import file_hash

CONFIG = 'configs/alignment_final_pairing.json'
RUNNER = 'src/training/alignment_final_pairing.py'
TEST = 'tests/test_final_pairing.py'
DEADLINE = 'outputs/experiments/final-abc-2026-11-14/deadline.json'
MODULES = ('G1', 'G2', 'G3')
ARM = 'B'

PARITY_KEYS = ('dataset', 'warm_checkpoint', 'warm_sha256', 'old_feature_cache', 'encoder', 'encoder_sha256',
               'seed', 'epochs', 'new_questions_per_epoch', 'new_batch', 'microbatch', 'updates_per_epoch',
               'updates_per_arm', 'learning_rate', 'optimizer', 'weight_decay', 'gradient_clip',
               'checkpoint_every_updates', 'generation_batch', 'generation_max_tokens', 'encoder_frozen')
CODE_SOURCES = ('src/models/temporal_team_language.py', 'src/models/language_v2.py', 'src/models/ball_language.py',
                'src/models/single_object_language.py', 'src/models/relationship_language.py', 'src/models/language.py',
                'src/models/alignment_answer_loss.py', 'src/models/alignment_generation.py',
                'src/evaluation/temporal_team_wording_controlled.py',
                'src/evaluation/temporal_team_wording_controlled_report.py',
                'src/evaluation/temporal_team_wording_score.py', 'src/data/temporal_team.py',
                'src/data/movement_pairs.py')




def write(path, value):
    path = Path(path); tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n'); tmp.replace(path)


def write_once(path, value):
    """Write if absent; otherwise require identical content (never overwrite)."""
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(value, allow_nan=False)):
            raise RuntimeError(f'{path} already exists with different content; refusing to overwrite')
    else:
        write(path, value)


def load_config(root):
    return json.loads((Path(root) / CONFIG).read_text())


def check_deadline(root, cfg=None):
    """Enforce an optional shared deadline. Never creates, edits or resets the file."""
    run_paths = Path(root) / ((cfg or {}).get('deadline_file') or DEADLINE)
    if not run_paths.exists():
        return None
    donor = json.loads(run_paths.read_text())
    if time.time() >= donor['stop_work_unix']:
        raise KeyboardInterrupt('Hard experiment deadline: retain saved boundary; work incomplete')
    return donor


@contextmanager
def process_lock(directory):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    guard = (directory / 'process.lock').open('w')
    try:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        guard.close(); raise RuntimeError(f'Another process holds {directory}/process.lock; never run duplicates')
    try:
        yield
    finally:
        fcntl.flock(guard, fcntl.LOCK_UN); guard.close()


def paths(root, cfg=None, output_root=None):
    """Every path this run may write. Pure: creates nothing."""
    root = Path(root); cfg = cfg or load_config(root); base = Path(output_root) if output_root else root
    name = cfg['run_name']; out = base / 'outputs/alignment' / name; saved = base / 'outputs/checkpoints/alignment' / name
    ao, ad = out / ARM, saved / ARM
    run_paths = {'out': out, 'saved': saved, 'arm_out': ao, 'arm_saved': ad,
         'protocol': out / 'protocol.json', 'source_hashes': out / 'source_hashes.json', 'sources': out / 'sources',
         'donor_map': out / 'donor_map.json', 'donor_summary': out / 'donor_summary.json',
         'preparation': out / 'preparation.json', 'preflight': out / 'preflight.json',
         'feasibility': out / 'feasibility.json', 'execution_lock': out / 'execution_lock.json',
         'live': out / 'live.json', 'pause': out / 'pause.json', 'complete': out / 'complete.json',
         'process_lock': out / 'process.lock', 'baseline': ao / 'baseline.json',
         'final_predictions': ao / 'final_predictions.json', 'arm_complete': ao / 'complete.json',
         'initial_checkpoint': ad / 'initial.pt', 'last_checkpoint': ad / 'last.pt',
         'final_checkpoint': ad / f'epoch{cfg["epochs"]}.pt'}
    for epoch_index in range(1, cfg['epochs'] + 1):
        run_paths[f'epoch{epoch_index}_validation'] = ao / f'epoch{epoch_index}_validation.json'
        run_paths[f'epoch{epoch_index}_checkpoint'] = ad / f'epoch{epoch_index}.pt'
    return run_paths


def as_strings(run_paths):
    return {key: str(value) for key, value in run_paths.items()}


def policy_parity(cfg, original):
    """Return {key: (ours, original)} for every protocol field that differs."""
    return {key: (cfg.get(key), original.get(key)) for key in PARITY_KEYS if cfg.get(key) != original.get(key)}


def assert_owned_paths(root, cfg, run_paths):
    """Outputs must be this run's own dirs, never the inherited original run's."""
    if cfg['run_name'] == cfg['original_run_name']:
        raise ValueError('run_name must differ from the original run')
    if run_paths['out'].name != cfg['run_name'] or run_paths['saved'].name != cfg['run_name']:
        raise ValueError('Output directories must be named after this run')
    root = Path(root).resolve()
    for inherited in (cfg['warm_checkpoint'], cfg['correct_pairing_reference_checkpoint'], cfg['encoder'],
                      cfg['old_feature_cache'], cfg['dataset']):
        target = (root / inherited).resolve()
        for mine in (run_paths['out'], run_paths['saved']):
            mine = Path(mine).resolve()
            if target == mine or mine in target.parents or target in mine.parents:
                raise ValueError(f'Output {mine} overlaps inherited path {target}')


def save_checkpoint(path, bundle):
    import torch
    tmp = Path(path).with_suffix('.tmp'); torch.save(bundle, tmp); tmp.replace(path)




def stratum_key(row, stratum=('module', 'family')):
    return tuple(row[key] for key in stratum)


def verify_donor_map(rows, donors, stratum=('module', 'family')):
    count = len(rows)
    if len(donors) != count or sorted(donors) != list(range(count)):
        raise ValueError('Donor map is not a bijection')
    for index, donor in enumerate(donors):
        if donor == index:
            raise ValueError(f'Row {index} is its own donor')
        if stratum_key(rows[index], stratum) != stratum_key(rows[donor], stratum):
            raise ValueError(f'Row {index} donor {donor} crosses strata')
        if rows[index]['scene_id'] == rows[donor]['scene_id']:
            raise ValueError(f'Row {index} donor {donor} shares a history')
    return True


def build_donor_map(rows, seed, stratum=('module', 'family')):
    """Deterministic bijective donor index per row; no self/same-history donors.

    Strata in sorted key order; members in file order are shuffled by one
    random.Random(seed) stream, then each takes the next member's answer (single cycle).
    """
    groups = defaultdict(list)
    for index, record in enumerate(rows):
        groups[stratum_key(record, stratum)].append(index)
    rng = random.Random(seed); donors = [None] * len(rows)
    for key in sorted(groups):
        members = list(groups[key])
        if len(members) < 2:
            raise ValueError(f'Stratum {key} has fewer than two rows; no valid donor')
        rng.shuffle(members)
        for key, index in enumerate(members):
            donors[index] = members[(key + 1) % len(members)]
    verify_donor_map(rows, donors, stratum)
    return donors


def _claim_targets(row):
    keyed = {((correct_prompt.get('window', 'Earlier_vs_Later'), correct_prompt['quantity']) if row['module'] == 'G3' else correct_prompt['quantity']): correct_prompt['target']
             for correct_prompt in row['claims']}
    if len(keyed) != len(row['claims']):
        raise ValueError(f'Duplicate claim keys in {row["qa_id"]}')
    return keyed


def claim_agreement(recipient, donor):
    """(matched, total) structured facts: donor answer's claim targets vs recipient's own.

    G1/G2 answers do not name a window, so they are keyed by quantity; G3 by (window, quantity).
    """
    if stratum_key(recipient) != stratum_key(donor):
        raise ValueError('Claims compared across strata')
    expected, given = _claim_targets(recipient), _claim_targets(donor)
    if set(expected) != set(given):
        raise ValueError('Incompatible claim structure')
    return sum(expected[key] == given[key] for key in expected), len(expected)


def answer_form(row):
    return 'short_sentences' if row['module'] == 'G3' else 'full_sentences'


def donor_records(rows, donors, scorer=None):
    records = []
    for index, donor in enumerate(donors):
        record, source = rows[index], rows[donor]; matched, total = claim_agreement(record, source)
        rec = {'recipient_index': index, 'donor_index': donor, 'recipient_qa_id': record['qa_id'], 'donor_qa_id': source['qa_id'],
               'recipient_scene_id': record['scene_id'], 'donor_scene_id': source['scene_id'],
               'module': record['module'], 'family': record['family'], 'same_question': record['question'] == source['question'],
               'same_game': record['game_id'] == source['game_id'], 'exact_answer_match': record['answer'] == source['answer'],
               'pattern_match': record['pattern'] == source['pattern'], 'claims_matched': matched, 'claims_total': total}
        if scorer is not None:
            score = scorer(source['answer'], record, answer_form(record))
            rec['scorer_all_facts_correct'] = bool(score['all_facts_correct'])
            rec['scorer_claim_f1'] = float(score['claim_f1'])
        records.append(rec)
    return records


def summarize_donors(rows, donors, records):
    def block(rs):
        count = len(rs); out = {'rows': count}
        for key in ('same_question', 'same_game', 'exact_answer_match', 'pattern_match'):
            out[key] = sum(record[key] for record in rs)
        out['claims_matched'] = sum(record['claims_matched'] for record in rs); out['claims_total'] = sum(record['claims_total'] for record in rs)
        out['all_claims_match'] = sum(record['claims_matched'] == record['claims_total'] for record in rs)
        if rs and 'scorer_all_facts_correct' in rs[0]:
            out['scorer_all_facts_correct'] = sum(record['scorer_all_facts_correct'] for record in rs)
            out['scorer_mean_claim_f1'] = sum(record['scorer_claim_f1'] for record in rs) / count
        return out
    by = defaultdict(list)
    for record in records:
        by[f'{record["module"]}/{record["family"]}'].append(record)
    inventory = all(Counter(rows[index]['answer'] for index in idx) == Counter(rows[donors[index]]['answer'] for index in idx)
                    for idx in [[record['recipient_index'] for record in rs] for rs in by.values()])
    return {'total': block(records), 'by_module': {module: block([record for record in records if record['module'] == module]) for module in MODULES},
            'by_stratum': {key: block(value) for key, value in sorted(by.items())},
            'fixed_points': sum(index == donor for index, donor in enumerate(donors)),
            'same_history_pairs': sum(rows[index]['scene_id'] == rows[donor]['scene_id'] for index, donor in enumerate(donors)),
            'bijective': sorted(donors) == list(range(len(rows))),
            'answer_inventory_preserved_within_every_stratum': inventory,
            'accidental_matches_retained_not_removed': True}


def new_order(rows, epoch):
    """Identical to the original runner's arm order (seed 42+epoch), over recipient rows."""
    import torch
    rng = torch.Generator().manual_seed(42 + epoch)
    groups = [[index for index, record in enumerate(rows) if record['module'] == module] for module in MODULES]
    assert [len(group) for group in groups] == [1000] * 3
    groups = [[group[index] for index in torch.randperm(len(group), generator=rng).tolist()] for group in groups]
    result = [index for start in range(0, 1000, 2) for group in groups for index in group[start:start + 2]]
    assert sorted(result) == list(range(3000))
    return result


def validate_boundary(state, cfg):
    """A recovery checkpoint must sit exactly on a completed-update boundary."""
    epoch_index, pos, update_count = state['epoch'], state['position'], state['updates']
    if not 1 <= epoch_index <= cfg['epochs'] + 1 or pos % cfg['new_batch'] or not 0 <= pos <= cfg['new_questions_per_epoch']:
        raise ValueError(f'Invalid recovery boundary epoch={epoch_index} position={pos}')
    if epoch_index == cfg['epochs'] + 1 and pos:
        raise ValueError('Position must be 0 after the final epoch')
    if update_count != (epoch_index - 1) * cfg['updates_per_epoch'] + pos // cfg['new_batch']:
        raise ValueError(f'Update count {update_count} inconsistent with epoch {epoch_index} position {pos}')
    return True


def adam_steps(optimizer_state):
    return sorted({int(float(source['step'])) for source in optimizer_state['state'].values()})




def read_rows(root, cfg):
    """Read QA rows and verify dataset/cache hashes without torch.load of any tensor."""
    root = Path(root); directory = root / cfg['dataset']; manifest = json.loads((directory / 'manifest.json').read_text())
    assert manifest['optimizer_steps'] == 0
    for path, expected_hash in manifest['output_hashes'].items():
        if path.startswith('budget3000'):
            assert file_hash(directory / path) == expected_hash, path
    assert file_hash(root / manifest['feature_cache']) == manifest['feature_cache_sha256']
    rows = {}
    for part, count in (('Training', 3000), ('Validation', 750)):
        with gzip.open(directory / f'budget3000.{part}.jsonl.gz', 'rt') as stream:
            rows[part] = [json.loads(line) for line in stream]
        assert len(rows[part]) == count and len({record['scene_id'] for record in rows[part]}) == count
        assert all(record['partition'] == part for record in rows[part])
        assert not {record['scene_id'] for record in rows[part]} & set(manifest['reserved_training_histories'])
        assert Counter(record['module'] for record in rows[part]) == {module: count // 3 for module in MODULES}
    assert not {record['scene_id'] for record in rows['Training']} & {record['scene_id'] for record in rows['Validation']}
    assert not {record['game_id'] for record in rows['Training']} & {record['game_id'] for record in rows['Validation']}
    return rows, manifest


def source_paths(cfg, manifest):
    orig = 'outputs/alignment/' + cfg['original_run_name']
    files = [CONFIG, RUNNER, TEST, *CODE_SOURCES, cfg['language_config'], cfg['original_config'], cfg['original_runner'],
             orig + '/source_hashes.json', orig + '/B/complete.json', cfg['correct_pairing_reference_checkpoint'],
             cfg['warm_checkpoint'], cfg['encoder'], cfg['old_feature_cache'], manifest['feature_cache'],
             cfg['dataset'] + '/manifest.json']
    files += [cfg['dataset'] + '/' + run_paths for run_paths in manifest['output_hashes'] if run_paths.startswith('budget3000')]
    return files


def compute_hashes(root, cfg, manifest):
    root = Path(root); hashes = {run_paths: file_hash(root / run_paths) for run_paths in source_paths(cfg, manifest)}
    for path_key, sha_key in (('warm_checkpoint', 'warm_sha256'), ('encoder', 'encoder_sha256'),
                              ('original_config', 'original_config_sha256'),
                              ('correct_pairing_reference_checkpoint', 'correct_pairing_reference_sha256')):
        if hashes[cfg[path_key]] != cfg[sha_key]:
            raise RuntimeError(f'{cfg[path_key]} hash differs from the declared {sha_key}')
    return hashes


def _check_config(root, cfg):
    original = json.loads((Path(root) / cfg['original_config']).read_text())
    mismatch = policy_parity(cfg, original)
    if mismatch:
        raise RuntimeError(f'Policy differs from original arm B: {mismatch}')
    assert cfg['arms'] == [ARM] and 'B' in original['arms']
    assert cfg['total_updates'] == cfg['updates_per_arm'] == cfg['epochs'] * cfg['updates_per_epoch']
    assert cfg['updates_per_epoch'] * cfg['new_batch'] == cfg['new_questions_per_epoch']
    assert cfg['shuffle']['stratum'] == ['module', 'family'] and not cfg['testing_allowed']


def _prepare(root, cfg, run_paths):
    from src.evaluation.temporal_team_wording_controlled import evaluate as scorer
    check_deadline(root, cfg)
    rows, manifest = read_rows(root, cfg); hashes = compute_hashes(root, cfg, manifest)
    training = rows['Training']
    own = sum(bool(scorer(record['answer'], record, answer_form(record))['all_facts_correct']) for record in training)
    if own != len(training):
        raise RuntimeError(f'Original scorer accepts only {own}/3000 correctly paired Training answers')
    donors = build_donor_map(training, cfg['shuffle']['seed'], tuple(cfg['shuffle']['stratum']))
    records = donor_records(training, donors, scorer)
    summary = summarize_donors(training, donors, records)
    summary.update(correctly_paired_scorer_all_facts_correct=own, seed=cfg['shuffle']['seed'],
                   stratum=cfg['shuffle']['stratum'], validation_reassigned=False)
    donor_map = {'seed': cfg['shuffle']['seed'], 'stratum': cfg['shuffle']['stratum'],
                 'method': cfg['shuffle']['method'], 'partition': 'Training', 'donor_index': donors, 'records': records}
    run_paths['out'].mkdir(parents=True, exist_ok=True)
    write_once(run_paths['protocol'], cfg); write_once(run_paths['source_hashes'], hashes)
    write_once(run_paths['donor_map'], donor_map); write_once(run_paths['donor_summary'], summary)
    for source in hashes:
        if source.startswith(('src/', 'configs/', 'tests/')):
            target = run_paths['sources'] / source
            if target.exists():
                assert file_hash(target) == hashes[source], target
            else:
                target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(Path(root) / source, target)
    write_once(run_paths['preparation'], {
        'status': 'PREPARED_CPU_ONLY', 'run_name': cfg['run_name'], 'protocol_sha256': file_hash(run_paths['protocol']),
        'source_hashes_sha256': file_hash(run_paths['source_hashes']), 'donor_map_sha256': file_hash(run_paths['donor_map']),
        'donor_summary_sha256': file_hash(run_paths['donor_summary']), 'training_rows': len(training),
        'validation_rows': len(rows['Validation']), 'validation_reassigned': False,
        'tensor_loads': 0, 'model_loads': 0, 'llm_forwards': 0, 'optimizer_steps': 0, 'testing_opened': False})
    return rows, manifest, donors, hashes


def _verify_prepared(root, cfg, run_paths):
    """Recompute everything and require byte-identical agreement with the saved lock."""
    for key in ('protocol', 'source_hashes', 'donor_map', 'donor_summary', 'preparation'):
        if not run_paths[key].exists():
            raise FileNotFoundError(f'Missing {run_paths[key]}; run --prepare first')
    if json.loads(run_paths['protocol'].read_text()) != cfg:
        raise RuntimeError('Config differs from the saved protocol')
    prep = json.loads(run_paths['preparation'].read_text())
    for key in ('protocol', 'source_hashes', 'donor_map', 'donor_summary'):
        if file_hash(run_paths[key]) != prep[f'{key}_sha256']:
            raise RuntimeError(f'{run_paths[key]} changed after preparation')
    return _prepare(root, cfg, run_paths)  


def prepare(root, output_root=None):
    """CPU-only: verify data/source hashes, build and lock the donor map. No tensor/model loads."""
    root = Path(root); cfg = load_config(root); run_paths = paths(root, cfg, output_root)
    _check_config(root, cfg); assert_owned_paths(root, cfg, run_paths)
    with process_lock(run_paths['out']):
        _prepare(root, cfg, run_paths)
    return as_strings(run_paths)


def plan(root, output_root=None):
    root = Path(root); cfg = load_config(root); run_paths = paths(root, cfg, output_root)
    state = {key: run_paths[key].exists() for key in ('preparation', 'preflight', 'execution_lock', 'last_checkpoint', 'complete')}
    return {'mode': 'plan_only_no_side_effects', 'run_name': cfg['run_name'], 'condition': cfg['condition'],
            'warm_checkpoint': cfg['warm_checkpoint'], 'final_checkpoint': str(run_paths['final_checkpoint']),
            'correct_pairing_reference': cfg['correct_pairing_reference_checkpoint'],
            'updates': cfg['total_updates'], 'epochs': cfg['epochs'], 'shuffle_seed': cfg['shuffle']['seed'],
            'existing_state': state, 'commands': {
                'prepare': 'python -m src.training.alignment_final_pairing --prepare',
                'preflight': 'python -m src.training.alignment_final_pairing --preflight',
                'train': 'python -m src.training.alignment_final_pairing --train',
                'resume': 'python -m src.training.alignment_final_pairing --train --resume'},
            'paths': as_strings(run_paths)}




def run(root, train=False, resume=False, preflight=False, output_root=None):
    """Default: return the plan (no writes). preflight/train require explicit flags and host MPS."""
    root = Path(root)
    if resume and not train:
        raise ValueError('--resume requires --train')
    if not train and not preflight:
        return plan(root, output_root)
    cfg = load_config(root); run_paths = paths(root, cfg, output_root)
    _check_config(root, cfg); assert_owned_paths(root, cfg, run_paths)
    with process_lock(run_paths['out']):
        if run_paths['complete'].exists():
            raise FileExistsError('Already complete')
        if train and run_paths['execution_lock'].exists() and not resume:
            raise FileExistsError('Training already started; use --train --resume for the exact saved protocol')
        if not run_paths['preparation'].exists():
            _prepare(root, cfg, run_paths)
        _execute(root, cfg, run_paths, train, resume)
    return as_strings(run_paths)


def _execute(root, cfg, run_paths, train, resume):
    import torch
    from src.models.temporal_team_language import (TemporalTeamProjector, scaled_groups, compile_description,
                                                   assemble_description)
    from src.models.language_v2 import load_frozen_v2_language
    from src.models.ball_language import assemble_extension_prompt
    from src.models.single_object_language import collate_prompts
    from src.models.alignment_answer_loss import answer_only_nll
    from src.models.alignment_generation import generate_prefixes
    from src.evaluation.temporal_team_wording_controlled import evaluate as score_description
    from src.evaluation.temporal_team_wording_controlled_report import clause_audit_text

    if not torch.backends.mps.is_available():
        raise RuntimeError('Host MPS required')
    check_deadline(root, cfg)
    rows, manifest, donors, hashes = _verify_prepared(root, cfg, run_paths)
    out, ao, ad = run_paths['out'], run_paths['arm_out'], run_paths['arm_saved']
    protocol_sha, donor_sha, hashes_sha = file_hash(run_paths['protocol']), file_hash(run_paths['donor_map']), file_hash(run_paths['source_hashes'])
    torch.set_num_threads(2)

    
    cache = torch.load(root / manifest['feature_cache'], map_location='cpu', weights_only=True)
    index = {sid: index for index, sid in enumerate(cache['scene_ids'])}; features = {}
    for part, count in (('Training', 3000), ('Validation', 750)):
        features[part] = scaled_groups(cache['temporal_tokens'][[index[record['scene_id']] for record in rows[part]]])
        assert features[part].shape == (count, 9, 96) and torch.isfinite(features[part]).all()
    del cache
    old = torch.load(root / cfg['old_feature_cache'], map_location='cpu', weights_only=True)
    assert len(old['records']['Training']) == 3000 and len(old['records']['Validation']) == 750
    assert old['encoder_sha256'] == cfg['encoder_sha256']

    tokenizer, llm, lc = load_frozen_v2_language(root, 'mps')
    assert lc['revision'] == cfg['llm_revision'] and lc['dtype'] == 'float32'
    versions = [entry._version for entry in llm.parameters()]
    torch.manual_seed(cfg['seed']); mlp = TemporalTeamProjector(2048, input_dim=96, hidden_dim=512).to('mps')
    warm = torch.load(root / cfg['warm_checkpoint'], map_location='cpu', weights_only=True)['projector_state']
    mlp.load_state_dict(warm)

    correct = {part: [compile_description(tokenizer, record['question'], record['answer'], record['module']) for record in values]
               for part, values in rows.items()}
    training_rows = rows['Training']
    shuffled = [compile_description(tokenizer, record['question'], training_rows[donors[index]]['answer'], record['module'])
                for index, record in enumerate(training_rows)]
    for index, plan_i in enumerate(shuffled):  
        assert plan_i['segments'] == correct['Training'][index]['segments'], index
        assert plan_i['target'] == correct['Training'][donors[index]]['target'], index
    assert Counter(tuple(entry['target']) for entry in shuffled) == Counter(tuple(entry['target']) for entry in correct['Training'])
    plans = {'Training': shuffled, 'Validation': correct['Validation']}
    token_counts = {'Training_shuffled': [len(entry['target']) for entry in shuffled],
                    'Training_correct': [len(entry['target']) for entry in correct['Training']],
                    'Validation': [len(entry['target']) for entry in correct['Validation']]}
    features = {key: value.to('mps') for key, value in features.items()}
    old_features = {key: value.to('mps') for key, value in old['features'].items()}

    def make(part, index, individual=False, paired=None):
        if individual:
            record = old['records'][part][index]; input_features = old_features[part][record['scene_index']:record['scene_index'] + 1, :len(record['objects'])]
            return assemble_extension_prompt(tokenizer, llm, mlp(input_features), record, record['target'])
        source = plans[part] if paired is None else paired
        return assemble_description(llm, mlp(features[part][index].unsqueeze(0)), source[index])

    def frozen_check(hash_check=False):
        assert versions == [entry._version for entry in llm.parameters()]
        assert all(not entry.requires_grad and entry.grad is None for entry in llm.parameters())
        if hash_check:
            for source, expected_hash in hashes.items():
                assert file_hash(root / source) == expected_hash, source

    @torch.no_grad()
    def validation():
        mlp.eval(); report = {}
        for individual in (False, True):
            values = old['records']['Validation'] if individual else rows['Validation']; accum = {}
            for index, record in enumerate(values):
                check_deadline(root, cfg)
                source, count = answer_only_nll(llm, collate_prompts([make('Validation', index, individual)]))
                assert torch.isfinite(source).all(); accum.setdefault(record['kind'] if individual else record['module'], []).append(float(source.sum() / count.sum()))
            report['old' if individual else 'new'] = {key: {'questions': len(value), 'mean_example_token_nll': sum(value) / len(value)}
                                                      for key, value in accum.items()}
        mlp.train(); return report

    def grads_ok():
        return all(entry.grad is not None and torch.isfinite(entry.grad).all() and entry.grad.norm() > 0 for entry in mlp.parameters())

    
    if not run_paths['preflight'].exists():
        tests = []; mlp.load_state_dict(warm); initial = {key: value.detach().cpu().clone() for key, value in mlp.state_dict().items()}
        selected = [next(index for index, record in enumerate(training_rows) if record['family'] == fam)
                    for fam in sorted({record['family'] for record in training_rows})]
        assert len(selected) == 18
        for index in selected:
            check_deadline(root, cfg)
            mlp.zero_grad(set_to_none=True); input_features = features['Training'][index:index + 1].detach().requires_grad_(True)
            started = time.perf_counter(); prompt = assemble_description(llm, mlp(input_features), plans['Training'][index])
            assert (prompt['labels'][:, :prompt['prefix_length']] == -100).all() and prompt['labels'][0, -1] == tokenizer.eos_token_id
            sums, counts = answer_only_nll(llm, collate_prompts([prompt])); (sums.sum() / counts.sum()).backward(); torch.mps.synchronize()
            assert grads_ok()
            norms = input_features.grad.norm(dim=-1).detach().cpu().flatten().tolist(); assert len(norms) == 9 and min(norms) > 0
            with torch.no_grad():
                correct_prompt = make('Training', index, paired=correct['Training'])
                same_prefix = bool(torch.equal(correct_prompt['inputs_embeds'][:, :correct_prompt['prefix_length']], prompt['inputs_embeds'][:, :prompt['prefix_length']].detach()))
            assert same_prefix and correct_prompt['prefix_length'] == prompt['prefix_length']
            tests.append({'family': training_rows[index]['family'], 'recipient_qa_id': training_rows[index]['qa_id'],
                          'donor_qa_id': training_rows[donors[index]]['qa_id'], 'seconds': time.perf_counter() - started,
                          'prefix_tokens': prompt['prefix_length'], 'answer_tokens': int(counts.sum()),
                          'prefix_identical_to_correct_pairing': same_prefix, 'nine_input_gradient_norms': norms})
            print('PREFLIGHT', tests[-1]['family'], round(tests[-1]['seconds'], 2), 'seconds', flush=True)
        assert all(torch.equal(value.cpu(), initial[key]) for key, value in mlp.state_dict().items())
        old_kinds = sorted({record['kind'] for record in old['records']['Training']})
        for kind in old_kinds:
            index = next(index for index, record in enumerate(old['records']['Training']) if record['kind'] == kind)
            mlp.zero_grad(set_to_none=True); source, count = answer_only_nll(llm, collate_prompts([make('Training', index, True)]))
            (source.sum() / count.sum()).backward(); assert grads_ok()
        assert all(torch.equal(value.cpu(), initial[key]) for key, value in mlp.state_dict().items()); mlp.zero_grad(set_to_none=True)
        ids = [next(index for index, record in enumerate(training_rows) if record['module'] == module) for module in MODULES]
        with torch.no_grad():
            prompts = [make('Training', index) for index in ids]
            singles = [generate_prefixes(llm, tokenizer, [prompt], max_new_tokens=16)[0] for prompt in prompts]
            batched = generate_prefixes(llm, tokenizer, prompts, max_new_tokens=16)
            
            correct_prompts = [make('Training', index, paired=correct['Training']) for index in ids]
            target_independent = generate_prefixes(llm, tokenizer, correct_prompts, max_new_tokens=16) == batched
            validation_times = []
            for individual in (False, True):
                for index in range(6):
                    tick = time.perf_counter(); answer_only_nll(llm, collate_prompts([make('Validation', index, individual)]))
                    torch.mps.synchronize(); validation_times.append(time.perf_counter() - tick)
            tick = time.perf_counter(); generate_prefixes(llm, tokenizer, prompts, max_new_tokens=cfg['generation_max_tokens'])
            torch.mps.synchronize(); generation_seconds = (time.perf_counter() - tick) / len(ids)
        assert target_independent
        frozen_check(True)
        per_example = statistics.median(check['seconds'] for check in tests)
        write(run_paths['preflight'], {
            'passed': True, 'optimizer_steps': 0, 'all_parameters_unchanged': True, 'family_checks': tests,
            'new_families_gradient_checked': len(tests), 'old_families_gradient_checked': len(old_kinds),
            'fresh_gradient_checked': False, 'fresh_gradient_note': 'fresh-start arm C is outside Direction B scope',
            'all_3000_shuffled_prefixes_identical_and_targets_equal_donor_tokens': True,
            'generation_independent_of_target_tokens': target_independent,
            'generation_batch': cfg['generation_batch'] if singles == batched else 1,
            'batched_short_generation_matches_single': singles == batched,
            'measured_validation_seconds_per_QA': statistics.median(validation_times),
            'measured_generation_seconds_per_QA': generation_seconds,
            'seconds_per_new_forward_backward_median': per_example,
            'rough_training_hours_excluding_evaluation': per_example * cfg['updates_per_arm'] * cfg['new_batch'] / 3600,
            'sampled_driver_allocated_bytes': torch.mps.driver_allocated_memory(),
            'token_counts': {key: {'min': min(value), 'max': max(value), 'sum': sum(value)} for key, value in token_counts.items()},
            'donor_map_sha256': donor_sha, 'runtime_is_estimate_not_continuous_peak_or_guarantee': True})
        del prompt, source, count, sums, counts, prompts, correct_prompts, input_features
        torch.mps.empty_cache()
    pre = json.loads(run_paths['preflight'].read_text()); assert pre['passed'] and pre['donor_map_sha256'] == donor_sha
    if not train:
        print('PREFLIGHT COMPLETE; no optimizer steps', flush=True); return

    
    if not run_paths['execution_lock'].exists():
        deadline = check_deadline(root, cfg)
        if deadline is not None:
            n_val = len(rows['Validation']) + len(old['records']['Validation'])
            estimate = (pre['seconds_per_new_forward_backward_median'] * cfg['updates_per_arm'] * cfg['new_batch'] * 1.2
                        + pre['measured_validation_seconds_per_QA'] * n_val * (cfg['epochs'] + 1) * 1.3
                        + pre['measured_generation_seconds_per_QA'] * len(rows['Validation']) * 1.3 + 900)
            available = deadline['stop_work_unix'] - time.time()
            write(run_paths['feasibility'], {'passed': estimate < available, 'projected_seconds': estimate,
                                     'available_seconds': available, 'estimate_not_guarantee': True})
            if estimate >= available:
                raise RuntimeError('Measured estimate exceeds the shared deadline; no optimizer launched')
        write(run_paths['execution_lock'], {'status': 'LOCKED_BEFORE_OPTIMIZER', 'protocol_sha256': protocol_sha,
                                    'preflight_sha256': file_hash(run_paths['preflight']), 'source_hashes_sha256': hashes_sha,
                                    'donor_map_sha256': donor_sha, 'arms': cfg['arms'], 'epochs': cfg['epochs'],
                                    'total_updates': cfg['total_updates']})
    lock = json.loads(run_paths['execution_lock'].read_text())
    assert lock['protocol_sha256'] == protocol_sha and lock['donor_map_sha256'] == donor_sha
    assert lock['source_hashes_sha256'] == hashes_sha and lock['preflight_sha256'] == file_hash(run_paths['preflight'])

    
    ao.mkdir(parents=True, exist_ok=True); ad.mkdir(parents=True, exist_ok=True)
    if run_paths['arm_complete'].exists():
        done = json.loads(run_paths['arm_complete'].read_text()); assert file_hash(root / done['checkpoint']) == done['checkpoint_sha256']
        write(run_paths['complete'], {'status': 'complete', 'arms': cfg['arms'], 'updates': done['updates'],
              'classification_run': False, 'original_hashes_preserved': True, 'testing_opened': False})
        return
    mlp.load_state_dict(warm); mlp.zero_grad(set_to_none=True)
    optimizer = torch.optim.AdamW(mlp.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'], foreach=False)
    epoch, position, updates, loss_sum, examples = 1, 0, 0, 0., 0
    last = run_paths['last_checkpoint']; boundary = {'epoch': 1, 'position': 0, 'updates': 0, 'saved': False}
    if last.exists():
        if not resume:
            raise FileExistsError('Partial run requires --resume')
        state = torch.load(last, map_location='cpu', weights_only=True)
        for key, value in (('protocol_sha256', protocol_sha), ('donor_map_sha256', donor_sha), ('source_hashes_sha256', hashes_sha)):
            assert state[key] == value, key
        validate_boundary(state, cfg)
        mlp.load_state_dict(state['projector_state']); optimizer.load_state_dict(state['optimizer_state'])
        epoch, position, updates = state['epoch'], state['position'], state['updates']
        loss_sum, examples = state['loss_sum'], state['examples']
        assert adam_steps(optimizer.state_dict()) == ([updates] if updates else [])
        torch.set_rng_state(state['cpu_rng']); torch.mps.set_rng_state(state['mps_rng'])
        boundary = {'epoch': epoch, 'position': position, 'updates': updates, 'saved': True}
        print('RESUMED', json.dumps(boundary), flush=True)
    else:
        torch.manual_seed(cfg['seed'])  
        save_checkpoint(run_paths['initial_checkpoint'], {'projector_state': mlp.state_dict(), 'source_sha256': cfg['warm_sha256'],
                                                  'optimizer_steps': 0, 'donor_map_sha256': donor_sha})

    def checkpoint(path, is_last=False):
        save_checkpoint(path, {'projector_state': mlp.state_dict(), 'optimizer_state': optimizer.state_dict(),
                               'arm': ARM, 'epoch': epoch, 'position': position, 'updates': updates,
                               'loss_sum': loss_sum, 'examples': examples, 'config': cfg,
                               'protocol_sha256': protocol_sha, 'donor_map_sha256': donor_sha,
                               'source_hashes_sha256': hashes_sha,
                               'cpu_rng': torch.get_rng_state(), 'mps_rng': torch.mps.get_rng_state()})
        if is_last:
            boundary.update(epoch=epoch, position=position, updates=updates, saved=True)

    started = time.perf_counter()
    try:
        if not run_paths['baseline'].exists():
            assert updates == 0, 'Initial Validation must use the warm start'
            print('INITIAL VALIDATION', ARM, flush=True); write(run_paths['baseline'], validation())
        while epoch <= cfg['epochs']:
            order = new_order(training_rows, epoch); mlp.train()
            while position < cfg['new_questions_per_epoch']:
                check_deadline(root, cfg)
                batch = order[position:position + cfg['new_batch']]
                optimizer.zero_grad(set_to_none=True); batch_loss = 0.
                for index in batch:
                    prompt = make('Training', index); source, count = answer_only_nll(llm, collate_prompts([prompt])); mean = source.sum() / count.sum()
                    assert torch.isfinite(mean); (mean / len(batch)).backward(); batch_loss += float(mean.detach())
                    del prompt, source, count, mean
                norm = torch.nn.utils.clip_grad_norm_(mlp.parameters(), cfg['gradient_clip'], foreach=False)
                assert torch.isfinite(norm)
                optimizer.step(); updates += 1; position += len(batch); loss_sum += batch_loss; examples += len(batch)
                if updates % cfg['checkpoint_every_updates'] == 0:
                    checkpoint(last, True); frozen_check()
                    live = {'status': 'training', 'arm': ARM, 'epoch': epoch, 'updates': updates,
                            'target_updates': cfg['updates_per_arm'], 'condition': cfg['condition'],
                            'mean_online_example_token_nll_shuffled_targets': loss_sum / examples,
                            'elapsed_this_process_seconds': time.perf_counter() - started}
                    write(run_paths['live'], live); print('PAIRING_TRAIN', json.dumps(live), flush=True)
            assert adam_steps(optimizer.state_dict()) == [updates] and updates == epoch * cfg['updates_per_epoch']
            checkpoint(run_paths[f'epoch{epoch}_checkpoint']); checkpoint(last, True); frozen_check(True)
            if not run_paths[f'epoch{epoch}_validation'].exists():
                write(run_paths[f'epoch{epoch}_validation'], validation())
            print('EPOCH_COMPLETE', ARM, epoch, 'updates', updates, flush=True)
            epoch += 1; position = 0; loss_sum = 0.; examples = 0; checkpoint(last, True)
        assert updates == cfg['updates_per_arm']

        predictions = json.loads(run_paths['final_predictions'].read_text()) if run_paths['final_predictions'].exists() else []
        mlp.eval(); batch_size = pre['generation_batch']; n_val = len(rows['Validation'])
        for start in range(len(predictions), n_val, batch_size):
            check_deadline(root, cfg)
            indices = list(range(start, min(start + batch_size, n_val)))
            with torch.no_grad():
                texts = generate_prefixes(llm, tokenizer, [make('Validation', index) for index in indices],
                                          max_new_tokens=cfg['generation_max_tokens'])
            for index, text in zip(indices, texts):
                row = rows['Validation'][index]; form = answer_form(row)
                predictions.append({'qa_id': row['qa_id'], 'module': row['module'], 'family': row['family'],
                                    'question': row['question'], 'target': row['answer'], 'answer': text,
                                    'primary_score': score_description(text, row, form),
                                    'secondary_clause_score': score_description(clause_audit_text(text), row, form)})
            write(run_paths['final_predictions'], predictions)
            if len(predictions) % 40 == 0:
                print('FINAL_GENERATION', ARM, len(predictions), f'/{n_val}', flush=True)
        assert [record['qa_id'] for record in predictions] == [record['qa_id'] for record in rows['Validation']]
        metrics = {module: {'count': len(value),
                       'primary_factual_accuracy': sum(record['primary_score']['all_facts_correct'] for record in value) / len(value),
                       'secondary_clause_factual_accuracy': sum(record['secondary_clause_score']['all_facts_correct'] for record in value) / len(value),
                       'primary_claim_f1': sum(record['primary_score']['claim_f1'] for record in value) / len(value)}
                   for module in MODULES for value in [[record for record in predictions if record['module'] == module]]}
        final = run_paths['final_checkpoint']; frozen_check(True)
        write(run_paths['arm_complete'], {'status': 'complete', 'arm': ARM, 'condition': cfg['condition'], 'updates': updates,
                                  'checkpoint': str(final.relative_to(root)) if final.is_relative_to(root) else str(final),
                                  'checkpoint_sha256': file_hash(final), 'metrics': metrics,
                                  'donor_map_sha256': donor_sha, 'fixed_final_epoch_not_best_validation': True,
                                  'correct_pairing_reference_checkpoint': cfg['correct_pairing_reference_checkpoint'],
                                  'classification_run': False, 'testing_opened': False})
        write(run_paths['complete'], {'status': 'complete', 'arms': cfg['arms'], 'updates': updates, 'classification_run': False,
                              'original_hashes_preserved': True, 'testing_opened': False})
        write(run_paths['live'], {'status': 'complete', 'arm': ARM, 'updates': updates})
        print('ARM_COMPLETE', ARM, json.dumps(metrics), flush=True)
    except KeyboardInterrupt:
        
        
        write(run_paths['pause'], {'status': 'paused', 'arm': ARM, 'reason': 'SIGINT_or_deadline',
                           'last_saved_boundary': boundary, 'unsaved_updates_discarded': updates - boundary['updates'],
                           'resume': '--train --resume', 'exact_completed_updates_saved': True})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--prepare', action='store_true', help='CPU-only donor map and source lock')
    parser.add_argument('--preflight', action='store_true', help='MPS/Qwen checks, no optimizer')
    parser.add_argument('--train', action='store_true', help='explicit optimizer run')
    parser.add_argument('--resume', action='store_true', help='continue the exact saved boundary')
    args = parser.parse_args(argv); root = Path(__file__).resolve().parents[2]
    if args.prepare and (args.train or args.preflight or args.resume):
        parser.error('--prepare is standalone')
    if args.resume and not args.train:
        parser.error('--resume requires --train')
    result = prepare(root) if args.prepare else run(root, train=args.train, resume=args.resume, preflight=args.preflight)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()
