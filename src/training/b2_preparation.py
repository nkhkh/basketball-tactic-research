"""B2 static CPU preparation: donor maps, reference/parity gate and shared source manifest.

Protocol: FINAL_B2_FULL_PAIRING_PLAN_2026_11_15.md and the (unchanged, design-dated)
configs/alignment_b2_full_pairing_2026_11_15_plan.json. The authorized launch uses the
run names below; the plan file and its historical proposed run name are never edited.
The name override is recorded in every runtime config this module returns.

Nothing here loads Qwen or the movement encoder, runs inference, or steps an optimizer.
``prepare(root)`` only reads; ``prepare(root, write=True)`` writes the prepared metadata
into the run's own directory with write-once semantics. CPU ``torch.load`` is used only
for existing cached tensors and checkpoint metadata (fresh-initial equivalence, cached
records, saved recipient orders); never for model construction on a GPU.
"""
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
import ast
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

from src.data.movement_pairs import file_hash

PLAN = 'configs/alignment_b2_full_pairing_2026_11_15_plan.json'
PROTOCOL_DOC = 'FINAL_B2_FULL_PAIRING_PLAN_2026_11_15.md'
PLAN_PROPOSED_RUN_NAME = 'alignment-b2-full-pairing-2026-11-15'
RUN_NAME = 'alignment-b2-full-pairing-2026-11-16'
ACTIVITY_RUN_NAME = 'activity-b2-full-pairing-2026-11-16'
SUITE = 'outputs/experiments/b2-full-pairing-2026-11-16'
INDIVIDUAL_CONFIG = 'configs/alignment_v2_cumulative_1_7b.json'
GROUP_CONFIG = 'configs/alignment_v2_temporal_team_training.json'
LANGUAGE_CONFIG = 'configs/language_model_v2_qwen3_1_7b.json'
INDIVIDUAL_RUN = 'alignment-v2-cumulative-qwen1.7b-nonthinking-2026-10-28'
GROUP_RUN = 'alignment-v2-temporal-team-mixed-2026-10-30'
PREFLIGHT_RUN = 'alignment-v2-qwen1.7b-gradient-preflight-2026-10-28'
FROZEN_STUDY = 'activity-three-ball-classifier-comparison-2026-11-01'
JOINT_STUDY = 'activity-three-ball-joint-label-budget-2026-11-01'
ABC_STUDY = 'activity-final-abc-2026-11-14'
ABC_SUITE = 'final-abc-2026-11-14'
QWEN_SETUP = 'outputs/llm_setup/qwen3-1.7b-2026-10-28/setup.json'
INDIVIDUAL_FAMILIES = ('x_direction', 'y_direction', 'separation', 'ball_movement', 'player_ball')
MODULES = ('G1', 'G2', 'G3')
BUDGETS = {140: 25, 565: 100}
SEEDS = (42, 7, 123)
FRESH_SHA256 = '9a15c51dfff123492e543ffe78bfe5b40a80ef150d21b8b0691bdf11c5df4384'
FRESH_PREFLIGHT_SHA256 = 'f378593056bdad029e9f820066db698eb5997866355c1643fdb843d24cac4077'
CORRECT_GROUP_SHA256 = 'a719d1148ff55501b6e82bb53c29e2d47a65eb3ca64cf13de5f659b0bb08ced2'
CORRECT_STAGE5_SHA256 = 'eb4af8781f5071e19986d848e2940b9ab54c2f5844f9b151563e1a4bfe3c7e2c'
SECONDARY_ID_SHA256 = '6c06d1e52dd313dc033cfea08845b00ec875e4540a2e8d750b08ea50b06e300c'

# New B2 runtime files known now. Any other file whose name contains b2/B2 under
# src/, tests/ or configs/, and root-level *B2*.md runbooks, are discovered by glob.
NEW_RUNTIME_FILES = ('src/training/b2_preparation.py', 'src/training/alignment_b2_full_pairing.py',
                     'src/training/b2_study.py', 'tests/test_b2_pairing.py', 'tests/test_b2_alignment.py')
# Historical sources the QA runner imports (transitive src imports are added by AST scan).
HISTORICAL_SOURCES = ('src/data/movement_pairs.py', 'src/data/alignment_v2_cumulative.py',
    'src/data/alignment_ball_extension.py', 'src/data/temporal_team.py', 'src/models/language.py',
    'src/models/language_v2.py', 'src/models/relationship_language.py', 'src/models/single_object_language.py',
    'src/models/ball_language.py', 'src/models/temporal_team_language.py', 'src/models/alignment_answer_loss.py',
    'src/models/alignment_generation.py', 'src/models/frozen_encoder.py', 'src/models/movement.py',
    'src/training/alignment_v2_cumulative.py', 'src/training/alignment_temporal_team.py',
    'src/training/alignment_single_object.py', 'src/training/alignment_ball_extension.py',
    'src/evaluation/temporal_team_wording_controlled.py', 'src/evaluation/temporal_team_wording_controlled_report.py',
    'src/evaluation/temporal_team_wording_score.py', INDIVIDUAL_CONFIG, GROUP_CONFIG, LANGUAGE_CONFIG)
LARGE_FILE_BYTES = 64 * 2 ** 20


# ----------------------------------------------------------------------------- basics
def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n'); tmp.replace(path)


def write_once(path, value):
    """Write if absent; otherwise require identical content. Never overwrites."""
    path = Path(path)
    if path.exists():
        if read(path) != json.loads(json.dumps(value, allow_nan=False)):
            raise RuntimeError(f'{path} already exists with different content; refusing to overwrite')
        return False
    write(path, value); return True


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':'), sort_keys=True).encode()).hexdigest()


@contextmanager
def process_lock(directory):
    """Hold an exclusive fcntl lock for the process lifetime; never runs duplicates."""
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    guard = (directory / 'process.lock').open('a')
    try:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        guard.close(); raise RuntimeError(f'Another process holds {directory}/process.lock')
    try:
        yield
    finally:
        fcntl.flock(guard, fcntl.LOCK_UN); guard.close()


def check_deadline(root):
    """Optional shared absolute deadline. Never created, edited or reset here."""
    path = Path(root) / SUITE / 'deadline.json'
    if not path.exists():
        return None
    deadline = read(path)
    if time.time() >= deadline['stop_work_unix']:
        raise KeyboardInterrupt('B2 shared deadline reached; retain saved boundary, work incomplete')
    return deadline


def paths(root):
    """Every path B2 preparation and the QA runner may write. Pure; creates nothing."""
    root = Path(root); out = root / 'outputs/alignment' / RUN_NAME; saved = root / 'outputs/checkpoints/alignment' / RUN_NAME
    suite = root / SUITE
    return {'suite': suite, 'out': out, 'saved': saved,
            'activity_out': root / 'outputs/classification' / ACTIVITY_RUN_NAME,
            'activity_saved': root / 'outputs/checkpoints/classification' / ACTIVITY_RUN_NAME,
            'protocol': out / 'protocol.json', 'donor_individual': out / 'donor_map_individual.json',
            'donor_group': out / 'donor_map_group.json', 'donor_summary': out / 'donor_summary.json',
            'reference_lock': out / 'reference_lock.json', 'parity': out / 'parity.json',
            'preparation': out / 'preparation.json', 'source_lock': suite / 'source_lock.json',
            'source_snapshots': suite / 'sources', 'execution_lock': suite / 'execution_lock.json',
            'deadline': suite / 'deadline.json'}


def runtime_config(root):
    """Plan + inherited recipes + explicit (documented) run-name override. Pure."""
    root = Path(root); plan = read(root / PLAN)
    if plan['proposed_run_name'] != PLAN_PROPOSED_RUN_NAME or plan['protocol'] != PROTOCOL_DOC:
        raise RuntimeError('Plan file identity differs from the design-dated B2 plan')
    return {'plan_path': PLAN, 'plan_sha256': file_hash(root / PLAN), 'protocol_doc': PROTOCOL_DOC,
            'protocol_doc_sha256': file_hash(root / PROTOCOL_DOC), 'plan': plan,
            'run_name': RUN_NAME, 'activity_run_name': ACTIVITY_RUN_NAME, 'suite': SUITE,
            'name_override': {'plan_proposed_run_name': plan['proposed_run_name'], 'actual_run_name': RUN_NAME,
                              'actual_activity_run_name': ACTIVITY_RUN_NAME, 'plan_file_unchanged': True,
                              'reason': 'Authorized execution date 2026-11-16; the design-only plan file keeps its historical '
                                        'proposed name/status and is never mutated. The runbook documents this override.'},
            'individual_recipe_path': INDIVIDUAL_CONFIG, 'individual_recipe_sha256': file_hash(root / INDIVIDUAL_CONFIG),
            'individual_recipe': read(root / INDIVIDUAL_CONFIG),
            'group_recipe_path': GROUP_CONFIG, 'group_recipe_sha256': file_hash(root / GROUP_CONFIG),
            'group_recipe': read(root / GROUP_CONFIG), 'group_arm': 'B',
            'pairing_seed': plan['pairing']['seed'], 'checkpoint_every_updates': 25,
            'fresh_checkpoint': plan['initialization']['fresh_checkpoint'],
            'fresh_checkpoint_sha256': plan['initialization']['fresh_checkpoint_sha256'],
            'fresh_preflight_checkpoint': plan['initialization']['fresh_preflight_checkpoint'],
            'fresh_preflight_checkpoint_sha256': plan['initialization']['fresh_preflight_checkpoint_sha256'],
            'tolerances': {'projected_permutation': plan['integrity']['projected_permutation_tolerance'],
                           'post_qwen_feature_parity': plan['integrity']['existing_post_Qwen_feature_parity_tolerance'],
                           'original_scene_prediction_replay': plan['integrity']['original_scene_prediction_replay']},
            'testing_allowed': False, 'downloads_allowed': False}


# ----------------------------------------------------------------------------- data
def individual_rows(root):
    """Exact original 3000/750 individual QA rows (JSON only), with nested-stage checks."""
    root = Path(root); selection = read(root / 'outputs/alignment' / INDIVIDUAL_RUN / 'stage5/selection.json')['records']
    for part, width in (('Training', 600), ('Validation', 150)):
        rows = selection[part]
        assert len(rows) == 5 * width and all(r['partition'] == part for r in rows)
        assert [r['kind'] for r in rows] == [f for f in INDIVIDUAL_FAMILIES for _ in range(width)]
        assert len({r['sample_id'] for r in rows}) == len(rows)
        for stage in range(1, 6):
            scope = rows[:stage * width]
            assert sorted(r['swap_index'] for r in scope) == list(range(len(scope)))
        for i, r in enumerate(rows):
            assert r['scene_index'] == i and r['target'] in r['options']
    assert not {r['game_id'] for r in selection['Training']} & {r['game_id'] for r in selection['Validation']}
    return selection


def group_rows(root):
    """Exact original arm-B 3000/750 group QA rows; dataset/cache hashes verified, no tensor load."""
    root = Path(root); cfg = read(root / GROUP_CONFIG); directory = root / cfg['dataset']
    manifest = read(directory / 'manifest.json'); assert manifest['optimizer_steps'] == 0
    for path, expected in manifest['output_hashes'].items():
        if path.startswith('budget3000'):
            assert file_hash(directory / path) == expected, path
    assert file_hash(root / manifest['feature_cache']) == manifest['feature_cache_sha256']
    rows = {}
    for part, count in (('Training', 3000), ('Validation', 750)):
        with gzip.open(directory / f'budget3000.{part}.jsonl.gz', 'rt') as stream:
            rows[part] = [json.loads(line) for line in stream]
        assert len(rows[part]) == count and len({r['scene_id'] for r in rows[part]}) == count
        assert all(r['partition'] == part for r in rows[part])
        assert not {r['scene_id'] for r in rows[part]} & set(manifest['reserved_training_histories'])
        assert Counter(r['module'] for r in rows[part]) == {m: count // 3 for m in MODULES}
    assert not {r['game_id'] for r in rows['Training']} & {r['game_id'] for r in rows['Validation']}
    return rows, manifest


def answer_form(row):
    return 'short_sentences' if row['module'] == 'G3' else 'full_sentences'


# ----------------------------------------------------------------------------- donor matching
def individual_stratum(row):
    return (row['kind'], row['key'], row['question'])


def group_stratum(row):
    return (row['module'], row['family'])


def claim_targets(row):
    """Requested structured facts. G1/G2 answers name no window -> keyed by quantity; G3 by (window, quantity)."""
    keyed = {((c['window'], c['quantity']) if row['module'] == 'G3' else c['quantity']): c['target'] for c in row['claims']}
    if len(keyed) != len(row['claims']):
        raise ValueError(f'Duplicate claim keys in {row["qa_id"]}')
    return keyed


def claim_agreement(recipient, donor):
    """(matched, total) requested facts of the recipient that the donor's answer states identically."""
    if group_stratum(recipient) != group_stratum(donor):
        raise ValueError('Claims compared across strata')
    expected, given = claim_targets(recipient), claim_targets(donor)
    if set(expected) != set(given):
        raise ValueError('Incompatible claim structure')
    return sum(expected[k] == given[k] for k in expected), len(expected)


class CachedScorer:
    """Memoized original group scorer; the result depends only on answer, module and requested claims."""
    def __init__(self, scorer=None):
        if scorer is None:
            from src.evaluation.temporal_team_wording_controlled import evaluate as scorer
        self.scorer = scorer; self.cache = {}

    def __call__(self, answer, row):
        key = (answer, row['module'], tuple(sorted((c.get('window', 'Earlier_vs_Later'), c['quantity'], c['target'])
                                                   for c in row['claims'])))
        if key not in self.cache:
            self.cache[key] = self.scorer(answer, row, answer_form(row))
        return self.cache[key]


def individual_eligible(rows):
    def eligible(i, j):
        a, b = rows[i], rows[j]
        return (i != j and individual_stratum(a) == individual_stratum(b) and a['sample_id'] != b['sample_id']
                and a['target'] != b['target'])
    return eligible


def group_eligible(rows, scorer):
    def eligible(i, j):
        a, b = rows[i], rows[j]
        if i == j or group_stratum(a) != group_stratum(b) or a['scene_id'] == b['scene_id']:
            return False
        if set(claim_targets(a)) != set(claim_targets(b)):
            return False
        matched, total = claim_agreement(a, b)
        return matched < total and a['pattern'] != b['pattern'] and not scorer(b['answer'], a)['all_facts_correct']
    return eligible


def complete_matching(members, ids, eligible, rng):
    """Deterministic perfect bipartite matching recipient->donor over eligible edges (Kuhn, BFS augment).

    Members are canonically sorted by row ID; recipients are then traversed, and each
    recipient's candidate list examined, in one seeded random order. Raises if no
    complete matching exists. Returns {recipient: donor}.
    """
    order = sorted(members, key=lambda i: ids[i])
    candidates = {}
    for i in order:
        options = [j for j in order if eligible(i, j)]
        rng.shuffle(options); candidates[i] = options
    traversal = list(order); rng.shuffle(traversal)
    owner = {}; donor_of = {}
    for start in traversal:
        parent = {}; queue = deque([start]); seen = set(); free = None
        while queue and free is None:
            u = queue.popleft()
            for v in candidates[u]:
                if v in seen:
                    continue
                seen.add(v); parent[v] = u
                if v not in owner:
                    free = v; break
                queue.append(owner[v])
        if free is None:
            raise RuntimeError(f'No complete incompatible-donor matching: recipient {ids[start]} unmatched')
        v = free
        while True:
            u = parent[v]; previous = donor_of.get(u)
            owner[v] = u; donor_of[u] = v
            if u == start:
                break
            v = previous
    return donor_of


def build_donor_map(rows, stratum, eligible, id_key, seed):
    """Global donor index per row within strata; strata processed in sorted order with one RNG stream."""
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[stratum(row)].append(index)
    ids = [row[id_key] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Row IDs must be unique')
    rng = random.Random(seed); donors = [None] * len(rows)
    for key in sorted(groups):
        for recipient, donor in complete_matching(groups[key], ids, eligible, rng).items():
            donors[recipient] = donor
    return donors


def verify_donor_map(rows, donors, stratum, eligible):
    """Independent check: bijection, within-stratum, no self/same-history, every edge eligible."""
    if len(donors) != len(rows) or sorted(donors) != list(range(len(rows))):
        raise ValueError('Donor map is not a bijection')
    for i, j in enumerate(donors):
        if stratum(rows[i]) != stratum(rows[j]):
            raise ValueError(f'Row {i} donor {j} crosses strata')
        if not eligible(i, j):
            raise ValueError(f'Row {i} donor {j} is not an eligible incompatible donor')
    return True


def individual_donors(rows, seed):
    eligible = individual_eligible(rows)
    donors = build_donor_map(rows, individual_stratum, eligible, 'sample_id', seed)
    verify_donor_map(rows, donors, individual_stratum, eligible)
    verify_cumulative_individual(rows, donors)
    return donors


def verify_cumulative_individual(rows, donors, width=600):
    """A stage-s row's donor is introduced no later than stage s; the map is identical in every replay."""
    for i, j in enumerate(donors):
        if j // width != i // width or rows[j]['kind'] != INDIVIDUAL_FAMILIES[i // width]:
            raise ValueError(f'Row {i} donor {j} is unavailable when its family first appears')
    for stage in range(1, 6):
        scope = donors[:stage * width]
        if sorted(scope) != list(range(stage * width)):
            raise ValueError(f'Stage {stage} donor map is not closed over its cumulative scope')
    return True


def group_donors(rows, seed, scorer):
    eligible = group_eligible(rows, scorer)
    donors = build_donor_map(rows, group_stratum, eligible, 'qa_id', seed)
    verify_donor_map(rows, donors, group_stratum, eligible)
    return donors


def individual_records(rows, donors):
    return [{'recipient_index': i, 'donor_index': j, 'recipient_sample_id': rows[i]['sample_id'],
             'donor_sample_id': rows[j]['sample_id'], 'kind': rows[i]['kind'], 'key': rows[i]['key'],
             'recipient_target': rows[i]['target'], 'donor_target': rows[j]['target'],
             'same_game': rows[i]['game_id'] == rows[j]['game_id'], 'introduced_stage': i // 600 + 1}
            for i, j in enumerate(donors)]


def group_records(rows, donors, scorer):
    out = []
    for i, j in enumerate(donors):
        a, b = rows[i], rows[j]; matched, total = claim_agreement(a, b); score = scorer(b['answer'], a)
        out.append({'recipient_index': i, 'donor_index': j, 'recipient_qa_id': a['qa_id'], 'donor_qa_id': b['qa_id'],
                    'recipient_scene_id': a['scene_id'], 'donor_scene_id': b['scene_id'], 'module': a['module'],
                    'family': a['family'], 'same_question': a['question'] == b['question'],
                    'same_game': a['game_id'] == b['game_id'], 'exact_answer_match': a['answer'] == b['answer'],
                    'pattern_match': a['pattern'] == b['pattern'], 'claims_matched': matched, 'claims_total': total,
                    'scorer_all_facts_correct': bool(score['all_facts_correct']),
                    'scorer_correct_claims': int(score['correct_claims']), 'scorer_claim_f1': float(score['claim_f1'])})
    return out


def summarize_individual(rows, donors):
    by = defaultdict(list)
    for i, j in enumerate(donors):
        by[rows[i]['kind']].append((i, j))
    def block(pairs):
        return {'rows': len(pairs), 'incompatible_answers': sum(rows[i]['target'] != rows[j]['target'] for i, j in pairs),
                'same_game_pairs': sum(rows[i]['game_id'] == rows[j]['game_id'] for i, j in pairs),
                'answer_inventory_preserved': Counter(rows[i]['target'] for i, _ in pairs) == Counter(rows[j]['target'] for _, j in pairs)}
    strata = defaultdict(list)
    for i, j in enumerate(donors):
        strata[individual_stratum(rows[i])].append((i, j))
    return {'total': block(list(enumerate(donors))), 'by_family': {k: block(v) for k, v in sorted(by.items())},
            'strata': len(strata), 'inventory_preserved_every_stratum': all(block(v)['answer_inventory_preserved'] for v in strata.values()),
            'complete_answer_incompatibility_rate': sum(rows[i]['target'] != rows[j]['target'] for i, j in enumerate(donors)) / len(rows),
            'residual_fact_agreement_rate': 0.0, 'residual_note': 'Individual answers state one requested fact; all differ',
            'same_history_pairs': sum(rows[i]['sample_id'] == rows[j]['sample_id'] for i, j in enumerate(donors)),
            'fixed_points': sum(i == j for i, j in enumerate(donors)), 'bijective': sorted(donors) == list(range(len(rows))),
            'original_swap_index_used': False}


def summarize_group(rows, donors, records):
    def block(rs):
        n = len(rs); matched = sum(r['claims_matched'] for r in rs); total = sum(r['claims_total'] for r in rs)
        return {'rows': n, 'complete_answer_incompatible': sum(r['claims_matched'] < r['claims_total'] for r in rs),
                'scorer_all_facts_correct': sum(r['scorer_all_facts_correct'] for r in rs),
                'exact_answer_match': sum(r['exact_answer_match'] for r in rs), 'pattern_match': sum(r['pattern_match'] for r in rs),
                'same_question': sum(r['same_question'] for r in rs), 'same_game': sum(r['same_game'] for r in rs),
                'residual_facts_matched': matched, 'requested_facts': total,
                'residual_fact_agreement_rate': matched / total if total else 0.0,
                'scorer_mean_claim_f1': sum(r['scorer_claim_f1'] for r in rs) / n if n else 0.0}
    strata = defaultdict(list)
    for r in records:
        strata[(r['module'], r['family'])].append(r)
    inventory = all(Counter(rows[r['recipient_index']]['answer'] for r in rs) == Counter(rows[r['donor_index']]['answer'] for r in rs)
                    for rs in strata.values())
    total = block(records)
    return {'total': total, 'by_module': {m: block([r for r in records if r['module'] == m]) for m in MODULES},
            'by_stratum': {f'{k[0]}/{k[1]}': block(v) for k, v in sorted(strata.items())}, 'strata': len(strata),
            'inventory_preserved_every_stratum': inventory,
            'complete_answer_incompatibility_rate': total['complete_answer_incompatible'] / len(records),
            'residual_fact_agreement_rate': total['residual_fact_agreement_rate'],
            'residual_note': 'Multi-fact G3 answers can retain some correct facts; never claim every fact is wrong',
            'same_history_pairs': sum(rows[i]['scene_id'] == rows[j]['scene_id'] for i, j in enumerate(donors)),
            'fixed_points': sum(i == j for i, j in enumerate(donors)), 'bijective': sorted(donors) == list(range(len(rows)))}


# ----------------------------------------------------------------------------- references and parity
def _hash_into(root, inventory, relative, expected=None):
    relative = str(relative); value = file_hash(Path(root) / relative)
    if expected is not None and value != expected:
        raise RuntimeError(f'Reference hash chain broken: {relative}')
    inventory[relative] = value
    return value


def reference_lock(root):
    """Hashes of every reused correct-pair artifact, after verifying their own recorded hash chains."""
    root = Path(root); lock = {}; checks = []
    base = f'outputs/alignment/{INDIVIDUAL_RUN}'; ckpt = f'outputs/checkpoints/alignment/{INDIVIDUAL_RUN}'
    verification = read(root / base / 'verification.json')
    recorded = {v['stage']: v['checkpoint_sha256'] for v in verification['verified_stages']}
    previous = f'{ckpt}/fresh-initial.pt'; previous_sha = FRESH_SHA256
    for name in ('complete.json', 'completion_verification.json', 'verification.json', 'source_hashes.json', 'protocol.json'):
        _hash_into(root, lock, f'{base}/{name}')
    _hash_into(root, lock, previous, FRESH_SHA256)
    _hash_into(root, lock, f'outputs/checkpoints/alignment/{PREFLIGHT_RUN}/fresh-initial.pt', FRESH_PREFLIGHT_SHA256)
    for stage in range(1, 6):
        result = read(root / base / f'stage{stage}/results.json')
        assert result['status'] == 'complete' and result['stage'] == stage and result['checkpoint_rule'] == 'fixed final epoch'
        assert result['source_checkpoint'] == previous and result['source_sha256'] == previous_sha
        assert result['checkpoint_sha256'] == recorded[stage]
        _hash_into(root, lock, result['checkpoint'], result['checkpoint_sha256'])
        for name in ('results.json', 'preflight.json', 'baseline.json', 'progress.json', 'selection.json'):
            _hash_into(root, lock, f'{base}/stage{stage}/{name}')
        previous, previous_sha = result['checkpoint'], result['checkpoint_sha256']
    checks.append('individual five-stage fixed-final chain fresh->1->2->3->4->5 verified')
    assert previous_sha == CORRECT_STAGE5_SHA256
    gcfg = read(root / GROUP_CONFIG); assert gcfg['warm_sha256'] == CORRECT_STAGE5_SHA256 and gcfg['warm_checkpoint'] == previous
    gbase = f'outputs/alignment/{GROUP_RUN}'; complete = read(root / gbase / 'B/complete.json')
    assert complete['checkpoint_sha256'] == CORRECT_GROUP_SHA256 and complete['updates'] == 2000
    verification = read(root / gbase / 'completion_verification.json'); assert verification['status'] == 'PASS'
    assert verification['arms']['B']['checkpoint_hash'] == CORRECT_GROUP_SHA256
    _hash_into(root, lock, complete['checkpoint'], CORRECT_GROUP_SHA256)
    _hash_into(root, lock, f'outputs/checkpoints/alignment/{GROUP_RUN}/B/initial.pt')
    for name in ('complete.json', 'completion_verification.json', 'execution_lock.json', 'preflight.json', 'protocol.json',
                 'source_hashes.json', 'B/complete.json', 'B/final_predictions.json', 'B/baseline.json',
                 *[f'B/epoch{e}_validation.json' for e in range(1, 5)]):
        _hash_into(root, lock, f'{gbase}/{name}')
    for path, expected in read(root / gbase / 'source_hashes.json').items():
        _hash_into(root, lock, path, expected)
    for path, expected in read(root / base / 'source_hashes.json').items():
        _hash_into(root, lock, path, expected)
    checks.append('group arm-B warm start = individual stage5; recorded source hashes unchanged')
    for study, pattern, sha_key in ((FROZEN_STUDY, 'alignment_only-three_ball-seed{seed}-pct{pct:03d}', 'best_sha256'),
                                    (JOINT_STUDY, 'three-ball-seed{seed}-pct{pct:03d}', 'best_checkpoint_sha256')):
        out = f'outputs/classification/{study}'; saved = f'outputs/checkpoints/classification/{study}'
        for name in ('complete.json', 'completion_verification.json', 'execution_lock.json', 'source_hashes.json'):
            if (root / out / name).exists():
                _hash_into(root, lock, f'{out}/{name}')
        for seed in SEEDS:
            for pct in BUDGETS.values():
                fit = pattern.format(seed=seed, pct=pct); result = read(root / out / 'fits' / fit / 'results.json')
                assert result['best_checkpoint'] == f'{saved}/fits/{fit}/best.pt'
                _hash_into(root, lock, result['best_checkpoint'], result[sha_key])
                if 'evaluation' in result:
                    _hash_into(root, lock, result['evaluation'], result['evaluation_sha256'])
                for name in ('results.json', 'history.json', 'Testing.json'):
                    _hash_into(root, lock, f'{out}/fits/{fit}/{name}')
                for name in ('initial.pt', 'Testing.pt'):
                    _hash_into(root, lock, f'{saved}/fits/{fit}/{name}')
    selection = {r['fit']['fit_id']: r['best_sha256'] for r in read(root / f'outputs/classification/{FROZEN_STUDY}/selection_lock.json')}
    testing = {r['fit_id']: r['sha256'] for r in read(root / f'outputs/classification/{JOINT_STUDY}/testing_lock.json')['fits']}
    for seed in SEEDS:
        for pct in BUDGETS.values():
            f = f'alignment_only-three_ball-seed{seed}-pct{pct:03d}'; j = f'three-ball-seed{seed}-pct{pct:03d}'
            assert lock[f'outputs/checkpoints/classification/{FROZEN_STUDY}/fits/{f}/best.pt'] == selection[f]
            assert lock[f'outputs/checkpoints/classification/{JOINT_STUDY}/fits/{j}/best.pt'] == testing[j]
    _hash_into(root, lock, f'outputs/classification/{FROZEN_STUDY}/selection_lock.json')
    _hash_into(root, lock, f'outputs/classification/{JOINT_STUDY}/testing_lock.json')
    _hash_into(root, lock, f'outputs/classification/{JOINT_STUDY}/subsets.json')
    frozen_sources = read(root / f'outputs/classification/{FROZEN_STUDY}/source_hashes.json')
    assert frozen_sources[f'outputs/checkpoints/alignment/{GROUP_RUN}/B/epoch4.pt'] == CORRECT_GROUP_SHA256
    joint_design = read(root / f'outputs/classification/{JOINT_STUDY}/execution_protocol.json')['design_config']
    assert joint_design['alignment_sha256'] == CORRECT_GROUP_SHA256
    checks.append('six frozen + six joint correct-pair fits match selection/testing locks and use arm-B epoch4')
    abc = {'complete': f'outputs/experiments/{ABC_SUITE}/complete.json',
           'audit': f'outputs/classification/{ABC_STUDY}/completion_verification.json',
           'panel': f'outputs/classification/{ABC_STUDY}/robustness/panel.json',
           'protocol': f'outputs/experiments/{ABC_SUITE}/protocol.json'}
    abc_present = all((root / p).exists() for p in abc.values())
    if abc_present:
        done = read(root / abc['complete'])
        _hash_into(root, lock, done['audit'], done['audit_sha256'])
        assert read(root / abc['audit'])['status'] == 'PASS'
        for p in abc.values():
            _hash_into(root, lock, p)
        for seed in SEEDS:
            for kind in ('classification', 'checkpoints/classification'):
                directory = root / 'outputs' / kind / ABC_STUDY / 'robustness' / f'three-ball-seed{seed}-pct100'
                for path in sorted(directory.rglob('*')) if directory.exists() else []:
                    if path.is_file():
                        _hash_into(root, lock, path.relative_to(root))
        abc_protocol = read(root / abc['protocol'])
        assert SECONDARY_ID_SHA256 in json.dumps(abc_protocol), 'C secondary-panel ID hash not found in ABC protocol'
        checks.append('ABC complete/audit PASS; correct joint three-ball 83-scene robustness artifacts locked')
    return {'status': 'CORRECT_PAIR_REFERENCES_VERIFIED', 'files': dict(sorted(lock.items())), 'checks': checks,
            'abc_present': abc_present, 'abc_paths': abc}


def verify_reference_lock(root, saved_lock):
    root = Path(root); changed = [p for p, h in saved_lock['files'].items() if not (root / p).exists() or file_hash(root / p) != h]
    if changed:
        raise RuntimeError(f'Reference artifacts changed: {changed[:10]}')
    return True


PLAN_STAGE_KEYS = (('train_qa', 'train_qa'), ('validation_qa', 'validation_qa'), ('epochs', 'epochs'),
                   ('effective_batch', 'effective_batch'), ('lr', 'learning_rate'), ('updates', 'updates'))


def policy_parity(root):
    """Every plan field compared to the historical recipes/studies it claims to reproduce. Mismatch list."""
    root = Path(root); plan = read(root / PLAN); icfg = read(root / INDIVIDUAL_CONFIG); gcfg = read(root / GROUP_CONFIG)
    lcfg = read(root / LANGUAGE_CONFIG); mismatch = []
    def check(label, ours, theirs):
        if ours != theirs:
            mismatch.append({'field': label, 'b2_plan': ours, 'reference': theirs})
    for spec, original in zip(plan['alignment']['stages'][:5], icfg['curriculum']):
        assert spec['stage'] == original['stage'] and spec['name'] == original['name']
        for ours, theirs in PLAN_STAGE_KEYS:
            check(f'stage{spec["stage"]}.{ours}', spec[ours], original[theirs])
        check(f'stage{spec["stage"]}.microbatch', 1, original['microbatch'])
        check(f'stage{spec["stage"]}.presentations', spec['presentations'], original['train_qa'] * original['epochs'])
    s6 = plan['alignment']['stages'][5]
    for ours, theirs in (('epochs', gcfg['epochs']), ('effective_batch', gcfg['new_batch']), ('lr', gcfg['learning_rate']),
                         ('updates', gcfg['updates_per_arm']), ('train_qa', gcfg['new_questions_per_epoch']),
                         ('presentations', gcfg['new_questions_per_epoch'] * gcfg['epochs'])):
        check(f'stage6.{ours}', s6[ours], theirs)
    check('stage6.validation_group_qa', s6['validation_group_qa'], 750); check('stage6.validation_individual_qa', s6['validation_individual_qa'], 750)
    check('total_updates', plan['alignment']['total_updates'], icfg['total_updates'] + gcfg['updates_per_arm'])
    check('individual_updates', plan['alignment']['individual_updates'], icfg['total_updates'])
    check('total_presentations', plan['alignment']['total_presentations'], sum(s['presentations'] for s in plan['alignment']['stages']))
    check('weight_decay', 0.01, icfg['optimizer']['weight_decay']); check('weight_decay_group', 0.01, gcfg['weight_decay'])
    check('clip', plan['alignment']['clip'], icfg['optimizer']['clip']); check('clip_group', plan['alignment']['clip'], gcfg['gradient_clip'])
    check('microbatch', plan['alignment']['microbatch'], gcfg['microbatch'])
    check('qwen_revision', plan['models']['qwen_revision'], icfg['revision']); check('qwen_revision_lang', plan['models']['qwen_revision'], lcfg['revision'])
    check('dtype', plan['models']['dtype'], lcfg['dtype']); check('attention', plan['models']['attention'], lcfg['attention_implementation'])
    check('thinking', plan['models']['thinking'], icfg['enable_thinking'])
    check('encoder', plan['models']['encoder'], icfg['encoder_path']); check('encoder_sha', plan['models']['encoder_sha256'], icfg['encoder_sha256'])
    check('encoder_group', plan['models']['encoder_sha256'], gcfg['encoder_sha256'])
    check('projector', plan['models']['projector'], [icfg['projector']['input_dim'], icfg['projector']['hidden_dim'], icfg['projector']['output_dim']])
    check('activation', plan['models']['activation'], icfg['projector']['activation'])
    check('seed', plan['initialization']['training_seed'], icfg['seed']); check('seed_group', plan['initialization']['training_seed'], gcfg['seed'])
    check('group_dataset', plan['alignment']['group_dataset'], gcfg['dataset'])
    check('individual_recipe', plan['alignment']['individual_recipe'], INDIVIDUAL_CONFIG)
    check('group_recipe_prefix', plan['alignment']['group_recipe'].split(',')[0], GROUP_CONFIG)
    check('qa_recovery_updates', plan['integrity']['qa_recovery_updates'], gcfg['checkpoint_every_updates'])
    check('fresh_checkpoint', plan['initialization']['fresh_checkpoint'], f'outputs/checkpoints/alignment/{INDIVIDUAL_RUN}/fresh-initial.pt')
    check('fresh_sha', plan['initialization']['fresh_checkpoint_sha256'], FRESH_SHA256)
    check('fresh_preflight_sha', plan['initialization']['fresh_preflight_checkpoint_sha256'], FRESH_PREFLIGHT_SHA256)
    check('correct_group_checkpoint_sha', plan['reference_reuse']['correct_group_checkpoint_sha256'], CORRECT_GROUP_SHA256)
    check('generation_max_group', 256, gcfg['generation_max_tokens'])
    check('individual_generation', 'greedy max8,thinkingOFF,original word answers', icfg['evaluation']['generation'])
    joint = read(root / f'outputs/classification/{JOINT_STUDY}/execution_protocol.json')['design_config']
    frozen = read(root / f'outputs/classification/{FROZEN_STUDY}/protocol.json')['config']; c = plan['classification']
    for ours, theirs in (('encoder_lr_joint', 'encoder_lr'), ('projector_lr_joint', 'projector_lr'), ('head_lr', 'head_lr'),
                         ('clip_each_component', 'clip_each_component'), ('batch', 'batch_size'), ('microbatch', 'microbatch'),
                         ('max_epochs', 'max_epochs'), ('patience', 'patience'), ('meaningful_balanced_accuracy_delta', 'meaningful_BACC_delta')):
        check(f'joint.{ours}', c[ours], joint[theirs])
    check('joint.head_l2', 0.01, joint['head_l2']); check('joint.seeds', c['seeds'], joint['seeds'])
    for ours, theirs in (('head_lr', 'head_learning_rate'), ('batch', 'batch_size'), ('microbatch', 'microbatch'),
                         ('max_epochs', 'max_epochs'), ('patience', 'patience'), ('meaningful_balanced_accuracy_delta', 'meaningful_BACC_delta'),
                         ('clip_each_component', 'gradient_clip_head')):
        check(f'frozen.{ours}', c[ours], frozen[theirs])
    check('frozen.head_l2', 0.01, frozen['head_l2_all_linear_weights']); check('frozen.seeds', c['seeds'], frozen['seeds'])
    check('frozen.width', 6144, frozen['three_ball_width']); check('validation_scenes', c['validation_scenes'], frozen['validation_count'])
    return mismatch


def software_evidence(root):
    """Current versus recorded library versions; disclosed, not silently treated as compatible."""
    import importlib.metadata as md
    setup = read(Path(root) / QWEN_SETUP)
    current = {'torch': md.version('torch'), 'transformers': md.version('transformers')}
    recorded = {'torch': setup.get('torch'), 'transformers': setup.get('transformers')}
    return {'current': current, 'recorded_at_qwen_setup': recorded,
            'identical': all(str(current[k]) == str(recorded[k]) for k in current),
            'note': 'Recorded at Qwen setup (2026-10-28), before the reference runs; reference runs did not record versions separately'}


def qwen_snapshot_hashes(root, verify=True):
    root = Path(root); lcfg = read(root / LANGUAGE_CONFIG); setup = read(root / QWEN_SETUP); snapshot = lcfg['local_snapshot']
    files = {}
    for name, receipt in sorted(setup['files'].items()):
        files[f'{snapshot}/{name}'] = file_hash(root / snapshot / name) if verify else receipt['sha256']
        if files[f'{snapshot}/{name}'] != receipt['sha256']:
            raise RuntimeError(f'Pinned Qwen snapshot file changed: {name}')
    return files


def fresh_equivalence(root):
    """CPU tensor equality of the two untrained files (and a CPU seed-42 rebuild); byte equality is not the test."""
    import torch
    from src.models.relationship_language import IdentifiedObjectProjector
    root = Path(root); cfg = runtime_config(root)
    a_path, b_path = root / cfg['fresh_checkpoint'], root / cfg['fresh_preflight_checkpoint']
    assert file_hash(a_path) == FRESH_SHA256 and file_hash(b_path) == FRESH_PREFLIGHT_SHA256
    a = torch.load(a_path, map_location='cpu', weights_only=True); b = torch.load(b_path, map_location='cpu', weights_only=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42); rebuilt = IdentifiedObjectProjector(2048, input_dim=96, hidden_dim=512).state_dict()
    keys = sorted(a['projector_state'])
    equal = keys == sorted(b['projector_state']) == sorted(rebuilt) and all(
        torch.equal(a['projector_state'][k], b['projector_state'][k]) and torch.equal(a['projector_state'][k], rebuilt[k]) for k in keys)
    report = {'files_byte_identical': FRESH_SHA256 == FRESH_PREFLIGHT_SHA256, 'tensor_equal': bool(equal),
              'cpu_seed42_rebuild_equal': bool(equal), 'keys': keys,
              'optimizer_steps': [a.get('optimizer_steps'), b.get('optimizer_steps')],
              'learned_weights_loaded': [a.get('learned_v1_weights_loaded'), b.get('learned_weights_loaded')],
              'seed': [a.get('seed'), b.get('seed')], 'llm_revision': [a.get('llm_revision'), b.get('llm_revision')]}
    if not equal or report['optimizer_steps'] != [0, 0] or report['learned_weights_loaded'] != [False, False]:
        raise RuntimeError(f'Fresh initialization gate failed: {report}')
    return report


def cached_individual_records(root, rows):
    """The saved encoder-feature cache holds exactly these rows (no new preprocessing)."""
    import torch
    root = Path(root); gcfg = read(root / GROUP_CONFIG); path = root / gcfg['old_feature_cache']
    recorded = read(root / f'outputs/alignment/{GROUP_RUN}/source_hashes.json')[gcfg['old_feature_cache']]
    assert file_hash(path) == recorded
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    assert bundle['records'] == rows and bundle['encoder_sha256'] == gcfg['encoder_sha256'] and bundle['audited'] == 3750
    for part, n in (('Training', 3000), ('Validation', 750)):
        f = bundle['features'][part]; assert tuple(f.shape) == (n, 2, 96) and bool(torch.isfinite(f).all())
    return {'cache': gcfg['old_feature_cache'], 'sha256': recorded, 'records_equal_selection': True}


def saved_recipient_orders(root, rows):
    """Recompute the original seeded per-stage orders and compare with the saved original epoch checkpoints."""
    import torch
    from src.training.alignment_single_object import training_order
    root = Path(root); icfg = read(root / INDIVIDUAL_CONFIG); result = {}
    for spec in icfg['curriculum']:
        stage = spec['stage']; scope = rows['Training'][:600 * stage]; generator = torch.Generator().manual_seed(42)
        matched = []
        for epoch in range(1, spec['epochs'] + 1):
            order = training_order(scope, spec['effective_batch'], generator)
            saved = torch.load(root / f'outputs/checkpoints/alignment/{INDIVIDUAL_RUN}/stage{stage}/epoch{epoch}.pt',
                               map_location='cpu', weights_only=True)
            matched.append(saved['order'] == order and torch.equal(saved['shuffle_state'], generator.get_state())
                           and saved['updates'] == epoch * spec['updates'] // spec['epochs'])
        result[f'stage{stage}'] = matched
        if not all(matched):
            raise RuntimeError(f'Recipient order parity failed at stage {stage}: {matched}')
    return result


def validate_targets(rows, grows, scorer):
    from src.data.alignment_ball_extension import target_fact
    bad = [r['sample_id'] for part in rows.values() for r in part if target_fact(r) != r['target']]
    if bad:
        raise RuntimeError(f'Individual coordinate-derived targets do not replay: {bad[:5]}')
    own = {part: sum(bool(scorer(r['answer'], r)['all_facts_correct']) for r in values) for part, values in grows.items()}
    if own != {'Training': 3000, 'Validation': 750}:
        raise RuntimeError(f'Original scorer rejects correctly paired group answers: {own}')
    return {'individual_targets_replayed': sum(len(v) for v in rows.values()), 'group_correct_answers_scored_correct': own}


# ----------------------------------------------------------------------------- source manifest
def _imports(root, relative):
    tree = ast.parse((Path(root) / relative).read_text()); found = set()
    package = Path(relative).parent.parts
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module.split('.') if node.module else []
            if node.level:
                base = list(package[:len(package) - node.level + 1]) + base
            module = '.'.join(base)
            names = [module] + [f'{module}.{a.name}' for a in node.names]
        for name in names:
            if name.startswith('src.'):
                parts = name.split('.'); candidate = Path(*parts).with_suffix('.py')
                if (Path(root) / candidate).exists():
                    found.add(candidate.as_posix())
                elif (Path(root) / Path(*parts) / '__init__.py').exists():
                    found.add((Path(*parts) / '__init__.py').as_posix())
    return found


def discovered_new_files(root):
    root = Path(root); found = {p for p in NEW_RUNTIME_FILES if (root / p).exists()}
    for directory, suffix in (('src', '.py'), ('tests', '.py'), ('configs', '.json')):
        for path in (root / directory).rglob(f'*{suffix}'):
            if 'b2' in path.name.lower() and '__pycache__' not in path.parts:
                found.add(path.relative_to(root).as_posix())
    for path in root.glob('*.md'):
        if 'B2' in path.name and path.name != 'B2_FULL_PAIRING_RESULTS.md':
            found.add(path.name)
    return sorted(found)


def source_manifest(root, extra_code=(), extra_data=()):
    """All new runtime files, plan/protocol/runbooks, transitively imported historical sources and data/reference inputs."""
    root = Path(root); code = set(discovered_new_files(root)) | set(HISTORICAL_SOURCES) | set(extra_code)
    pending = [p for p in code if p.endswith('.py')]
    while pending:
        for found in _imports(root, pending.pop()):
            if found not in code:
                code.add(found); pending.append(found)
    gcfg = read(root / GROUP_CONFIG); manifest = read(root / gcfg['dataset'] / 'manifest.json')
    data = {PLAN, PROTOCOL_DOC, QWEN_SETUP, gcfg['encoder'], gcfg['old_feature_cache'], manifest['feature_cache'],
            gcfg['dataset'] + '/manifest.json', f'outputs/alignment/{INDIVIDUAL_RUN}/stage5/selection.json',
            f'outputs/checkpoints/alignment/{INDIVIDUAL_RUN}/fresh-initial.pt',
            f'outputs/checkpoints/alignment/{PREFLIGHT_RUN}/fresh-initial.pt',
            'outputs/alignment/alignment-v1-relationships-2026-10-25/selection.json',
            'outputs/alignment/ball-v2-plan-2026-10-27/candidate_selection.json.gz'}
    data |= {gcfg['dataset'] + '/' + p for p in manifest['output_hashes'] if p.startswith('budget3000')}
    data |= set(qwen_snapshot_hashes(root, verify=False)) | set(extra_data)
    missing = sorted(p for p in code | data if not (root / p).exists())
    if missing:
        raise FileNotFoundError(f'Manifest entries missing: {missing}')
    return {'code': sorted(code), 'data': sorted(data)}


def source_lock(root, write=False, extra_code=(), extra_data=()):
    """Hash the manifest (and snapshot code). Parent calls with write=True once all code/tests are final."""
    root = Path(root); p = paths(root); manifest = source_manifest(root, extra_code, extra_data)
    hashes = {path: file_hash(root / path) for path in manifest['code'] + manifest['data']}
    qwen = qwen_snapshot_hashes(root, verify=False)
    for path, expected in qwen.items():
        if hashes[path] != expected:
            raise RuntimeError(f'Qwen snapshot hash differs from setup receipt: {path}')
    value = {'status': 'SOURCES_LOCKED', 'run_name': RUN_NAME, 'activity_run_name': ACTIVITY_RUN_NAME,
             'code': manifest['code'], 'data': manifest['data'], 'extra_code': sorted(extra_code), 'extra_data': sorted(extra_data),
             'hashes': hashes, 'manifest_sha256': digest(manifest)}
    if write:
        write_once(p['source_lock'], value)
        for path in manifest['code']:
            target = p['source_snapshots'] / path
            if target.exists():
                assert file_hash(target) == hashes[path], target
            else:
                target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(root / path, target)
    return value


def verify_source_lock(root, include_large=True, require_same_manifest=False, include_docs=True):
    """Recompute every locked hash. With require_same_manifest (parent, before the execution lock),
    also require that no B2 runtime file was added/removed. Runtime checks omit that so a later
    report/runbook file cannot interrupt training. include_docs=False (used inside training loops)
    skips locked Markdown protocol/runbook files so status notes cannot kill a run; they are
    still verified at launch, at stage boundaries and by the audit."""
    root = Path(root); lock = read(paths(root)['source_lock'])
    current = source_manifest(root, lock.get('extra_code', ()), lock.get('extra_data', ())) if require_same_manifest else None
    if require_same_manifest and current != {'code': lock['code'], 'data': lock['data']}:
        raise RuntimeError('Source manifest changed after locking (B2 files added/removed)')
    for path, expected in lock['hashes'].items():
        if not include_large and (root / path).stat().st_size > LARGE_FILE_BYTES:
            continue
        if not include_docs and path.endswith('.md'):
            continue
        if file_hash(root / path) != expected:
            raise RuntimeError(f'Locked source/data changed: {path}')
    return lock


# ----------------------------------------------------------------------------- preparation
def prepare(root, write=False, scorer=None):
    """Static CPU preparation. Returns metadata; writes only when write=True (write-once)."""
    root = Path(root); cfg = runtime_config(root); p = paths(root)
    if p['out'].resolve() == (root / 'outputs/alignment' / INDIVIDUAL_RUN).resolve():
        raise RuntimeError('Output must not be the inherited run')
    mismatch = policy_parity(root)
    if mismatch:
        raise RuntimeError(f'B2 plan differs from the reproduced recipes/policies: {mismatch}')
    scorer = CachedScorer(scorer)
    rows = individual_rows(root); grows, manifest = group_rows(root)
    target_report = validate_targets(rows, grows, scorer)
    seed = cfg['pairing_seed']; assert seed == 4242
    idonors = individual_donors(rows['Training'], seed); gdonors = group_donors(grows['Training'], seed, scorer)
    irecords = individual_records(rows['Training'], idonors); grecords = group_records(grows['Training'], gdonors, scorer)
    isummary = summarize_individual(rows['Training'], idonors); gsummary = summarize_group(grows['Training'], gdonors, grecords)
    assert isummary['complete_answer_incompatibility_rate'] == 1.0 and gsummary['complete_answer_incompatibility_rate'] == 1.0
    assert gsummary['total']['scorer_all_facts_correct'] == 0 and gsummary['total']['pattern_match'] == 0
    assert isummary['inventory_preserved_every_stratum'] and gsummary['inventory_preserved_every_stratum']
    assert isummary['strata'] == 57 and gsummary['strata'] == 18
    references = reference_lock(root)
    fresh = fresh_equivalence(root)
    cache = cached_individual_records(root, rows)
    orders = saved_recipient_orders(root, rows)
    individual_map = {'partition': 'Training', 'seed': seed, 'stratum': ['kind', 'key', 'question'],
                      'method': cfg['plan']['pairing']['method'], 'donor_index': idonors, 'records': irecords,
                      'validation_reassigned': False, 'original_swap_index_used': False}
    group_map = {'partition': 'Training', 'seed': seed, 'stratum': ['module', 'family'], 'arm': 'B',
                 'method': cfg['plan']['pairing']['method'], 'donor_index': gdonors, 'records': grecords,
                 'validation_reassigned': False}
    summary = {'individual': isummary, 'group': gsummary, 'seed': seed, 'targets': target_report,
               'donor_map_individual_digest': digest(individual_map), 'donor_map_group_digest': digest(group_map)}
    parity = {'policy_mismatches': mismatch, 'fresh_initialization': fresh, 'individual_cache': cache,
              'recipient_orders_match_saved_original': orders, 'software': software_evidence(root),
              'qwen_snapshot_matches_setup_receipt': bool(qwen_snapshot_hashes(root, verify=True))}
    metadata = {'status': 'PREPARED_CPU_ONLY', 'run_name': RUN_NAME, 'activity_run_name': ACTIVITY_RUN_NAME,
                'plan_sha256': cfg['plan_sha256'], 'protocol_doc_sha256': cfg['protocol_doc_sha256'],
                'name_override': cfg['name_override'], 'summary': summary, 'parity': parity,
                'reference_files': len(references['files']), 'reference_checks': references['checks'],
                'paths': {k: str(v) for k, v in p.items()}, 'llm_or_encoder_forwards': 0, 'optimizer_steps': 0,
                'testing_opened': False, 'gpu_used': False}
    if write:
        with process_lock(p['out']):
            write_once(p['protocol'], cfg); write_once(p['donor_individual'], individual_map)
            write_once(p['donor_group'], group_map); write_once(p['donor_summary'], summary)
            write_once(p['reference_lock'], references); write_once(p['parity'], parity)
            lock = {k: file_hash(p[k]) for k in ('protocol', 'donor_individual', 'donor_group', 'donor_summary', 'reference_lock', 'parity')}
            write_once(p['preparation'], {**{k: v for k, v in metadata.items() if k not in ('summary', 'parity', 'paths')},
                                          'artifact_sha256': lock})
    return metadata


def verify_preparation(root):
    """Saved preparation files exist, are internally hash-locked, and references are unchanged."""
    root = Path(root); p = paths(root); prep = read(p['preparation'])
    for key, expected in prep['artifact_sha256'].items():
        if file_hash(p[key]) != expected:
            raise RuntimeError(f'{p[key]} changed after preparation')
    if read(p['protocol']) != json.loads(json.dumps(runtime_config(root))):
        raise RuntimeError('Runtime config differs from the saved protocol')
    verify_reference_lock(root, read(p['reference_lock']))
    individual, group = read(p['donor_individual']), read(p['donor_group'])
    summary = read(p['donor_summary'])
    assert digest(individual) == summary['donor_map_individual_digest'] and digest(group) == summary['donor_map_group_digest']
    return prep, individual['donor_index'], group['donor_index']


def execution_lock_requirements(root):
    """Exact fields the parent's suite execution_lock.json must carry before any QA optimizer update."""
    p = paths(root)
    return {'status': 'LOCKED_BEFORE_OPTIMIZER', 'source_lock_sha256': file_hash(p['source_lock']),
            'preparation_sha256': file_hash(p['preparation']), 'qa_preflight_sha256': file_hash(p['out'] / 'preflight.json')}


def verify_execution_lock(root):
    p = paths(root)
    if not p['execution_lock'].exists():
        raise FileNotFoundError(f'{p["execution_lock"]} missing: parent must lock before the QA optimizer')
    lock = read(p['execution_lock']); expected = execution_lock_requirements(root)
    bad = {k: (lock.get(k), v) for k, v in expected.items() if lock.get(k) != v}
    if bad:
        raise RuntimeError(f'Execution lock mismatch: {bad}')
    return lock
