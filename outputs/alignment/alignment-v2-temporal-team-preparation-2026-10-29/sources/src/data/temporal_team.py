"""Observed-only temporal team inputs and coordinate-derived QA preparation.

No optimizer, projector or LLM is loaded. Raw sources are selected by audited
lineup/halfcourt continuity, without reading tactic/event labels.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

import torch

from src.data.movement_pairs import file_hash
from src.data.window_audit import finite_xyz
from src.models.frozen_encoder import load_frozen_encoder

CONFIG = 'configs/alignment_v2_temporal_team_preparation.json'
WINDOWS = ((0,3,6,9,12,15,18,21,24,27),
           (12,15,18,21,24,27,30,33,36,39),
           (21,24,27,30,33,36,39,42,45,48))
UNION = tuple(sorted(set(sum((list(w) for w in WINDOWS), []))))
WINDOW_NAMES = ('Earlier', 'Middle', 'Later')
GROUPS = ('Offense', 'Defense', 'Ball')
FAMILIES = {
    'G1': ('offense_x', 'offense_y', 'defense_x', 'defense_y', 'ball_x', 'ball_y'),
    'G2': ('offense_spread', 'defense_spread', 'ball_offense_distance',
           'ball_defense_distance', 'team_distance', 'ball_speed'),
    'G3': ('offense_motion_spread', 'defense_motion_spread', 'ball_motion',
           'ball_offense_sequence', 'ball_defense_sequence', 'team_distance_sequence'),
}


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def temporal_windows(observed):
    """Select only the 17 stored observations into three valid H10 inputs."""
    if observed.shape[-3:] != (17, 11, 2):
        raise ValueError('Expected [...,17,11,2] observed coordinates')
    indices = torch.tensor([[UNION.index(t) for t in w] for w in WINDOWS])
    return observed[..., indices, :, :]


def pool_context(context):
    if context.shape[-3:] != (3, 11, 96):
        raise ValueError('Expected [...,3,11,96] contextual embeddings')
    return torch.stack((context[..., :5, :].sum(-2),
                        context[..., 5:10, :].sum(-2), context[..., 10, :]), -2)


def quantities(x):
    """All facts use encoder-visible points; distances are to team centroids."""
    offense, defense, ball = x[:, :5].mean(1), x[:, 5:10].mean(1), x[:, 10]
    spread_o = ((x[:, :5]-offense[:, None]).square().sum(-1).mean(-1)).sqrt()
    spread_d = ((x[:, 5:10]-defense[:, None]).square().sum(-1).mean(-1)).sqrt()
    return {
        'offense_x': offense[:, 0], 'offense_y': offense[:, 1],
        'defense_x': defense[:, 0], 'defense_y': defense[:, 1],
        'ball_x': ball[:, 0], 'ball_y': ball[:, 1],
        'offense_spread': spread_o, 'defense_spread': spread_d,
        'ball_offense_distance': (ball-offense).norm(dim=-1),
        'ball_defense_distance': (ball-defense).norm(dim=-1),
        'team_distance': (offense-defense).norm(dim=-1),
        'ball_mean_speed': (ball[1:]-ball[:-1]).norm(dim=-1).mean()/.12,
    }


def category(delta, threshold, margin, words):
    if abs(abs(float(delta))-threshold) <= margin:
        return None
    return words[0] if delta < -threshold else words[1] if delta > threshold else words[2]


def describe(family, value):
    if family.endswith(('_x', '_y')):
        subject, axis = family.rsplit('_', 1)
        subject = {'offense': 'The offensive team centre', 'defense': 'The defensive team centre', 'ball': 'The Ball'}[subject]
        return subject + (' stays approximately unchanged along '+axis if value == 'unchanged' else ' moves in the '+value+' '+axis+' direction')
    if family.endswith('_spread'):
        subject = 'The offensive team' if family.startswith('offense') else 'The defensive team'
        return subject + {'decreases': ' becomes more compact', 'increases': ' becomes more spread out', 'unchanged': ' keeps approximately the same spread'}[value]
    subject = {'ball_offense_distance': 'The distance from the Ball to the offensive team centre',
               'ball_defense_distance': 'The distance from the Ball to the defensive team centre',
               'team_distance': 'The distance between the two team centres'}[family]
    return subject + {'decreases': ' decreases', 'increases': ' increases', 'unchanged': ' stays approximately unchanged'}[value]


def make_qa(scene, family, cfg):
    x = temporal_windows(torch.tensor(scene['observed_xy'], dtype=torch.float64))
    xf = x.float()
    facts = [quantities(w) for w in x]
    facts32 = [quantities(w) for w in xf]
    thresholds = cfg['thresholds']; margin = thresholds['boundary_exclusion_margin']

    def trend(key, wi):
        direction = key.endswith(('_x', '_y'))
        threshold = thresholds['direction_feet' if direction else 'spread_feet' if key.endswith('_spread') else 'distance_feet']
        words = ('negative', 'positive', 'unchanged') if direction else ('decreases', 'increases', 'unchanged')
        d = facts[wi][key][-1]-facts[wi][key][0]
        df = facts32[wi][key][-1]-facts32[wi][key][0]
        v = category(d, threshold, margin, words)
        if v is None or v != category(df, threshold, margin, words):
            return None
        return {'quantity': key, 'window': WINDOW_NAMES[wi], 'first': float(facts[wi][key][0]),
                'last': float(facts[wi][key][-1]), 'delta': float(d), 'threshold': threshold, 'target': v}

    if family in FAMILIES['G1']+FAMILIES['G2'] and family != 'ball_speed':
        # Deterministic question-window allocation independent of coordinates/labels.
        wi = int(digest(scene['scene_id']+family)[:8], 16) % 3
        claim = trend(family, wi)
        if claim is None:
            return None
        if family in FAMILIES['G1']:
            subject, axis = family.rsplit('_', 1)
            subject = {'offense': 'offensive team centre', 'defense': 'defensive team centre', 'ball': 'Ball'}[subject]
            question = f'In the {WINDOW_NAMES[wi].lower()} window, what is the net {axis}-direction of the {subject}?'
        else:
            subject = {'offense_spread': 'offensive team spread', 'defense_spread': 'defensive team spread',
                       'ball_offense_distance': 'distance from the Ball to the offensive team centre',
                       'ball_defense_distance': 'distance from the Ball to the defensive team centre',
                       'team_distance': 'distance between the two team centres'}[family]
            question = f'From the first to the last observation of the {WINDOW_NAMES[wi].lower()} window, how does the {subject} change?'
        target, claims = claim['target'], [claim]
    elif family == 'ball_speed':
        first, last = [float(facts[i]['ball_mean_speed']) for i in (0, 2)]
        df = facts32[2]['ball_mean_speed']-facts32[0]['ball_mean_speed']
        threshold = thresholds['speed_feet_per_second']; words = ('slower', 'faster', 'similar')
        target = category(last-first, threshold, margin, words)
        if target is None or target != category(df, threshold, margin, words):
            return None
        question = 'Compared with the earlier window, is the mean Ball speed in the later window slower, faster, or similar?'
        claims = [{'quantity': 'ball_mean_speed', 'windows': ['Earlier', 'Later'],
                   'first': first, 'last': last, 'delta': last-first, 'threshold': threshold, 'target': target}]
    else:
        keys = {'offense_motion_spread': ('offense_x', 'offense_spread'),
                'defense_motion_spread': ('defense_x', 'defense_spread'), 'ball_motion': ('ball_x', 'ball_y'),
                'ball_offense_sequence': ('ball_offense_distance',),
                'ball_defense_sequence': ('ball_defense_distance',),
                'team_distance_sequence': ('team_distance',)}[family]
        claims = [trend(key, wi) for wi in range(3) for key in keys]
        if any(c is None for c in claims):
            return None
        patterns = [tuple(c['target'] for c in claims[i*len(keys):(i+1)*len(keys)]) for i in range(3)]
        if len(set(patterns)) < 2:
            return None  # Rich module deliberately contains a change in window trends.
        subjects = {'offense_motion_spread': 'the offensive team centre x-direction and team spread',
                    'defense_motion_spread': 'the defensive team centre x-direction and team spread',
                    'ball_motion': 'the Ball x- and y-directions',
                    'ball_offense_sequence': 'the Ball distance to the offensive team centre',
                    'ball_defense_sequence': 'the Ball distance to the defensive team centre',
                    'team_distance_sequence': 'the distance between the two team centres'}
        question = f'Describe {subjects[family]} within the earlier, middle, and later windows, in that order.'
        clauses = []
        for wi, name in enumerate(WINDOW_NAMES):
            terms = [describe(c['quantity'], c['target']) for c in claims[wi*len(keys):(wi+1)*len(keys)]]
            clauses.append(name+': '+ '; '.join(terms))
        target = '. '.join(clauses)+'.'
    return {'scene_id': scene['scene_id'], 'partition': scene['partition'], 'game_id': scene['game_id'],
            'family': family, 'question': question, 'answer': target, 'claims': claims,
            'pattern': '|'.join(c['target'] for c in claims),
            'embedding_input': 'temporal_team_9', 'numeric_facts_in_embedding_input': False}


def extract_sources(root, cfg):
    audit_path = root/'outputs/data_inspection/two_second_halfcourt_audit.json'
    split_path = root/'configs/data_preparation.json'
    audit = json.loads(audit_path.read_text()); assignments = json.loads(split_path.read_text())['assignments']
    imported = root/'data/raw/skillcorner/IMPORT_MANIFEST.json'
    assert audit['source_commit'] == json.loads(imported.read_text())['commit']
    assert audit['direction_supported_all_games']
    hashes = {str(p.relative_to(root)): file_hash(p) for p in (audit_path, split_path, imported)}
    scenes = []
    for game in audit['games']:
        gid = game['game_id']; part = assignments[gid]
        if part not in cfg['partitions']:
            continue  # Do not open Testing tracking or events.
        folder = root/'data/raw/skillcorner/data/matches'/gid
        info_path = folder/f'{gid}_game_data.json'; path = folder/f'{gid}_tracking_data.jsonl.gz'
        hashes[str(path.relative_to(root))] = file_hash(path); hashes[str(info_path.relative_to(root))] = file_hash(info_path)
        home_id = json.loads(info_path.read_text())['homeTeam']['teamId']
        intervals = [(start, run) for run in game['run_manifest']
                     for start in range(run['start_frame'], run['end_frame']-49, cfg['source_stride'])]
        intervals.sort(key=lambda v: v[0]); cursor = 0; frames = []
        with gzip.open(path, 'rt') as stream:
            for line in stream:
                if cursor == len(intervals):
                    break
                frame = json.loads(line); start, run = intervals[cursor]
                if frame['frameIdx'] < start:
                    continue
                assert frame['frameIdx'] == start+len(frames), 'Missing raw frame'
                assert frame['period'] == run['period']
                home, away = frame['homePlayers'], frame['awayPlayers']
                assert sorted(p['playerId'] for p in home) == run['home_player_ids']
                assert sorted(p['playerId'] for p in away) == run['away_player_ids']
                ids = (run['home_player_ids']+run['away_player_ids'] if home_id == run['off_team_id']
                       else run['away_player_ids']+run['home_player_ids'])
                assert len(set(ids)) == 10
                by_id = {p['playerId']: p for p in home+away}
                objects = [by_id[i] for i in ids]+[frame['ball']]
                assert all(finite_xyz(p) for p in objects)
                rot = run['xy_rotation_multiplier']; assert all(rot*p['xyz'][0] < 0 for p in objects[:10])
                frames.append(([[rot*p['xyz'][0], rot*p['xyz'][1]] for p in objects],
                               [bool(p.get('isDetected')) for p in objects]))
                if len(frames) == 51:
                    scenes.append({'scene_id': f'{gid}:{start}:observed51', 'game_id': gid, 'partition': part,
                                   'start_frame': start, 'period': run['period'], 'player_ids': ids,
                                   'rotation': rot, 'observed_offsets': list(UNION),
                                   'observed_xy': [frames[t][0] for t in UNION],
                                   'detected': [frames[t][1] for t in UNION]})
                    cursor += 1; frames = []
        assert cursor == len(intervals) and not frames
        print('TEMPORAL_SOURCE', gid, part, len(intervals), flush=True)
    return scenes, hashes


def choose(candidates, count, used, salt):
    """Round-robin exact patterns and games; source IDs never reused in allocation."""
    buckets = defaultdict(list)
    for qa in candidates:
        if qa['scene_id'] not in used:
            buckets[(qa['pattern'], qa['game_id'])].append(qa)
    for values in buckets.values():
        values.sort(key=lambda q: digest(salt+q['scene_id']))
    keys = sorted(buckets, key=lambda key: digest(salt+str(key)))
    chosen = []
    while len(chosen) < count:
        progress = False
        for key in keys:
            if buckets[key] and len(chosen) < count:
                q = buckets[key].pop(); chosen.append(q); used.add(q['scene_id']); progress = True
        if not progress:
            raise ValueError(f'Insufficient eligible scenes for {salt}: {len(chosen)}/{count}')
    return chosen


def reader_facts(scene):
    values = []
    for name, x in zip(WINDOW_NAMES, temporal_windows(torch.tensor(scene['observed_xy'], dtype=torch.float64))):
        q = quantities(x)
        values.append({'window': name, 'source_offsets': list(WINDOWS[len(values)]),
                       'quantities': {k: (float(v) if v.ndim == 0 else [float(v[0]), float(v[-1])]) for k, v in q.items()}})
    return values


def run(root):
    root = Path(root); cfg = json.loads((root/CONFIG).read_text())
    assert cfg['windows'] == [list(w) for w in WINDOWS] and cfg['partitions'] == ['Training', 'Validation']
    out = root/'outputs/alignment'/cfg['name']; cache_dir = root/'outputs/checkpoints/alignment'/cfg['name']
    if out.exists() or cache_dir.exists():
        raise FileExistsError('Preserve previous preparation; choose a new version explicitly')
    scenes, hashes = extract_sources(root, cfg); by_id = {s['scene_id']: s for s in scenes}
    qa_sets = {}; probes = []; inventory = []; used = set()
    for part in cfg['partitions']:
        candidates = {(module, family): [q for s in scenes if s['partition'] == part
                                        for q in [make_qa(s, family, cfg)] if q is not None]
                      for module, families in FAMILIES.items() for family in families}
        if part == 'Training':
            for stage, count in [('screen', cfg['reader_screen_per_family']), ('confirmation', cfg['reader_confirmation_per_family'])]:
                for (module, family), values in candidates.items():
                    for qa in choose(values, count, used, 'reader42'+stage+family):
                        probes.append({**qa, 'module': module, 'probe_stage': stage,
                                       'reader_only_numeric_facts': reader_facts(by_id[qa['scene_id']])})
        rows = []
        # Allocate the most constrained rich patterns first, without activity labels.
        for module in ('G3', 'G2', 'G1'):
            for family in FAMILIES[module]:
                values = candidates[(module, family)]
                chosen = choose(values, cfg['qa_per_family'][part], used, 'qa42'+part+family)
                rows.extend({**q, 'module': module, 'qa_id': f'{q["scene_id"]}:{module}:{family}'} for q in chosen)
                inventory.append({'partition': part, 'module': module, 'family': family, 'eligible': len(values),
                                  'selected': len(chosen), 'patterns': dict(Counter(q['pattern'] for q in chosen)),
                                  'by_game': dict(Counter(q['game_id'] for q in chosen))})
        qa_sets[part] = sorted(rows, key=lambda q: (q['module'], q['family'], q['qa_id']))
        print('TEMPORAL_QA', part, len(rows), flush=True)
    selected = [by_id[i] for i in sorted(used)]
    # CPU feature extraction only: original frozen encoder, no MLP/LLM/optimizer.
    assert file_hash(root/cfg['encoder']) == cfg['encoder_sha256']
    torch.set_num_threads(4)
    encoder = load_frozen_encoder(root/cfg['encoder']); before = {k: v.clone() for k,v in encoder.state_dict().items()}
    inputs = temporal_windows(torch.tensor([s['observed_xy'] for s in selected], dtype=torch.float32))
    contexts = torch.cat([encoder(x)['context'] for x in inputs.reshape(-1,10,11,2).split(64)]).reshape(-1,3,11,96)
    groups = pool_context(contexts); collapsed = groups.mean(1)
    assert groups.shape == (len(selected),3,3,96) and torch.isfinite(groups).all()
    x = inputs[:4].reshape(-1,10,11,2)
    perm = torch.tensor([4,2,0,3,1,8,5,9,7,6,10])
    direct = encoder(x); permuted = encoder(x[:,:,perm])
    error = (direct['pooled']-permuted['pooled']).abs().max().item()
    assert error < 1e-4
    assert torch.equal(groups[:4].reshape(-1,288), direct['pooled'])
    assert all(torch.equal(v, before[k]) for k,v in encoder.state_dict().items())
    assert all(not p.requires_grad and p.grad is None for p in encoder.parameters())
    assert file_hash(root/cfg['encoder']) == cfg['encoder_sha256']
    out.mkdir(parents=True); cache_dir.mkdir(parents=True)
    for part, rows in qa_sets.items():
        (out/f'qa.{part}.jsonl').write_text(''.join(json.dumps(q, allow_nan=False)+'\n' for q in rows))
    with gzip.open(out/'scenes.jsonl.gz','wt') as stream:
        for scene in selected:
            stream.write(json.dumps(scene, allow_nan=False)+'\n')
    write(out/'reader_cases.json', {'status': 'PREPARED_NOT_RUN', 'formats': ['chronological_table', 'chronological_clauses'], 'cases': probes})
    torch.save({'scene_ids': [s['scene_id'] for s in selected], 'context': contexts, 'group': groups,
                'temporal_tokens': groups.reshape(-1,9,96), 'collapsed_control': collapsed,
                'encoder_sha256': cfg['encoder_sha256'], 'config': cfg}, cache_dir/'features.pt')
    for path in [root/CONFIG, Path(__file__), root/'src/models/frozen_encoder.py', root/'src/models/movement.py', root/cfg['encoder']]:
        hashes[str(path.relative_to(root))] = file_hash(path)
    write(out/'source_hashes.json', hashes)
    write(out/'inventory.json', inventory)
    norms = {'offense_sum': groups[:,:,0].norm(dim=-1).mean().item(),
             'defense_sum': groups[:,:,1].norm(dim=-1).mean().item(),
             'ball': groups[:,:,2].norm(dim=-1).mean().item(),
             'individual_player': contexts[:,:,:10].norm(dim=-1).mean().item()}
    receipt = {'status': 'PREPARED_NOT_TRAINED', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
               'source_candidates': dict(Counter(s['partition'] for s in scenes)), 'selected_unique_scenes': len(selected),
               'qa_counts': {p: dict(Counter(q['module'] for q in rows)) for p,rows in qa_sets.items()},
               'reader_screen_cases': sum(q['probe_stage']=='screen' for q in probes),
               'reader_confirmation_cases': sum(q['probe_stage']=='confirmation' for q in probes),
               'reader_and_qa_scene_ids_disjoint': True, 'raw_intervals_disjoint_within_game': True,
               'group_shape': list(groups.shape), 'within_team_permutation_max_delta': error,
               'mean_vector_norms': norms, 'fixed_scaling_applied': False,
               'feature_cache': str((cache_dir/'features.pt').relative_to(root)),
               'feature_cache_sha256': file_hash(cache_dir/'features.pt'),
               'encoder_unchanged': True, 'optimizer_steps': 0, 'llm_loaded': False,
               'testing_opened': False, 'activity_labels_used_for_selection_or_answers': False,
               'wording_finalized': False, 'training_schedule_locked': False,
               'caveats': ['Overlapping-window trends are not independent phases.',
                           'Targets describe centroid distances, not individual proximity or possession.',
                           'Detected and extrapolated coordinates are both accepted.',
                           'Rich examples deliberately require varying trends; not natural pattern prevalence.',
                           'Existing encoder pretraining used these source games; these are development QA.',
                           'Sum vectors have greater magnitude; no normalization choice made yet.']}
    write(out/'receipt.json', receipt)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    run(Path(__file__).resolve().parents[2])
