"""Audit prepared coordinates/features/QA and export reader requests, no LLM."""
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import re

import torch
from transformers import AutoTokenizer

from src.data.movement_pairs import file_hash
from src.data.temporal_team import CONFIG, FAMILIES, GROUPS, UNION, WINDOWS, WINDOW_NAMES, write


def run(root):
    root = Path(root); cfg = json.loads((root/CONFIG).read_text())
    out = root/'outputs/alignment'/cfg['name']; receipt = json.loads((out/'receipt.json').read_text())
    for p,h in json.loads((out/'source_hashes.json').read_text()).items():
        assert file_hash(root/p) == h, p
    assert file_hash(root/receipt['feature_cache']) == receipt['feature_cache_sha256']
    with gzip.open(out/'scenes.jsonl.gz','rt') as f:
        scenes = {s['scene_id']:s for s in map(json.loads,f)}
    qa = {p: [json.loads(line) for line in (out/f'qa.{p}.jsonl').read_text().splitlines()]
          for p in cfg['partitions']}
    probes = json.loads((out/'reader_cases.json').read_text())['cases']
    qa_ids = {q['scene_id'] for rows in qa.values() for q in rows}
    probe_ids = {q['scene_id'] for q in probes}
    assert len(qa_ids) == 2250 and len(probe_ids) == 108 and not qa_ids&probe_ids
    assert set(scenes) == qa_ids|probe_ids
    assert all(q['partition']=='Training' for q in probes)
    prior_files = []
    for directory in (root/'outputs/alignment').iterdir():
        if directory.is_dir() and (directory.name.startswith('ball-relationship-') or
                                   ('qwen1.7b-reader' in directory.name)):
            prior_files.extend(directory.glob('*.json'))
    old_histories = set()
    for path in prior_files:
        old_histories.update(re.findall(r'(\d{6}:\d+:h10)',path.read_text()))
    old_by_game = {}
    for value in old_histories:
        gid,start,_ = value.split(':')
        old_by_game.setdefault(gid,set()).update(int(start)+t for t in range(0,28,3))
    reader_overlap = sum(bool({s['start_frame']+t for t in UNION}&old_by_game.get(s['game_id'],set()))
                         for sid,s in scenes.items() if sid in probe_ids)
    overlap_audit = {'prior_reader_json_sources':{str(p.relative_to(root)):file_hash(p) for p in prior_files},
                     'prior_h10_ids_found':len(old_histories),
                     'reader_scenes_with_any_observed_timestamp_overlap':reader_overlap,
                     'reader_scene_count':108,
                     'scope':'Recorded h10 IDs in prior ball and Qwen1.7B reader JSON outputs; not an exhaustive raw-history independence claim.'}
    write(out/'prior_reader_overlap.json',overlap_audit)
    # Independent scalar-coordinate target reconstruction, rather than calling the builder.
    def scalar_values(scene, key, window):
        indices = [UNION.index(t) for t in WINDOWS[WINDOW_NAMES.index(window)]]
        values = []
        for i in indices:
            xy = scene['observed_xy'][i]
            o = [sum(p[c] for p in xy[:5])/5 for c in (0,1)]
            d = [sum(p[c] for p in xy[5:10])/5 for c in (0,1)]
            if key.endswith(('_x','_y')):
                obj,axis = key.rsplit('_',1)
                value = {'offense':o,'defense':d,'ball':xy[10]}[obj][0 if axis=='x' else 1]
            elif key.endswith('_spread'):
                group,centre = (xy[:5],o) if key=='offense_spread' else (xy[5:10],d)
                value = math.sqrt(sum(math.dist(p,centre)**2 for p in group)/5)
            else:
                a,b = {'ball_offense_distance':(xy[10],o),'ball_defense_distance':(xy[10],d),
                       'team_distance':(o,d)}[key]
                value = math.dist(a,b)
            values.append(value)
        return values
    claims_checked = 0
    for q in [q for rows in qa.values() for q in rows]+probes:
        scene = scenes[q['scene_id']]
        assert scene['partition']==q['partition'] and scene['game_id']==q['game_id']
        assert not q['numeric_facts_in_embedding_input']
        for c in q['claims']:
            key = c['quantity']
            if key=='ball_mean_speed':
                speeds = []
                for window in (WINDOWS[0],WINDOWS[2]):
                    points = [scene['observed_xy'][UNION.index(t)][10] for t in window]
                    speeds.append(sum(math.dist(a,b) for a,b in zip(points,points[1:]))/(9*.12))
                first,last = speeds; words = ('slower','faster','similar')
            else:
                values = scalar_values(scene,key,c['window']);first,last = values[0],values[-1]
                words = ('negative','positive','unchanged') if key.endswith(('_x','_y')) else ('decreases','increases','unchanged')
            assert abs(first-c['first'])<1e-9 and abs(last-c['last'])<1e-9
            delta=last-first; threshold=c['threshold']
            assert abs(abs(delta)-threshold)>cfg['thresholds']['boundary_exclusion_margin']
            answer = words[0] if delta < -threshold else words[1] if delta > threshold else words[2]
            assert answer==c['target'];claims_checked+=1
        if q['family'] not in FAMILIES['G3']:assert q['answer']==q['claims'][0]['target']
        else:
            assert q['answer'].index('Earlier:') < q['answer'].index('Middle:') < q['answer'].index('Later:')
    for gid in {s['game_id'] for s in scenes.values()}:
        starts=sorted(s['start_frame'] for s in scenes.values() if s['game_id']==gid)
        assert all(b-a>=51 for a,b in zip(starts,starts[1:]))
    features=torch.load(root/receipt['feature_cache'],map_location='cpu',weights_only=True)
    assert features['scene_ids']==sorted(scenes)
    c=features['context'];g=features['group']
    assert torch.equal(g[:,:,0],c[:,:,:5].sum(2)) and torch.equal(g[:,:,1],c[:,:,5:10].sum(2))
    assert torch.equal(g[:,:,2],c[:,:,10]) and torch.equal(features['temporal_tokens'],g.reshape(-1,9,96))
    assert torch.equal(features['collapsed_control'],g.mean(1))
    rules=('Coordinates are in feet. The attacking basket is in the negative x direction. '
           'A team centre is the mean position of its five players. Team spread is RMS distance to that centre. '
           'Net x/y changes greater than 0.5 feet are positive, below -0.5 negative; otherwise unchanged. '
           'Distance changes use the same 0.5-foot threshold; spread changes use 0.25 feet. '
           'Compare mean Ball speeds with a 0.5 feet/second threshold. '
           'Earlier, middle and later are overlapping windows, not independent periods. '
           'Answer the question from the provided observations. For basic questions use the requested category; '
           'for descriptions give Earlier, Middle and Later clauses in order. Do not infer possession or activities.')
    # Paired presentations have exactly the same six-decimal facts and questions.
    requests=[]
    for q in probes:
        for fmt in ('chronological_table','chronological_clauses'):
            if q['probe_stage']=='confirmation':
                status='PENDING_SCREEN_FORMAT_SELECTION'
            else:status='PREPARED_NOT_RUN'
            lines=[]
            if fmt=='chronological_table':lines=['Window | Quantity | First | Last (or mean speed)', '---|---|---:|---:']
            for w in q['reader_only_numeric_facts']:
                for key,v in w['quantities'].items():
                    if isinstance(v,list):a,b=f'{v[0]:.6f}',f'{v[1]:.6f}'
                    else:a,b='mean',f'{v:.6f}'
                    if fmt=='chronological_table':lines.append(f'{w["window"]} | {key} | {a} | {b}')
                    else:lines.append(f'{w["window"]}: {key}, first={a}, last={b}.')
            requests.append({'case_id':q['scene_id']+':'+q['family'], 'stage':q['probe_stage'],
                             'format':fmt,'status':status,'system':rules,'user':'\n'.join(lines)+'\n\n'+q['question'],
                             'expected_answer':q['answer'], 'family':q['family']})
    # Confirmation includes both *unrun alternatives* on disk, but only the
    # Training-screen-selected format may run. 72 screen +72 confirm =144 cap.
    (out/'reader_requests.jsonl').write_text(''.join(json.dumps(q)+'\n' for q in requests))
    layout={'status':'INPUT_SPECIFICATION_NO_LLM_FORWARD', 'cache':receipt['feature_cache'],
            'cache_row_key':'scene_id', 'token_width_before_projector':96,
            'projector_architecture':[96,512,2048], 'continuous_tokens':9,
            'system_rules':rules,'per_record_coordinate_statistics_in_embedding_prompt':False,
            'slots':[{'index':wi*3+gi,'window':w,'group':group,
                      'ordinary_text_marker':f'{w} window, {group}:', 'cache_index':[wi,gi]}
                     for wi,w in enumerate(WINDOW_NAMES) for gi,group in enumerate(GROUPS)],
            'note':'Markers are ordinary tokenizer text. Insert projected continuous vectors at slots; do not print vector coordinates.'}
    write(out/'embedding_layout.json',layout)
    language=json.loads((root/'configs/language_model_v2_qwen3_1_7b.json').read_text())
    tokenizer=AutoTokenizer.from_pretrained(root/language['local_snapshot'],local_files_only=True)
    lengths={module:[len(tokenizer.encode(q['answer'],add_special_tokens=False))+1
                     for rows in qa.values() for q in rows if q['module']==module] for module in FAMILIES}
    max_tokens={m:max(v) for m,v in lengths.items()}
    detected=torch.tensor([s['detected'] for s in scenes.values()],dtype=torch.float32)
    inventory=json.loads((out/'inventory.json').read_text())
    lines=['# Temporal team pooling and QA preparation','',
           '**Prepared without training or Qwen inference.** The original frozen epoch277 encoder was used on CPU. '
           'No MLP was initialized or updated. This is the representation/data stage; wording has not yet been tested.','',
           'This adapts NETS-style contextual team sums and SensorLLM’s use of multiple temporal embeddings. '
           'The specific three overlapping windows are our local design, not a claim that SensorLLM uses this exact layout.','',
           '| Window | Sampled frame offsets | Span |','|---|---|---|']
    for name,w in zip(WINDOW_NAMES,WINDOWS):lines.append(f'| {name} | {", ".join(map(str,w))} | {w[0]/25:.2f}–{w[-1]/25:.2f}s |')
    lines+=['','Each window contains ten observations. Their union contains17timestamps. '
            'All team and Ball targets use these timestamps only. Full51-frame raw intervals are checked for stable IDs, '
            'roles, period, finite coordinates and halfcourt continuity.','',
            'For each window: contextual player vectors → sum five offense vectors / sum five defense vectors / retain Ball. '
            'The saved result is three96-wide vectors per window, nine vectors overall. '
            'The existing96→512→2048 MLP can later project each separately. Chronology is Earlier→Middle→Later; within each window Offense→Defense→Ball.','',
            '| Module | Scope | Training QA | Validation QA |','|---|---|---:|---:|',
            '| G1 | Offense/defense centroid and Ball x/y direction |600|150|',
            '| G2 | Team spread, Ball–team-centre distance, team-centre separation, Ball speed comparison |600|150|',
            '| G3 | Ordered three-window descriptions, including motion plus spread and Ball x/y |600|150|','',
            'Each module has six families,100Training/25Validation questions per family. '
            'The2250questions use2250distinct source intervals. Another108distinct Training intervals are reserved for wording checks: '
            '36screen cases with two formats, then72confirmation cases using only the screen-selected format (144generations total when separately run). '
            'The source pool contains5923Training/1831Validation intervals selected without tactic labels; no Testing tracking was opened.','',
            '## Real prepared examples','']
    for family in ('offense_x','offense_spread','ball_offense_distance','ball_speed','ball_motion','ball_offense_sequence'):
        q=next(q for q in qa['Training'] if q['family']==family)
        lines += [f'**{family}** — `{q["scene_id"]}`', '',q['question'],'', '> '+q['answer'],'']
    lines+=['## Target rules and limitations','',rules,'',
            'Examples within0.02units of a threshold boundary are excluded; float64 and encoder-float32 category agreement is required. '
            'Patterns and source games are cycled during selection. Rich examples deliberately contain changing window trends; '
            'their distribution is a teaching allocation, not natural activity prevalence. Full per-family class/pattern/game counts are in inventory.json.','',
            'A decreasing Ball-to-team-centre distance does not mean the Ball approaches every player. '
            'Team sums do not identify a receiving player or establish a pass, possession, pick or handoff. '
            'The encoder was already pretrained using these games; these are development sets. '
            'Intervals are disjoint within this preparation, but nearby histories and prior studies can share source frames. '
            f'Among108reserved reader scenes, {reader_overlap} share at least one observed timestamp with recorded '
            f'prior-reader H10 histories ({len(old_histories)}unique prior IDs found); prior_reader_overlap.json records the scope and source hashes.','',
            f'Player detected fraction: {detected[:,:,:10].mean().item():.2%}; Ball detected fraction: {detected[:,:,10].mean().item():.2%}. '
            'Both detected and provider-extrapolated coordinates are accepted, as in the original pipeline. '
            'All selected Ball detection flags are false; Ball-derived answers describe the supplied trajectories, not independently verified Ball motion. '
            'These draft thresholds are conventions, not estimates of tracking accuracy.','',
            f'Independent scalar audit replayed {claims_checked} target claims. Team permutation maximum embedding difference: '
            f'{receipt["within_team_permutation_max_delta"]:.3g}. Original encoder and original studies are preserved.','',
            f'Mean vector norms: offense sum {receipt["mean_vector_norms"]["offense_sum"]:.2f}, defense sum '
            f'{receipt["mean_vector_norms"]["defense_sum"]:.2f}, Ball {receipt["mean_vector_norms"]["ball"]:.2f}, '
            f'individual player {receipt["mean_vector_norms"]["individual_player"]:.2f}. '
            'No scaling has been applied. This difference must be reviewed before an optimizer run, especially for a V2 warm start.','',
            f'Maximum target lengths including EOS, using the installed tokenizer only: {max_tokens}. '
            'The longest prepared target fits within the proposed128-token reader cap.' if max(max_tokens.values())<=128 else
            f'Maximum target lengths including EOS: {max_tokens}. Review the proposed reader cap before inference.','',
            '## Next step','',
            'Inspect these example targets and run the bounded Training-only wording comparison when requested. '
            'The numeric facts in reader_requests.jsonl are reader diagnostics only; embedding_layout.json supplies no per-scene statistics. '
            'No Qwen answers, wording winner, new alignment result or classification result exists yet. '
            'Training, backward/gradient preflights and the four-arm budget remain unlaunched.','']
    (root/'V2_TEMPORAL_TEAM_PREPARATION.md').write_text('\n'.join(lines))
    write(out/'verification.json',{'status':'PREPARATION_VERIFIED','claims_independently_recomputed':claims_checked,
                                 'unique_qa_scenes':2250,'unique_reader_scenes':108,
                                 'pooling_cache_exactly_replayed':True,'raw_intervals_disjoint':True,
                                 'source_hashes_match':True,'max_answer_tokens_with_eos':max_tokens,
                                 'player_detected_fraction':detected[:,:,:10].mean().item(),
                                 'ball_detected_fraction':detected[:,:,10].mean().item(),
                                 'llm_forwards':0,'optimizer_steps':0,'reader_generations_run':0,
                                 'reader_generation_cap':144,'confirmation_run_rule':'Only screen-selected format',
                                 'report_sha256':file_hash(root/'V2_TEMPORAL_TEAM_PREPARATION.md')})
    print('Prepared QA and pooling independently verified; reader requests remain unrun.',flush=True)


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
