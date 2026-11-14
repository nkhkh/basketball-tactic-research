"""Load existing event-centered prepared histories for a closed activity task."""
from collections import Counter
import gzip
import json
import torch
from src.data.movement_pairs import file_hash


def select_events(manifest, partition):
    if partition not in ('Training', 'Validation', 'Testing'):
        raise ValueError('Unknown partition')
    candidates = [w for w in manifest['windows'] if w['partition'] == partition and w['kind'] in ('picks', 'handoffs')]
    clean = [w for w in candidates if not w['combined'] and not w['other_target_center_in_window']]
    selected = {}
    for row in sorted(clean, key=lambda w: (w['game_id'], w['start_frame'], w['event_id'])):
        selected.setdefault((row['game_id'], row['possession_id']), row)
    rows = list(selected.values())
    counts = {'candidates': len(candidates), 'clean': len(clean), 'selected': len(rows),
        'classes': dict(Counter(r['kind'] for r in rows)),
        'by_game': {g: dict(Counter(r['kind'] for r in rows if r['game_id']==g)) for g in sorted({r['game_id'] for r in rows})}}
    if not rows or set(counts['classes']) != {'picks','handoffs'}:
        raise ValueError('Both classes required')
    return rows, counts


def load_partition(root, manifest, partition, offsets):
    rows, counts = select_events(manifest, partition)
    wanted = {r['window_id'] for r in rows}
    records, hashes = {}, {}
    for game in sorted({r['game_id'] for r in rows}):
        if manifest['assignments'][game] != partition:
            raise ValueError('Assignment mismatch')
        path = root / 'data/processed/two_second_v1' / (game+'.jsonl.gz')
        hashes[str(path.relative_to(root))] = file_hash(path)
        with gzip.open(path, 'rt') as stream:
            for line in stream:
                r = json.loads(line)
                if r['window_id'] in wanted:
                    if r['window_id'] in records:
                        raise ValueError('Duplicate window')
                    records[r['window_id']] = r
    if set(records) != wanted:
        raise ValueError('Missing prepared windows')
    arrays, detections = [], []
    for row in rows:
        r = records[row['window_id']]
        xy = torch.tensor(r['xy'],dtype=torch.float32)
        if xy.shape != (51,11,2) or not torch.isfinite(xy).all() or not (xy[:,:10,0] < 0).all():
            raise ValueError('Incomplete or non-halfcourt window')
        if len(r['player_ids'])!=10 or len(set(r['player_ids']))!=10:
            raise ValueError('Invalid player slots')
        arrays.append(xy[offsets])
        detections.append(torch.tensor(r['detected'],dtype=torch.bool)[offsets])
    x = torch.stack(arrays)
    flags = torch.stack(detections)
    return rows, counts, x, hashes, {'all_selected_windows_complete':True,
        'all_players_in_attacking_half':True,'ball_complete_unrestricted':True,
        'player_detected_fraction':flags[:,:,:10].float().mean().item(),
        'ball_detected_fraction':flags[:,:,10].float().mean().item()}
