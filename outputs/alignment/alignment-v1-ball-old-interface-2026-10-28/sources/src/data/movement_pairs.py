"""NETS-style history / future-velocity pairs from verified SkillCorner runs.

No tactic labels, fitted scaling, PyTorch dependency or model training. Every raw
frame in a pair's interval must pass the existing continuity and halfcourt rules.
"""
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

from .preparation import PARTITIONS
from .window_audit import finite_xyz

L = 10
HORIZONS = (10, 20, 40)
FRAME_STEP = 3
INPUT_STRIDE = L * FRAME_STEP
DT = FRAME_STEP / 25


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def construct_pair(frames, run, home_team_id, horizon):
    """Check all raw frames, then sample every third and difference future x/y."""
    required = FRAME_STEP * (L + horizon - 1) + 1
    if horizon not in HORIZONS or len(frames) != required:
        raise ValueError("Incorrect horizon or raw interval length")
    home_offense = run["off_team_id"] == home_team_id
    offense = run["home_player_ids"] if home_offense else run["away_player_ids"]
    defense = run["away_player_ids"] if home_offense else run["home_player_ids"]
    ids = offense + defense
    if len(ids) != 10 or len(set(ids)) != 10:
        raise ValueError("Expected ten unique player IDs")
    rotation = run["xy_rotation_multiplier"]
    positions, detection = [], []
    extrapolated = 0
    for i, frame in enumerate(frames):
        if frame["frameIdx"] != frames[0]["frameIdx"] + i or frame["period"] != run["period"]:
            raise ValueError("Frame gap or period change")
        home, away = frame.get("homePlayers", []), frame.get("awayPlayers", [])
        if sorted(p["playerId"] for p in home) != run["home_player_ids"] or sorted(p["playerId"] for p in away) != run["away_player_ids"]:
            raise ValueError("Lineup changed")
        by_id = {p["playerId"]: p for p in home + away}
        objects = [by_id[p] for p in ids] + [frame.get("ball", {})]
        if not all(finite_xyz(p) for p in objects):
            raise ValueError("Missing/nonfinite coordinates")
        if not all(rotation * p["xyz"][0] < 0 for p in objects[:10]):
            raise ValueError("Player outside attacking half")
        extrapolated += sum(not bool(p.get("isDetected")) for p in objects)
        if i % FRAME_STEP == 0:
            positions.append([[rotation * p["xyz"][0], rotation * p["xyz"][1]] for p in objects])
            detection.append([bool(p.get("isDetected")) for p in objects])
    velocity = [[[ (positions[t][o][c] - positions[t - 1][o][c]) / DT
                   for c in range(2)] for o in range(11)] for t in range(L, L + horizon)]
    return {"input_xy": positions[:L], "target_velocity": velocity,
            "future_xy": positions[L:], "player_ids": ids,
            "jerseys": [by_id[p].get("jersey") for p in ids],
            "roles": ["attacker"] * 5 + ["defender"] * 5 + ["ball"],
            "sampled_detection": detection,
            "raw_extrapolated_positions": extrapolated,
            "raw_object_positions": required * 11}


def prepare_movement_pairs(root, progress=None):
    root = Path(root)
    audit_path = root / "outputs/data_inspection/two_second_halfcourt_audit.json"
    split_path = root / "configs/data_preparation.json"
    audit = json.loads(audit_path.read_text())
    split = json.loads(split_path.read_text())
    source = root / "data/raw/skillcorner"
    imported = json.loads((source / "IMPORT_MANIFEST.json").read_text())
    if audit["source_commit"] != imported["commit"] or not audit["direction_supported_all_games"]:
        raise ValueError("Audit/source version or direction evidence mismatch")
    assignments = split["assignments"]
    if set(assignments) != {g["game_id"] for g in audit["games"]} or any(p not in PARTITIONS for p in assignments.values()):
        raise ValueError("Every game needs exactly one valid partition")
    if any(p not in assignments.values() for p in PARTITIONS):
        raise ValueError("All three game partitions must be represented")
    destination = root / "data/processed/nets_movement_v1"
    destination.mkdir(parents=True, exist_ok=True)
    samples, game_reports = [], []
    for game in audit["games"]:
        gid = game["game_id"]
        folder = source / "data/matches" / gid
        info = json.loads((folder / f"{gid}_game_data.json").read_text())
        events = json.loads((folder / f"{gid}_dynamic_events.json").read_text())
        possessions = {p["id"]: p for p in events["possessions"]}
        pending_candidates, counts = [], {h: Counter() for h in HORIZONS}
        for run in game["run_manifest"]:
            possession = possessions[run["possession_id"]]
            if possession["period"] != run["period"] or possession["startFrame"] > run["start_frame"] or possession["endFrame"] < run["end_frame"]:
                raise ValueError("Audit run not contained in its source possession")
            starts = list(range(run["start_frame"], run["end_frame"] - 26, INPUT_STRIDE))
            duration = (possession["endFrame"] - possession["startFrame"]) / 25
            for h in HORIZONS:
                counts[h]["history_candidates"] += len(starts)
                if duration < 3:
                    counts[h]["excluded_possession_under_3s"] += len(starts)
                    continue
                for start in starts:
                    end = start + FRAME_STEP * (L + h - 1)
                    if end > run["end_frame"]:
                        counts[h]["excluded_insufficient_valid_future"] += 1
                        continue
                    pending_candidates.append((start, end, h, run))
        pending_candidates.sort(key=lambda item: (item[0], item[2]))
        cache, pending, cursor = {}, [], 0
        temporary_files = {}
        with ExitStack() as stack:
            output = {}
            for h in HORIZONS:
                path = destination / f"{gid}.h{h}.jsonl.gz"
                temporary_files[h] = (path.with_suffix(".tmp"), path)
                output[h] = stack.enter_context(gzip.open(temporary_files[h][0], "wt"))
            tracking = stack.enter_context(gzip.open(folder / f"{gid}_tracking_data.jsonl.gz", "rt"))
            for line in tracking:
                frame = json.loads(line)
                number = frame["frameIdx"]
                while cursor < len(pending_candidates) and pending_candidates[cursor][0] <= number:
                    pending.append(pending_candidates[cursor])
                    cursor += 1
                cache[number] = frame
                remaining = []
                for start, end, h, run in pending:
                    if end > number:
                        remaining.append((start, end, h, run))
                        continue
                    record = construct_pair([cache[i] for i in range(start, end + 1)], run, info["homeTeam"]["teamId"], h)
                    sample_id = f"{gid}:{start}:h{h}"
                    index = {"sample_id": sample_id, "game_id": gid, "partition": assignments[gid],
                             "horizon": h, "start_frame": start, "last_input_frame": start + 27,
                             "first_future_frame": start + 30, "end_frame": end,
                             "period": run["period"], "possession_id": run["possession_id"],
                             "xy_rotation_multiplier": run["xy_rotation_multiplier"]}
                    samples.append(index)
                    output[h].write(json.dumps({"sample_id": sample_id, **record}, separators=(",", ":"), allow_nan=False) + "\n")
                    counts[h]["exported_pairs"] += 1
                pending = remaining
                cache = {k: v for k, v in cache.items() if k >= number - FRAME_STEP * (L + max(HORIZONS) - 1)}
                if cursor == len(pending_candidates) and not pending:
                    break
            if pending or cursor != len(pending_candidates):
                raise ValueError("Source ended before all pairs were exported")
        for temporary, path in temporary_files.values():
            temporary.replace(path)
        game_reports.append({"game_id": gid, "home": game["home"], "away": game["away"],
                             "partition": assignments[gid], "horizons": {str(h): dict(counts[h]) for h in HORIZONS}})
        if progress:
            progress(gid, {h: counts[h]["exported_pairs"] for h in HORIZONS})
    for sample in samples:
        if sample["partition"] != assignments[sample["game_id"]]:
            raise ValueError("Sample split mismatch")
    totals = {str(h): {p: sum(s["horizon"] == h and s["partition"] == p for s in samples) for p in PARTITIONS} for h in HORIZONS}
    if any(not totals[str(h)][p] for h in HORIZONS for p in PARTITIONS):
        raise ValueError("A horizon has an empty partition")
    manifest = {"version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "source_commit": imported["commit"], "audit_sha256": file_hash(audit_path),
                "split_config_sha256": file_hash(split_path), "assignments": assignments, "provisional_split": True,
                "specification": {"input_steps": L, "horizons": list(HORIZONS), "raw_fps": 25,
                                  "frame_step": FRAME_STEP, "dt_seconds": DT, "input_stride_raw_frames": INPUT_STRIDE,
                                  "nominal_input_seconds": 1.2, "input_first_to_last_seconds": 1.08,
                                  "target_units": "feet/second", "coordinate_units": "feet", "attack": "negative x",
                                  "slot_order": "five sorted attackers, five sorted defenders, ball",
                                  "selection": "raw-complete stable-lineup halfcourt runs, same possession/period for history AND future; provider possession duration >=3s",
                                  "role_source": "provider possession metadata", "quality": "detected/extrapolated accepted, no interpolation",
                                  "downsampling_phase": "anchored separately at each valid run start",
                                  "scaling": "no fitted scaling", "tactic_labels": "not read for sampling or included as features"},
                "leakage_check": {"passed": True, "cross_partition_source_overlap": False,
                                  "method": "Every complete history+future interval inherits its one whole-game partition."},
                "totals": totals, "games": game_reports, "samples": samples}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (root / "outputs/data_inspection/movement_pair_summary.json").write_text(json.dumps({k: v for k, v in manifest.items() if k != "samples"}, indent=2) + "\n")
    (root / "configs/movement_pretraining.json").write_text(json.dumps({"default_horizon": 10, "specification": manifest["specification"], "assignments": assignments}, indent=2) + "\n")
    return manifest


def load_pair(root, index):
    path = Path(root) / "data/processed/nets_movement_v1" / f"{index['game_id']}.h{index['horizon']}.jsonl.gz"
    with gzip.open(path, "rt") as stream:
        return next(r for r in map(json.loads, stream) if r["sample_id"] == index["sample_id"])
