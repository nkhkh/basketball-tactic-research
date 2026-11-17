"""Materialize audited two-second windows without fitting any model statistics.

The saved audit supplies eligibility; source frames are checked again before export.
Tactic metadata is kept in the index, outside the numerical model inputs.
"""
from bisect import bisect_right
from collections import Counter
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path

from .window_audit import finite_xyz


PARTITIONS = ("Training", "Validation", "Testing")


def validate_partitioning(windows, assignments):
    """Whole-game assignment prevents shared frames, possessions and events."""
    game_sets = {p: set() for p in PARTITIONS}
    for w in windows:
        partition = assignments[w["game_id"]]
        if partition not in game_sets:
            raise ValueError("Unknown partition")
        if w.get("partition", partition) != partition:
            raise ValueError("A window disagrees with its game's partition")
        game_sets[partition].add(w["game_id"])
    if any(game_sets[a] & game_sets[b] for i, a in enumerate(PARTITIONS) for b in PARTITIONS[i + 1:]):
        raise ValueError("Games occur in multiple partitions")
    if any(not game_sets[p] for p in PARTITIONS):
        raise ValueError("Each partition must contain at least one game with windows")
    return {"passed": True, "shared_games": 0, "shared_source_frames": 0,
            "shared_possessions": 0, "shared_event_ids": 0,
            "method": "Every indexed window is checked against one whole-game assignment; all source identities are keyed by game."}


def normalize_window(frames, run, home_team_id):
    """Return [51,11,2] x/y plus separate visualization/quality information."""
    if len(frames) != 51:
        raise ValueError("A window must contain 51 snapshots")
    home_offense = run["off_team_id"] == home_team_id
    offense = run["home_player_ids"] if home_offense else run["away_player_ids"]
    defense = run["away_player_ids"] if home_offense else run["home_player_ids"]
    ids = offense + defense
    rotation = run["xy_rotation_multiplier"]
    xy, z, speed, detected, clocks = [], [], [], [], []
    for i, f in enumerate(frames):
        if f["frameIdx"] != frames[0]["frameIdx"] + i or f["period"] != run["period"]:
            raise ValueError("Source frame gap or period change")
        home, away = f["homePlayers"], f["awayPlayers"]
        if sorted(p["playerId"] for p in home) != run["home_player_ids"] or sorted(p["playerId"] for p in away) != run["away_player_ids"]:
            raise ValueError("Lineup differs from audited run")
        by_id = {p["playerId"]: p for p in home + away}
        objects = [by_id[p] for p in ids] + [f["ball"]]
        if len(by_id) != 10 or not all(finite_xyz(p) for p in objects):
            raise ValueError("Incomplete coordinates")
        if not all(rotation * p["xyz"][0] < 0 for p in objects[:10]):
            raise ValueError("Player outside attacking half")
        xy.append([[rotation * p["xyz"][0], rotation * p["xyz"][1]] for p in objects])
        z.append([p["xyz"][2] for p in objects])
        speed.append([p.get("speed") for p in objects])
        detected.append([p.get("isDetected", False) for p in objects])
        clocks.append(f.get("gameClock"))
    return {"xy": xy, "player_ids": ids, "jerseys": [by_id[p].get("jersey") for p in ids],
            "z": z, "speed": speed, "detected": detected, "game_clocks": clocks}


def prepare_dataset(root, assignments=None, progress=None):
    root = Path(root)
    audit = json.loads((root / "outputs/data_inspection/two_second_halfcourt_audit.json").read_text())
    source = root / "data/raw/skillcorner"
    imported = json.loads((source / "IMPORT_MANIFEST.json").read_text())
    if audit["source_commit"] != imported["commit"] or not audit["direction_supported_all_games"]:
        raise ValueError("Audit provenance or directional verification failed")
    games = audit["games"]
    if assignments is None:
        assignments = {g["game_id"]: PARTITIONS[0 if i < 6 else 1 if i < 8 else 2] for i, g in enumerate(games)}
    if set(assignments) != {g["game_id"] for g in games}:
        raise ValueError("Assign every source game exactly once")
    windows = []
    for g in games:
        for run in g["run_manifest"]:
            for start in range(run["start_frame"], run["end_frame"] - 49, 51):
                windows.append({"game_id": g["game_id"], "kind": "movement", "start_frame": start, "end_frame": start + 50})
        for event in g["labeled_window_manifest"]:
            windows.append({**event, "game_id": g["game_id"], "kind": event["family"]})
    for i, w in enumerate(windows):
        w["window_id"] = i
        w["partition"] = assignments[w["game_id"]]
    leakage = validate_partitioning(windows, assignments)
    destination = root / "data/processed/two_second_v1"
    destination.mkdir(parents=True, exist_ok=True)
    for g in games:
        gid = g["game_id"]
        folder = source / "data/matches" / gid
        info = json.loads((folder / f"{gid}_game_data.json").read_text())
        selected = sorted([w for w in windows if w["game_id"] == gid], key=lambda w: w["start_frame"])
        runs = g["run_manifest"]
        starts = [r["start_frame"] for r in runs]
        cache, pending, cursor, exported = {}, [], 0, 0
        path = destination / f"{gid}.jsonl.gz"
        temporary = path.with_suffix(".tmp")
        with gzip.open(folder / f"{gid}_tracking_data.jsonl.gz", "rt") as tracking, gzip.open(temporary, "wt") as output:
            for line in tracking:
                f = json.loads(line)
                n = f["frameIdx"]
                while cursor < len(selected) and selected[cursor]["start_frame"] <= n:
                    pending.append(selected[cursor])
                    cursor += 1
                cache[n] = f
                remaining = []
                for w in pending:
                    if w["end_frame"] > n:
                        remaining.append(w)
                        continue
                    run = runs[bisect_right(starts, w["start_frame"]) - 1]
                    if w["end_frame"] > run["end_frame"]:
                        raise ValueError("Window crosses a valid run boundary")
                    frames = [cache[k] for k in range(w["start_frame"], w["end_frame"] + 1)]
                    record = normalize_window(frames, run, info["homeTeam"]["teamId"])
                    w.update(period=run["period"], possession_id=run["possession_id"],
                             xy_rotation_multiplier=run["xy_rotation_multiplier"])
                    output.write(json.dumps({"window_id": w["window_id"], **record}, separators=(",", ":"), allow_nan=False) + "\n")
                    exported += 1
                pending = remaining
                cache = {k: v for k, v in cache.items() if k >= n - 50}
                if cursor == len(selected) and not pending:
                    break
        if exported != len(selected):
            raise ValueError("Not all selected windows were exported")
        temporary.replace(path)
        if progress:
            progress(gid, exported)
    report = {"version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "source_commit": audit["source_commit"], "provisional": True,
              "assignments": assignments, "leakage_check": leakage,
              "rules": {"shape": [51, 11, 2], "fps": 25, "units": "feet", "canonical_attack": "negative x",
                        "slots": "five offense IDs sorted, five defense IDs sorted, ball",
                        "halfcourt": "all ten players strictly x<0 throughout; ball complete but unrestricted",
                        "quality": "detected and extrapolated accepted; no interpolation",
                        "movement_stride": 51, "role_source": "provider possession metadata",
                        "scaling": "none fitted; geometry rotation only",
                        "overlap": "movement grid disjoint; event windows may overlap within a game only"},
              "games": [{"game_id": g["game_id"], "home": g["home"], "away": g["away"]} for g in games],
              "counts": {p: dict(Counter(w["kind"] for w in windows if w["partition"] == p)) for p in PARTITIONS},
              "windows": windows}
    (destination / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    config = {"provisional": True, "assignments": assignments, "rules": report["rules"]}
    (root / "configs/data_preparation.json").write_text(json.dumps(config, indent=2) + "\n")
    summary = {k: v for k, v in report.items() if k != "windows"}
    (root / "outputs/data_inspection/preparation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return report


def load_viewer_window(root, manifest, window):
    """Reconstruct the viewer from the actual exported numerical sample."""
    path = Path(root) / "data/processed/two_second_v1" / f"{window['game_id']}.jsonl.gz"
    with gzip.open(path, "rt") as stream:
        record = next(r for r in map(json.loads, stream) if r["window_id"] == window["window_id"])
    frames = []
    for t, xy in enumerate(record["xy"]):
        objects = [{"xyz": [*point, record["z"][t][i]], "speed": record["speed"][t][i],
                    "isDetected": record["detected"][t][i],
                    **({"playerId": record["player_ids"][i], "jersey": record["jerseys"][i]} if i < 10 else {})}
                   for i, point in enumerate(xy)]
        frames.append({"frameIdx": window["start_frame"] + t, "period": window["period"],
                       "gameClock": record["game_clocks"][t], "homePlayers": objects[:5],
                       "awayPlayers": objects[5:10], "ball": objects[10]})
    game = next(g for g in manifest["games"] if g["game_id"] == window["game_id"])
    event_frame = window["start_frame"] + 25 if "event_id" in window else None
    events = ([{"frame": event_frame, "family": window["kind"], "id": window["event_id"],
                "combined": window["combined"]}] if event_frame is not None else [])
    return {"game": window["game_id"], "home": game["home"], "away": game["away"],
            "prepared": True, "partition": window["partition"], "frames": frames, "events": events,
            "eventFrame": event_frame, "eventFamily": window["kind"] if events else None}
