"""Audit imported trajectory files and event references without model training."""
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/skillcorner"


def finite_xyz(obj):
    xyz = obj.get("xyz")
    return (isinstance(xyz, list) and len(xyz) == 3
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in xyz))


def audit_game(folder):
    game = folder.name
    metadata = json.loads((folder / f"{game}_game_data.json").read_text())
    events = json.loads((folder / f"{game}_dynamic_events.json").read_text())
    roster = {p["playerId"] for team in ("homeTeam", "awayTeam") for p in metadata[team]["players"]}
    index = {}
    records = []
    unknown = Counter()
    duplicate_frames = non_increasing = 0
    previous = None
    with gzip.open(folder / f"{game}_tracking_data.jsonl.gz", "rt") as stream:
        for line in stream:
            frame = json.loads(line)
            number = frame["frameIdx"]
            if number in index:
                duplicate_frames += 1
            if previous is not None and number <= previous:
                non_increasing += 1
            previous = number
            home, away = frame.get("homePlayers", []), frame.get("awayPlayers", [])
            players = home + away
            ids = tuple(sorted(p["playerId"] for p in players))
            unknown.update(p for p in ids if p not in roster)
            valid = (len(home) == 5 and len(away) == 5 and len(set(ids)) == 10
                     and all(finite_xyz(p) for p in players) and finite_xyz(frame.get("ball", {})))
            index[number] = len(records)
            records.append((number, frame["period"], valid, ids))
    results = {}
    issues = []
    participant_keys = {"picks": ("ballhandlerId", "screenerId"),
                        "handoffs": ("setterId", "receiverId")}
    for family, keys in participant_keys.items():
        counts = Counter(total=len(events[family]))
        for event in events[family]:
            center = index.get(event["frame"])
            if center is None:
                issues.append({"event": event["id"], "reason": "missing center frame"})
                continue
            counts["center_frame_exists"] += 1
            row = records[center]
            if row[1] == event["period"]:
                counts["center_period_matches"] += 1
            if row[2]:
                counts["complete_finite_center"] += 1
            if all(event.get(key) in row[3] for key in keys):
                counts["named_participants_present_at_center"] += 1
            window = records[max(0, center-62):center+63]
            consecutive = (len(window) == 125 and all(r[0] == event["frame"]-62+i for i,r in enumerate(window)))
            if consecutive:
                counts["has_125_consecutive_frames"] += 1
                same_period = all(r[1] == event["period"] for r in window)
                if same_period and all(r[2] for r in window):
                    counts["complete_finite_125_frame_window"] += 1
                    if all(r[3] == row[3] for r in window):
                        counts["complete_window_with_same_10_player_ids"] += 1
        results[family] = {key: counts[key] for key in (
            "total", "center_frame_exists", "center_period_matches", "complete_finite_center",
            "named_participants_present_at_center", "has_125_consecutive_frames",
            "complete_finite_125_frame_window", "complete_window_with_same_10_player_ids")}
    return {"game_id": int(game), "total_tracking_frames": len(records),
            "complete_finite_frames": sum(row[2] for row in records),
            "duplicate_frame_ids": duplicate_frames, "non_increasing_frame_ids": non_increasing,
            "player_ids_not_in_game_rosters": dict(unknown),
            "event_counts": {key: len(value) for key,value in events.items()},
            "target_event_checks": results, "missing_center_examples": issues[:10]}


def main():
    manifest = json.loads((DATA / "IMPORT_MANIFEST.json").read_text())
    verified = 0
    for entry in manifest["files"]:
        path = DATA / entry["path"]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024*1024), b""):
                digest.update(block)
        if path.stat().st_size != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
            raise RuntimeError(f"File verification failed: {path}")
        verified += 1
    games = []
    for folder in sorted((DATA / "data/matches").iterdir()):
        if folder.is_dir():
            result = audit_game(folder)
            games.append(result)
            print(f"Audited {folder.name}: {result['total_tracking_frames']} frames", flush=True)
    totals = {family: {key: sum(g["target_event_checks"][family][key] for g in games)
                       for key in games[0]["target_event_checks"][family]}
              for family in ("picks", "handoffs")}
    output = {"source_commit": manifest["commit"], "verified_source_files": verified,
              "game_count": len(games), "total_tracking_frames": sum(g["total_tracking_frames"] for g in games),
              "complete_finite_frames": sum(g["complete_finite_frames"] for g in games),
              "target_event_totals": totals, "games": games,
              "interpretation": "Structural checks only. Five-second windows are exploratory, may overlap or combine tactics, and are not finalized training samples. No independent label accuracy or model performance assessment."}
    destination = ROOT / "outputs/data_inspection/dataset_audit.json"
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k:v for k,v in output.items() if k != "games"},indent=2))


if __name__ == "__main__":
    main()
