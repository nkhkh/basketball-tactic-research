"""Count complete half-court windows without constructing training tensors.

Detected and extrapolated positions are both accepted. Source data is untouched.
Every retained run stays within one unambiguous possession, period and lineup.
"""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path

WINDOW_SAMPLES = 51  # 50 intervals / 25 fps = exactly 2 seconds.


def finite_xyz(obj):
    xyz = obj.get("xyz")
    return (isinstance(xyz, list) and len(xyz) == 3
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in xyz))


def window_count(length, stride):
    """Count sample windows anchored at the beginning of a qualifying run."""
    return max(0, (length - WINDOW_SAMPLES) // stride + 1)


def rotation_for_possession(possession):
    """Canonical offense attacks negative x. Rotate all x/y by this multiplier."""
    return 1 if possession["leftHoop"] else -1


def audit_game(folder):
    game = folder.name
    info = json.loads((folder / f"{game}_game_data.json").read_text())
    events = json.loads((folder / f"{game}_dynamic_events.json").read_text())
    possessions = sorted(events["possessions"], key=lambda p: p["startFrame"])
    possession_by_id = {p["id"]: p for p in possessions}
    shots_by_frame = defaultdict(list)
    for shot in events["shots"]:
        shots_by_frame[shot["startFrame"]].append(shot)
    counts, direction = Counter(), Counter()
    evidence, runs, active = [], [], []
    next_possession = 0
    current, last = None, None

    def close_run():
        nonlocal current
        if current is not None:
            current["samples"] = current["end_frame"] - current["start_frame"] + 1
            runs.append(current)
            current = None

    with gzip.open(folder / f"{game}_tracking_data.jsonl.gz", "rt") as stream:
        for line in stream:
            frame = json.loads(line)
            number = frame["frameIdx"]
            counts["total_frames"] += 1
            if last is not None and number <= last:
                raise ValueError(f"Non-increasing frame index in game {game}: {number}")
            while next_possession < len(possessions) and possessions[next_possession]["startFrame"] <= number:
                active.append(possessions[next_possession])
                next_possession += 1
            active = [p for p in active if p["endFrame"] >= number]
            matching = [p for p in active if p["period"] == frame["period"]]
            home, away = frame.get("homePlayers", []), frame.get("awayPlayers", [])
            players = home + away
            ids = tuple(sorted(p["playerId"] for p in players))
            home_ids = tuple(sorted(p["playerId"] for p in home))
            away_ids = tuple(sorted(p["playerId"] for p in away))
            complete = (len(home) == len(away) == 5 and len(set(ids)) == 10
                        and all(finite_xyz(p) for p in players) and finite_xyz(frame.get("ball", {})))
            counts["complete_frames"] += int(complete)

            # Check basket direction independently of tactic labels using shooter positions.
            for shot in shots_by_frame.get(number, []):
                pos = possession_by_id.get(shot.get("possessionId"))
                shooter = next((p for p in players if p["playerId"] == shot["shooterId"]), None)
                if not pos or not isinstance(pos.get("leftHoop"), bool) or not shooter or not finite_xyz(shooter):
                    direction["uncheckable_shots"] += 1
                    continue
                x = shooter["xyz"][0]
                if abs(x) <= 1:  # Midcourt heaves cannot establish basket side.
                    direction["near_midcourt_shots"] += 1
                    continue
                side = "left" if pos["leftHoop"] else "right"
                agrees = x < 0 if pos["leftHoop"] else x > 0
                direction[f"{side}_checked"] += 1
                direction[f"{side}_agrees"] += int(agrees)
                if len(evidence) < 4 or not agrees:
                    evidence.append({"shot_id": shot["id"], "frame": number,
                                     "leftHoop": pos["leftHoop"], "shooter_raw_x": x,
                                     "agrees_with_basket_side": agrees})

            reason, pos = None, matching[0] if len(matching) == 1 else None
            if not complete:
                reason = "incomplete_positions"
            elif len(matching) != 1:
                reason = "no_unique_possession"
            elif not isinstance(pos.get("leftHoop"), bool) or {pos["offTeamId"], pos["defTeamId"]} != {info["homeTeam"]["teamId"], info["awayTeam"]["teamId"]}:
                reason = "unknown_offense_or_direction"
            elif not all(rotation_for_possession(pos) * p["xyz"][0] < 0 for p in players):
                reason = "not_all_ten_in_offensive_half"
            if reason:
                counts[reason] += 1
                close_run()
                last = number
                continue

            counts["qualifying_frames"] += 1
            counts["qualifying_extrapolated_player_positions"] += sum(not bool(p.get("isDetected")) for p in players)
            counts["qualifying_extrapolated_ball_positions"] += int(not bool(frame["ball"].get("isDetected")))
            key = (frame["period"], pos["id"], home_ids, away_ids)
            if current is None or key != current["key"] or number != last + 1:
                close_run()
                current = {"key": key, "start_frame": number, "end_frame": number,
                           "period": frame["period"], "possession_id": pos["id"],
                           "off_team_id": pos["offTeamId"], "def_team_id": pos["defTeamId"],
                           "home_player_ids": list(home_ids), "away_player_ids": list(away_ids),
                           "xy_rotation_multiplier": rotation_for_possession(pos)}
            current["end_frame"] = number
            last = number
    close_run()
    for run in runs:
        del run["key"]
    usable = [r for r in runs if r["samples"] >= WINDOW_SAMPLES]
    starts = [r["start_frame"] for r in usable]
    checks = {}
    labeled_windows = []
    for family, other in [("picks", "handoffs"), ("handoffs", "picks")]:
        other_frames = sorted(e["frame"] for e in events[other])
        result = Counter(raw_events=len(events[family]))
        for event in events[family]:
            start, end = event["frame"] - 25, event["frame"] + 25
            index = bisect_right(starts, start) - 1
            run = usable[index] if index >= 0 else None
            valid = (run is not None and end <= run["end_frame"]
                     and run["period"] == event["period"]
                     and run["possession_id"] == event["possessionId"])
            if not valid:
                continue
            result["eligible_event_centered_windows"] += 1
            combined = bool(event.get("handoffPick"))
            collision = bisect_right(other_frames, end) > bisect_left(other_frames, start)
            result["combined_flag_windows"] += int(combined)
            result["other_target_center_in_window"] += int(collision)
            result["without_combined_flag_or_other_target_center"] += int(not combined and not collision)
            labeled_windows.append({"family": family, "event_id": event["id"],
                                   "start_frame": start, "end_frame": end,
                                   "possession_id": run["possession_id"], "period": run["period"],
                                   "combined": combined, "other_target_center_in_window": collision})
        checks[family] = dict(result)
        for key in ["eligible_event_centered_windows", "combined_flag_windows", "other_target_center_in_window", "without_combined_flag_or_other_target_center"]:
            checks[family].setdefault(key, 0)
    verified = all(direction[f"{side}_checked"] >= 10 and
                   direction[f"{side}_agrees"] / direction[f"{side}_checked"] >= .95
                   for side in ("left", "right"))
    return {"game_id": game, "home": info["homeTeam"]["teamName"], "away": info["awayTeam"]["teamName"],
            "frame_counts": dict(counts), "direction_checks": dict(direction),
            "direction_supported_by_shots": verified, "direction_examples": evidence[:12],
            "usable_runs": len(usable), "covered_samples": sum(r["samples"] for r in usable),
            "covered_seconds": sum((r["samples"] - 1) / 25 for r in usable),
            "windows_stride_1": sum(window_count(r["samples"], 1) for r in usable),
            "windows_stride_25": sum(window_count(r["samples"], 25) for r in usable),
            "windows_disjoint_samples_stride_51": sum(window_count(r["samples"], 51) for r in usable),
            "target_events": checks, "run_manifest": usable, "labeled_window_manifest": labeled_windows}


def audit_dataset(dataset_root, output_path, progress=None):
    dataset_root, output_path = Path(dataset_root), Path(output_path)
    manifest = json.loads((dataset_root / "IMPORT_MANIFEST.json").read_text())
    games = []
    for folder in sorted((dataset_root / "data/matches").iterdir()):
        if folder.is_dir():
            game = audit_game(folder)
            games.append(game)
            if progress:
                progress(game)
    totals = {k: sum(g[k] for g in games) for k in ["usable_runs", "covered_samples", "covered_seconds", "windows_stride_1", "windows_stride_25", "windows_disjoint_samples_stride_51"]}
    totals["frame_counts"] = dict(sum((Counter(g["frame_counts"]) for g in games), Counter()))
    totals["target_events"] = {family: dict(sum((Counter(g["target_events"][family]) for g in games), Counter())) for family in ("picks", "handoffs")}
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "source_commit": manifest["commit"],
              "rules": {"fps": 25, "samples": 51, "span_seconds": 2,
                        "complete": "five unique IDs per team, ten unique IDs overall, finite xyz for players and ball at every frame",
                        "quality": "detected and extrapolated accepted; no interpolation or error threshold",
                        "continuity": "consecutive frames, same period, same home/away IDs and one unique possession",
                        "halfcourt": "all ten players strictly in offensive half at every frame; ball need not be in that half",
                        "orientation": "leftHoop=true means negative raw x; false means positive raw x; canonical offense attacks negative x",
                        "possession_endpoints": "inclusive source intervals; multiply assigned boundary frames excluded",
                        "direction_validation": "at least ten checkable shots per direction per game, >=95% shooter-x sign agreement",
                        "sampling": "stride 1/25/51 counts independently anchored at each usable run's start"},
              "direction_supported_all_games": all(g["direction_supported_by_shots"] for g in games),
              "totals": totals, "games": games,
              "interpretation": "Candidate counts, not independent labeled samples or label-accuracy evidence. No final class mapping/split; other is not assigned. Overlapping samples must remain in one game partition. No tensors or training."}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    return report
