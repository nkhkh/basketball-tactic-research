"""Read one imported game without loading its whole tracking file into RAM."""
import argparse
import gzip
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="114099")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    folder = root / "data/raw/skillcorner/data/matches" / args.game
    metadata = json.loads((folder / f"{args.game}_game_data.json").read_text())
    events = json.loads((folder / f"{args.game}_dynamic_events.json").read_text())
    first_pick = events["picks"][0] if events.get("picks") else None
    center = first_pick["frame"] if first_pick else None
    window = []
    frames = complete = 0
    first_complete = None
    event_frame = None
    with gzip.open(folder / f"{args.game}_tracking_data.jsonl.gz", "rt") as stream:
        for line in stream:
            frame = json.loads(line)
            frames += 1
            eligible = (len(frame.get("homePlayers", [])) == 5
                        and len(frame.get("awayPlayers", [])) == 5
                        and bool(frame.get("ball", {}).get("xyz")))
            if eligible:
                complete += 1
                if first_complete is None:
                    first_complete = frame
            if center is not None and center - 62 <= frame["frameIdx"] <= center + 62:
                window.append(frame)
            if frame["frameIdx"] == center:
                event_frame = frame
    report = {"game_id": metadata["gameId"], "home_team": metadata["homeTeam"],
              "away_team": metadata["awayTeam"], "total_frames": frames,
              "frames_with_5_home_5_away_and_ball": complete,
              "event_counts": {key: len(value) for key, value in events.items()},
              "combined_pick_records": sum(bool(e.get("handoffPick")) for e in events.get("picks", [])),
              "first_complete_frame": first_complete,
              "first_pick": first_pick, "tracking_at_first_pick": event_frame,
              "example_window_frames": len(window)}
    output = root / "outputs/data_inspection"
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{args.game}_inspection.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / f"{args.game}_example_pick_window.json").write_text(json.dumps(window) + "\n")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("first_complete_frame", "first_pick", "tracking_at_first_pick", "home_team", "away_team")}, indent=2))
    print(f"Event-to-tracking frame match: {event_frame is not None}")
    print(f"Saved inspection and example window in {output}")


if __name__ == "__main__":
    main()
