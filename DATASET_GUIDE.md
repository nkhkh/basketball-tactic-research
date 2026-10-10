# Importing and understanding the basketball dataset

Source: https://github.com/SkillCorner/opendata-basketball

Import completed on 10 October 2026: 64 verified source files, approximately 396.4 MB, covering all ten games and supporting documentation. Source commit: `4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66`. The raw event records total 1,520 picks and 417 handoffs before exclusions or overlap handling.

## What import means

We first download the source files into the project. Python can then read them, and we can extract short movement sequences for inspection and, later, model training. Importing does not train a model or commit us to a methodology.

The importer in `scripts/import_dataset.py` downloads the public release's data, documentation, and license at one repository commit. It retrieves the actual Git LFS tracking files without requiring a Git LFS installation, verifies their sizes and SHA-256 checksums, and writes `data/raw/skillcorner/IMPORT_MANIFEST.json` after the whole import succeeds. Other downloaded source files are checked against their Git blob hashes. Interrupted transfers remain `.part` files and are not treated as completed data.

Raw source files live in `data/raw/skillcorner/` and are excluded from this project's Git history. Downloaded upstream documentation is preserved beside the data. Derived inspection outputs live in `outputs/data_inspection/`.

## Three files per game

| File | What it contains | Why we need it |
| --- | --- | --- |
| `GAME_game_data.json` | Game, teams, and player rosters | Identify the participants |
| `GAME_dynamic_events.json` | Lists of picks, handoffs, passes, and other events | Locate and compare activities |
| `GAME_tracking_data.jsonl.gz` | Player and ball positions frame by frame | Learn and visualize movement |

`GAME` means the numeric game ID, such as `114099`.

JSON is structured data with named fields. JSON Lines stores one JSON object per line, here one tracking frame. The `.gz` suffix means the file is compressed. Python can read it directly, so we do not need to expand every game onto disk or load all frames into memory.

## Reading coordinates in Python

```python
import gzip
import json
from pathlib import Path

# Run from the project folder.
folder = Path("data/raw/skillcorner/data/matches/114099")
events = json.loads((folder / "114099_dynamic_events.json").read_text())

with gzip.open(folder / "114099_tracking_data.jsonl.gz", "rt") as stream:
    for line in stream:
        frame = json.loads(line)
        # Some frames have no tracked objects during dead time.
        if frame["homePlayers"] and frame["ball"].get("xyz"):
            player = frame["homePlayers"][0]
            print(frame["frameIdx"], player["playerId"], player["xyz"])
            break
```

The tracking dictionary specifies 25 frames per second and coordinates in feet, centered on the court. A player's `xyz` is its position, and `playerId` connects it to the roster. Preserve identities over time instead of assuming array positions always represent the same player.

## Connecting a tactic to movement

An event record contains a `frame`. Tracking records contain `frameIdx`. For a first exploratory example, choose a pick or handoff, find its matching tracking frame, and take a few seconds around it. For example, 125 consecutive frames span approximately five seconds at 25 fps.

The result is a small sequence showing the players and ball before, during, and after an annotated event. We can plot that sequence on a court and explain the positions and movement before choosing an encoding method. The exact window duration remains an experimental choice.

Keep event annotations separate from the trajectory features passed to the model. They can locate examples and provide reference labels, while the movement sequence supplies the input.

## Reusable commands

With a normal Python 3 installation, from this project folder:

```bash
python3 scripts/import_dataset.py
python3 scripts/inspect_game.py --game 114099
```

The importer resolves the current upstream commit when run, so rerunning in the future may retrieve a newer version. Preserve the import manifest associated with each experiment. It skips existing verified LFS files when the current upstream versions match.

The inspector streams one complete tracking file, counts its frames and event families, checks the first pick's frame reference, and saves an example window and a JSON report. Frame completeness is only an initial structural check, not proof of accurate tracking or tactical labels.

## Next learning step

All ten games have subsequently passed a full structural read and event-reference audit. Every pick/handoff center exists in tracking with complete coordinates and named participants present. A five-second completeness check retained 1,496 pick windows and 407 handoff windows with a stable ten-player identity set. These are exploratory structural counts, before overlap handling or final class mapping. See `outputs/data_inspection/DATASET_AUDIT.md` and `dataset_audit.json` in that folder. Run `python3 scripts/audit_dataset.py` to repeat the check.

The first inspected game, `114099` (Basquet Girona vs San Pablo Burgos), contains 147,892 tracking frames, with 75,655 frames containing five players per team and ball coordinates. Its event file contains 139 picks and 26 handoffs. These are observed raw record counts, not a finalized training set. The first pick's event frame matches a tracking frame, and a 125-frame example window has been saved in `outputs/data_inspection/114099_example_pick_window.json`. The full initial report is `outputs/data_inspection/114099_inspection.json`.

Open the inspection report, examine one tracking frame and its corresponding event, and visualize the saved window. This will give us a concrete explanation of what the proposed models would receive. The research idea and methodology remain open to revision.
