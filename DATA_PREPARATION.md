# Prepared two-second basketball data

Implemented with Nadim's authorization on 11 October 2026. The methodology and
saved split remain revisable. No model has been trained.

## What changed

Marimo section 7 materializes the valid windows identified by the saved audit.
Section 8 browses only those exported samples. Section 5 still shows raw data,
including invalid windows, for comparison. No importer needs to run again.

The preparation function lives in `src/data/preparation.py`. It is reusable code
called by the notebook, not another script the user needs to run separately.

## Rules applied

- 51 consecutive snapshots at 25 fps: 50 intervals spanning exactly two seconds.
- Five unique players per team, stable identities throughout, finite xyz for all
  ten players and the ball at every snapshot.
- One unambiguous provider possession and one period throughout the window.
- All ten players in the offensive half at every snapshot. Nadim explicitly
  confirmed that the ball must be complete but may cross midcourt.
- Detected and extrapolated positions accepted; no invented coordinates,
  interpolation, smoothing or coordinate-error threshold.
- Canonical attack points left, toward negative x. A possession attacking positive
  raw x is rotated 180 degrees: multiply both x and y of every player and the ball
  by -1. Otherwise retain x/y. Height and scalar speed stay unchanged.

This is geometric normalization using possession metadata, not statistical
standardization. No scaling statistics are fitted. If added later, learn them
from training games only. Source files remain untouched.

Direction comes from the previously checked `leftHoop` possession flag. The saved
audit's shot-based check supported both directions in all games. Offense/defense
also comes from provider possession metadata; this is an explicit input assumption,
not inferred from the ten trajectories. Experiments must disclose that assumption.

## What one saved sample contains

`xy` has shape `[51, 11, 2]`: time, object, coordinate. Slots 0–4 are sorted
attacker IDs, slots 5–9 sorted defender IDs, slot 10 the ball. Sorting stabilizes
identities within a window; it does not assign basketball positions or establish
the same individual identity across different windows.

Height, speed, detection flags, jerseys and clocks are stored separately for the
viewer. The proposed model input is only `xy`. The manifest stores source frame
range, period, possession, rotation and partition. Event-centered candidates also
retain event ID, family, combined flag and opposite-target-center flag outside
the numerical sample. These must not enter predictive features or label-free
movement descriptions. Event metadata is not rotated or combined with tracking
location fields.

Files under `data/processed/two_second_v1/`:

- `manifest.json`: exact windows and provisional whole-game assignments.
- `<game_id>.jsonl.gz`: one compressed record per window, keyed by `window_id`.

The viewer reconstructs positions from these exported records, rather than
independently transforming raw positions. Prepared files are excluded from Git.
The versioned configuration is `configs/data_preparation.json`; the compact
measured report is `outputs/data_inspection/preparation_summary.json`.

## Counts and overlap

| Saved partition | Games | Movement | Pick candidates | Handoff candidates |
|---|---|---:|---:|---:|
| Training | 114086, 114099, 114169, 114234, 114243, 178442 | 5,923 | 759 | 241 |
| Validation | 179612, 184439 | 1,831 | 262 | 87 |
| Testing | 188630, 191313 | 1,821 | 247 | 60 |
| Total | 10 | 9,575 | 1,268 | 388 |

These columns are separate collections. Their sum is 11,231 exported records,
not 11,231 independent movements. Movement windows use stride 51 and share no
snapshots. Event-centered windows can overlap each other and the movement grid.
Overlaps remain entirely within the same partition because each whole game has
one assignment. Do not split these records randomly later.

Every window's assignment was validated against its source game: zero shared
games, source frames, possessions or event IDs across partitions (source identities
are keyed by game). Teams or players may recur across games; this is held-out-game
evaluation, not necessarily held-out-team evaluation.

All eligible event-centered candidates are retained for inspection, including
combined events. The earlier stricter 1,185 pick / 309 handoff candidate counts
exclude combined flags and opposite target centers; final labeling still needs an
explicit policy. No unannotated window is labeled “other.” Repeated same-class
events can yield correlated windows even after the stricter filter.

## Working through the notebook

1. Run the notebook and open sections 7 and 8. The existing prepared files load
   automatically; no all-game processing runs on ordinary viewer changes.
2. Select a prepared game, movement/pick/handoff collection, then a valid frame
   range. Use the embedded slider or Play to inspect all 51 snapshots.
3. Blue is offense and red is defense. All player x coordinates are negative.
   Hollow markers remain accepted extrapolated positions.
4. Section 6 can preview alternative game assignments. Section 7's explicit
   **Prepare / rebuild** button saves those assignments and regenerates files.
   Changing the preview alone does not alter the saved partition.

The current 6/2/2 allocation follows sorted game IDs and is provisional, not a
searched or optimized split. Freeze it before evaluating models. Pretraining,
language alignment, label budgets and any fitted preprocessing must use training
games only. Future movement prediction requires extra target frames; the saved
51-frame histories are not yet history/target training pairs.

## Verification

Executed the complete notebook successfully and checked all 11,231 exported
records for shape, finite x/y, ten stable unique IDs, player halfcourt validity,
both rotation cases, complete coverage of the manifest, and partition consistency.
Checked movement frame ranges for disjointness. Synthetic checks verified rotation
preserves distances, ball z/scalar speed, and unrestricted ball-half behavior;
missing ball coordinates and inconsistent partition assignments were rejected.

Browser verification also covered movement-to-pick collection changes, a held-out
test-game handoff selection, both +1 and -1 rotation displays, and playback/slider
reaching the final snapshot at exactly 2.00 seconds.
