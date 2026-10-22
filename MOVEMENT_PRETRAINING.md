# First movement-learning notebook

Created with Nadim's authorization on 11 October 2026. Start the editable notebook:

```bash
.venv/bin/marimo edit notebooks/movement_pretraining.py
```

`notebooks/research.py` remains the exploration notebook. This new notebook
prepares and teaches the history/future pairs before model implementation.

## Paper choices

NETS v1 sections 3.1 and 4.1 use x/y histories of eleven objects, downsampling
25-fps tracking by three, L=10 positions, and H=10/20/40 future velocity steps.
Our first-trial default is H=10; all three horizons are saved for inspection.
Possessions shorter than 3 seconds are excluded, as in NETS. We use a 30-raw-frame
history stride (ten downsampled slots), without shared history samples.

Ten positions have nine gaps: the first-to-last input span is 1.08 seconds, although
NETS calls the segment 1.2 seconds. The next input starts 1.2 seconds later. With
first input at relative time zero:

| Part | Raw offsets | Sample times |
|---|---|---|
| Input | 0, 3, …, 27 | 0, 0.12, …, 1.08 s |
| H=10 future | 30, 33, …, 57 | 1.20, 1.32, …, 2.28 s |
| H=20 final target | 87 | 3.48 s |
| H=40 final target | 147 | 5.88 s |

Thus the forecast horizon after the last input is 1.2/2.4/4.8 seconds. Pair raw
intervals contain 58/88/148 snapshots, including unsampled frames that are checked.

## SkillCorner adaptations

The source is the previously imported basketball release at commit
`4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66`. Source dictionary:
`data/raw/skillcorner/docs/data_dictionary/tracking_data.md`.

We reuse the saved halfcourt run audit, not the old 51-snapshot exported windows:
those two-second windows cannot cover the longest prediction targets. Every pair
is contained in one audit run and provider possession. Provider possession
endpoint spans `(endFrame-startFrame)/25` must be at least 3 seconds. We do not
require each individual valid run to last 3 seconds.

The audit supplies valid runs of at least 51 frames; even our shortest pair needs
58 frames, so this existing run-length cutoff loses no eligible pair. All raw
frames in each history+future interval are rechecked for finite xyz, five players
per team, stable identities, one period, and all ten in the attacking half. Same
possession is guaranteed by containing the entire interval in its audited run.
The ball must be complete but can cross midcourt. Detected and extrapolated
coordinates are accepted, with detection flags retained for inspection.

All objects are rotated together so the attack points toward negative x. Height
and scalar speed are not model features. Sorted offense IDs occupy slots 0–4,
sorted defense IDs 5–9, ball slot 10. Metadata supplies roles and orientation;
this is an input assumption to disclose, not a learned possession detector.

This is a NETS-style adaptation: ten ACB games instead of 632 NBA games, provider
possession boundaries instead of shot-clock reset segmentation, additional raw
continuity/lineup checks, and a downsampling phase anchored separately at each
valid run start. No full reproduction is claimed.

## Numerical contract

Each sample stores:

- `input_xy`: [10,11,2] positions in feet, the proposed model input.
- `target_velocity`: [H,11,2] future vx/vy in feet/second, the learning answer.
- `future_xy`: [H,11,2] actual future positions, for inspection/evaluation only.
- Stable player IDs, jersey numbers, role names, sampled detection flags and
  extrapolated-position counts, kept separate from numerical position features.

First target: `(first_future_xy - last_input_xy) / 0.12`.
Later targets: `(current_future_xy - previous_future_xy) / 0.12`.
Targets represent interval-average velocity vectors from successive sampled
positions, not the provider's scalar speed or instantaneous analytic derivatives.
Integrating targets from the final history position reconstructs the future path.
Tracking noise can affect velocities; no smoothing, clipping or fitted scaling is
applied. Tactic event centers/classes/participants are not used for sampling or
model inputs. Possession records are used for structural selection and roles.

## Measured inventory

| H | Future horizon | Training | Validation | Testing | Total |
|---|---|---:|---:|---:|---:|
| 10 | 1.2 s | 9,324 | 2,879 | 2,881 | 15,084 |
| 20 | 2.4 s | 8,106 | 2,486 | 2,499 | 13,091 |
| 40 | 4.8 s | 5,912 | 1,798 | 1,812 | 9,522 |

Of 17,106 complete-history starts in audited runs, three are excluded by the
under-3-second possession rule for each horizon. Another 2,019/4,012/7,581 starts
lack enough valid future for H=10/20/40. These account for all candidates. Frames
already rejected by the earlier audit are not recounted in this table.

The three horizon collections reuse movements. Their 37,697 saved records are
not independent or additive distinct movements. Histories are disjoint within
each horizon, but futures can overlap another history and, for longer horizons,
other futures. Entire source games stay in one saved partition, covering both
inputs AND targets. No cross-partition source intervals can overlap. Do not
randomly split sample records later. Teams/players can recur across games.

The existing provisional split configuration is reused: first six sorted games
Training, next two Validation, last two Testing. Freeze the evaluation protocol
before model comparisons. Model fitting, language alignment and any future
statistical scaling must use Training data only.

## Files and notebook cells

`src/data/movement_pairs.py` contains reusable preparation and loading functions,
called from marimo. It is not a separate script the user needs to run.

`data/processed/nets_movement_v1/manifest.json` indexes every exact raw source
interval and partition; `<game>.h<H>.jsonl.gz` stores its numerical records.
This folder is ignored by Git. The versioned configuration is
`configs/movement_pretraining.json`; the compact measured report is
`outputs/data_inspection/movement_pair_summary.json`.

Notebook sections explain the paper, provide an explicitly gated rebuild,
show saved counts/exclusions, select one example, plot past versus true future,
show an object/time table, and calculate its first velocity target. They check
reconstruction and make input/target separation explicit. Audit and split hashes
are checked before using cached exports; changing either requires a rebuild.

PyTorch 2.14.1 is now installed. A gated cell converts the selected example to
float32 tensors. A batch adds an initial axis: [B,10,11,2] inputs and
[B,H,11,2] targets. Sections 8–9 explain the new model and future training code;
the preview makes zero weight updates. Read PYTORCH_GUIDE.md. The first five-epoch movement run is complete; section 10 reads saved results.
No language alignment or final tactic-label policy has been completed. See FIRST_TRAINING.md.

## Verification

Five unit tests check the temporal sampling, future velocity indexing, rotation,
unrestricted ball-half behavior, sorted offense/defense slots, and rejection of
missing unsampled raw frames, lineup changes, gaps, period changes, wrong-half
positions and nonfinite coordinates. Run with:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

All 37,697 exported pairs were checked for manifest coverage, shape, finite
values, IDs, role slots, player halfcourt, timing, disjoint input histories and
saved partitions. All targets reconstruct future positions; maximum coordinate
roundoff was 7.11e-15 feet. The full marimo notebook executes successfully.

Browser verification covered switching H=10 to H=40, changing Training to
Validation and back, changing example index, selecting the ball, and updating
the plotted path, table, target shapes and numerical velocity calculation.
