# Two-second complete half-court inventory

Measured 10 October 2026. Source commit: `4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66`.

## Rules

- 51 snapshots spanning exactly two seconds at 25 fps.
- Five unique player IDs per team and finite xyz for all ten players and ball at every snapshot.
- Detected and extrapolated coordinates accepted; no interpolation, smoothing or positional-error threshold.
- Consecutive frame indices; one period, possession and stable home/away player sets.
- All ten players strictly inside the offensive half at every snapshot. Ball location is not subject to this half-court condition.
- Possession intervals use inclusive source endpoints. Frames assigned to more than one possession are excluded.
- `leftHoop=true`: attack toward negative raw x; `false`: positive raw x. For canonical negative-x offense, multiply all player/ball x and y by +1 or -1, respectively. z and scalar speed are unchanged.
- No normalized tensors have been saved. The run manifest records the required rotation.

## Direction evidence

At shot start frames, 1,448 of 1,455 checkable shooter x positions agree with the possession basket side (99.5%). Every game has at least ten checkable shots for each side and exceeds 95% agreement on each side. Three near-midcourt shots and one missing/uncheckable shot are excluded from this direction check. This supports the convention; it is not an independent annotation-quality evaluation. Examples are retained in the JSON report.

## Measured inventory

| Measure | Count |
|---|---:|
| Source tracking frames | 1,472,932 |
| Complete frames before half-court/possession checks | 829,704 |
| Incomplete frames | 643,228 |
| Complete frames without a unique matching possession | 15,848 |
| Complete possession-assigned frames failing half-court rule | 272,054 |
| Qualifying frames before minimum-run-length rule | 541,802 |
| Qualifying runs at least 51 samples long | 2,021 |
| Samples covered by these runs | 538,435 |
| Movement windows with no shared snapshots (stride 51) | 9,575 |
| Movement windows stepped by one second (stride 25) | 18,480 |
| All possible consecutive starts (stride 1) | 437,385 |

Retained runs span 357.6 minutes, calculated as `(samples - 1) / 25` per run. Stride counts are anchored independently at each run's start. Stride 51 gives 2.04 seconds between starts and no shared snapshots; stride 50 would share the endpoint snapshot.

## Labeled candidates per game

| Game | Disjoint movement windows | Eligible picks | Eligible handoffs | Pick candidates without combined/cross-target center | Handoff candidates without combined/cross-target center |
|---|---:|---:|---:|---:|---:|
| 114086 | 1,086 | 121 | 44 | 114 | 37 |
| 114099 | 839 | 118 | 25 | 113 | 20 |
| 114169 | 1,309 | 145 | 36 | 141 | 32 |
| 114234 | 770 | 121 | 44 | 109 | 32 |
| 114243 | 940 | 123 | 51 | 114 | 43 |
| 178442 | 979 | 131 | 41 | 114 | 26 |
| 179612 | 1,011 | 108 | 46 | 105 | 43 |
| 184439 | 820 | 154 | 41 | 147 | 35 |
| 188630 | 844 | 122 | 34 | 112 | 24 |
| 191313 | 977 | 125 | 26 | 116 | 17 |
| **Total** | **9,575** | **1268** | **388** | **1185** | **309** |

Event windows use 25 frames before/after the center and must stay in the referenced possession. The candidate variant excludes a `handoffPick` flag or an opposite target-family center within this same window. It does not exclude every possible overlapping action, nearby same-class event, or event duration overlapping the window. Picks remain the provider's broad pick category. No final class policy or independent label verification is implied.

## Split preview and use

Whole-game 6/2/2 example, sorted by game ID; not optimized or frozen:

| Partition | Games | Disjoint movement windows | Pick candidates | Handoff candidates |
|---|---|---:|---:|---:|
| Training | 114086, 114099, 114169, 114234, 114243, 178442 | 5,923 | 705 | 190 |
| Validation | 179612, 184439 | 1,831 | 252 | 78 |
| Testing | 188630, 191313 | 1,821 | 228 | 41 |

Movement windows are candidates for trajectory exploration or training-only self-supervised learning. Future-motion prediction needs extra target frames after the input, so these counts are an upper bound for that task until its prediction horizon is specified. Event-centered windows are separate candidates for supervised classification, not additional unique data to add to the movement-window total.

Training learns weights, validation guides choices, and test games remain untouched by fitting/tuning. Keep all overlapping windows of a game in one partition. Teams/players can recur across games. Fit any learned scaling and trajectory-language alignment only on training games. Define other-window sampling, resolve combined/overlapping targets, and deduplicate near-identical event samples before freezing class counts or label budgets.

All 541,802 qualifying ball positions carry a false `isDetected` flag in this release. They are retained under the agreed policy; requiring detected ball positions would remove these windows. This flag does not itself establish position accuracy.

## Where to inspect / recompute

Marimo section 6 reads the saved inventory and offers an explicitly gated recompute button and interactive split preview. Reusable streaming logic: `src/data/window_audit.py`. Source and output paths are resolved by the notebook; no separate script is required. The JSON contains per-game counts, qualified-run manifests, event-window manifests and direction evidence.

Checked synthetic boundary cases: extrapolated positions accepted, wrong-half player rejected, missing ball rejected, substitution splits runs, exact 51-sample threshold and source-frame gaps. The complete-frame total agrees with the earlier structural audit. The notebook executed successfully.
