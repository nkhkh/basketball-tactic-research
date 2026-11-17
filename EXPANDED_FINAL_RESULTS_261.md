# Expanded final comparisons: 261 real events

220 picks and 41 handoffs from the same two Testing games. This user-requested extension was specified after earlier results were seen. No model was retrained or selected using these scores. Original178 and additional83 remain separately available in the CSVs.

Scores are mean ± sample SD over three classifier seeds, not new games or alignment replications. Every metric is recomputed from concatenated scene-level predictions; F1s are not averaged across panels.

## Joint mode — 140 Training labels

| Method | Macro-F1 | Pick F1 | Handoff F1 | Accuracy | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Correct-pair Qwen | 70.47 ± 1.24 | 89.31 ± 1.02 | 51.63 ± 1.60 | 82.50 ± 1.45 | 73.08 ± 0.92 |
| NETS-style | 64.22 ± 2.17 | 88.31 ± 1.70 | 40.13 ± 2.75 | 80.46 ± 2.51 | 64.60 ± 1.44 |
| A: ordered no-Qwen | 62.70 ± 5.31 | 85.02 ± 3.83 | 40.38 ± 6.92 | 76.12 ± 5.44 | 65.66 ± 4.17 |
| B: group-shuffled QA | 69.21 ± 5.07 | 90.84 ± 1.54 | 47.59 ± 8.93 | 84.42 ± 2.55 | 68.60 ± 5.70 |
| Unaligned Qwen | 63.84 ± 3.44 | 86.89 ± 3.86 | 40.80 ± 3.76 | 78.67 ± 5.31 | 65.52 ± 2.44 |
| B2: all-stage mismatched QA | 67.44 ± 6.08 | 91.29 ± 0.77 | 43.58 ± 11.42 | 84.93 ± 1.55 | 65.92 ± 6.37 |

## Joint mode — 565 Training labels

| Method | Macro-F1 | Pick F1 | Handoff F1 | Accuracy | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Correct-pair Qwen | 78.69 ± 3.41 | 91.62 ± 2.64 | 65.76 ± 4.18 | 86.59 ± 3.69 | 84.11 ± 0.44 |
| NETS-style | 72.41 ± 2.50 | 89.89 ± 2.13 | 54.93 ± 2.97 | 83.52 ± 2.99 | 75.34 ± 1.11 |
| A: ordered no-Qwen | 73.25 ± 3.44 | 89.30 ± 1.85 | 57.19 ± 5.04 | 82.89 ± 2.77 | 78.60 ± 3.10 |
| B: group-shuffled QA | 77.43 ± 3.05 | 91.41 ± 3.20 | 63.44 ± 2.95 | 86.21 ± 4.32 | 81.57 ± 2.95 |
| Unaligned Qwen | 74.82 ± 5.45 | 89.67 ± 3.92 | 59.96 ± 6.99 | 83.65 ± 5.50 | 80.38 ± 2.36 |
| B2: all-stage mismatched QA | 82.52 ± 1.80 | 94.64 ± 0.85 | 70.39 ± 2.77 | 90.93 ± 1.35 | 81.72 ± 0.85 |

## Frozen mode — 140 Training labels

| Method | Macro-F1 | Pick F1 | Handoff F1 | Accuracy | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Correct-pair Qwen | 62.23 ± 3.01 | 80.83 ± 1.17 | 43.64 ± 4.95 | 71.39 ± 1.89 | 71.12 ± 5.01 |
| B2: all-stage mismatched QA | 58.92 ± 0.89 | 78.94 ± 1.76 | 38.90 ± 0.45 | 68.71 ± 1.97 | 66.56 ± 0.69 |

## Frozen mode — 565 Training labels

| Method | Macro-F1 | Pick F1 | Handoff F1 | Accuracy | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Correct-pair Qwen | 72.42 ± 2.09 | 86.94 ± 1.60 | 57.90 ± 2.70 | 80.08 ± 2.13 | 82.89 ± 1.79 |
| B2: all-stage mismatched QA | 70.85 ± 5.29 | 87.12 ± 3.19 | 54.57 ± 7.38 | 79.95 ± 4.60 | 78.18 ± 4.71 |

## Reporting limits

- Additional events come from already represented possessions; temporal overlap is excluded, but possession/game dependence remains.
- Larger event count does not guarantee higher scores, independence, significance or generalization to new games.
- Original historical primary results and all scientific artifacts remain unchanged. This expanded report supplements rather than retroactively replaces the original protocols.
- Head-only and joint results are different evaluations. Correct activity labels were used for both correct-QA and B2 activity training.
- Historical C mirror/noise results still concern original178; no transformed additional83 inference is part of this extension.
- Full class precision/recall/F1, per-seed and per-game results, both component panels and paired differences are saved beside summary.json.
