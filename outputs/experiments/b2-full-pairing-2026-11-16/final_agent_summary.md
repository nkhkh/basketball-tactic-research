# B2 final independent agent review — 17 November 2026

Mixed results; no clear, consistent activity-F1 benefit from correct full-history pairing under this control.

B2 is complete: six QA stages (7,700 updates; 49,200 presentations), six frozen heads, six joint fits, twelve primary Testing records and three secondary records. The independent CPU audit is PASS. The runner already recorded the final results; this review verified the existing finalization hashes and did not regenerate audited results. All values below are percentages; differences are percentage points. Seed order is 42 / 7 / 123.

The prespecified main outcome is correct minus B2 macro-F1 at 565 labels in joint mode: **−4.94 pp**, with paired seed differences **−6.36 / +1.88 / −10.35 pp** (sample SD 6.23 pp). Correct mean macro-F1 is 80.28 ± 5.24 versus B2 85.23 ± 1.42. This outcome favors B2 on average, with one of three seeds favoring correct.

## What F1 says

F1 balances finding real events (recall) with avoiding false alarms (precision). At joint 565, correct pairing finds more handoffs: mean recall 86.96% versus 75.36%. But its handoff precision is 55.74% versus 73.89%; handoff F1 is consequently lower, 67.38% versus 74.34%. Across classifier repeats, correct averages 20/23 real handoffs found and 17 picks falsely called handoffs, versus B2 17.33/23 found and 6.33 false alarms. These are averages over repeated predictions on the same scenes, not additional independent events.

Correct pairing has higher balanced accuracy (87.99% versus 85.64%), while B2 has higher ordinary accuracy (93.26% versus 88.76%). Balanced accuracy averages class recalls; macro-F1 also reflects precision. A better balanced-accuracy score therefore does not establish better F1.

- Correct improves mean macro-F1 and both class F1 scores; macro-F1 wins two seeds and ties seed 123.
- Correct improves mean macro-F1 and handoff F1, but B2 wins seed 42 on both F1 scores. Pick F1 means are close and ordinary accuracy gains are small.
- Mean macro-F1 nearly equal (correct +0.54 pp), with correct winning two seeds but B2 winning seed 123 by 6.33 pp. Correct improves mean handoff F1 and recall; B2 improves mean pick F1 and ordinary accuracy.
- B2 has higher mean macro-F1 and handoff F1; correct wins only seed 7 on these F1 metrics. Correct has higher mean balanced accuracy and handoff recall, so metric rankings differ.
- Separately, B2 improves mean macro-F1 and handoff F1, but correct wins seed 42; correct has higher balanced accuracy and handoff recall in all three seeds. Same-game/possession evidence, never pooled with primary.
- Correct individual QA is substantially better. Group G1/G2 factual accuracy favors correct; strict temporal complete-answer accuracy is poor in both and slightly higher in B2, while temporal claim-F1 favors correct. QA ability is distinct from activity F1.

## All prespecified cells: mean ± sample SD and paired differences

Frozen means only the new head learned. Joint means the encoder, projector and head learned, with Qwen frozen. The modes are separate and are never averaged. SD is across three classifier runs, not across alignment runs or new games.

### primary: frozen, 140 labels

| Metric | Correct mean ± SD | B2 mean ± SD | Correct − B2 mean ± SD | Seed differences 42 / 7 / 123 |
|---|---:|---:|---:|---|
| Macro-F1 | 62.85 ± 2.49 | 59.43 ± 2.24 | 3.42 ± 4.60 | 8.65 / 1.62 / 0.00 |
| Pick F1 | 83.33 ± 0.64 | 81.04 ± 2.25 | 2.29 ± 2.28 | 4.56 / 2.31 / 0.00 |
| Handoff F1 | 42.36 ± 4.56 | 37.81 ± 2.54 | 4.55 ± 7.10 | 12.74 / 0.92 / 0.00 |
| Pick precision | 95.08 ± 2.06 | 93.79 ± 0.86 | 1.29 ± 2.70 | 4.39 / -0.52 / 0.00 |
| Pick recall | 74.19 ± 1.12 | 71.40 ± 3.55 | 2.80 ± 2.44 | 4.52 / 3.87 / 0.00 |
| Handoff precision | 29.72 ± 2.66 | 26.22 ± 2.27 | 3.50 ± 4.81 | 8.98 / 1.51 / 0.00 |
| Handoff recall | 73.91 ± 11.50 | 68.12 ± 5.02 | 5.80 ± 13.98 | 21.74 / -4.35 / 0.00 |
| Balanced accuracy | 74.05 ± 5.40 | 69.76 ± 2.39 | 4.30 ± 7.65 | 13.13 / -0.24 / 0.00 |
| Ordinary accuracy | 74.16 ± 1.12 | 70.97 ± 2.88 | 3.18 ± 3.39 | 6.74 / 2.81 / 0.00 |

### primary: frozen, 565 labels

| Metric | Correct mean ± SD | B2 mean ± SD | Correct − B2 mean ± SD | Seed differences 42 / 7 / 123 |
|---|---:|---:|---:|---|
| Macro-F1 | 71.57 ± 1.14 | 68.88 ± 6.28 | 2.69 ± 6.89 | -3.70 / 9.99 / 1.77 |
| Pick F1 | 87.85 ± 1.14 | 87.57 ± 3.83 | 0.27 ± 4.09 | -3.19 / 4.78 / -0.78 |
| Handoff F1 | 55.29 ± 1.29 | 50.19 ± 8.73 | 5.10 ± 9.73 | -4.22 / 15.20 / 4.32 |
| Pick precision | 98.42 ± 0.76 | 95.64 ± 1.12 | 2.78 ± 1.44 | 1.23 / 4.07 / 3.04 |
| Pick recall | 79.35 ± 2.23 | 80.86 ± 5.85 | -1.51 ± 5.99 | -6.45 / 5.16 / -3.23 |
| Handoff precision | 39.70 ± 1.64 | 37.91 ± 8.93 | 1.79 ± 9.47 | -7.37 / 11.55 / 1.20 |
| Handoff recall | 91.30 ± 4.35 | 75.36 ± 5.02 | 15.94 ± 6.64 | 8.70 / 21.74 / 17.39 |
| Balanced accuracy | 85.33 ± 1.33 | 78.11 ± 5.15 | 7.22 ± 6.17 | 1.12 / 13.45 / 7.08 |
| Ordinary accuracy | 80.90 ± 1.49 | 80.15 ± 5.63 | 0.75 ± 6.01 | -4.49 / 7.30 / -0.56 |

### primary: joint, 140 labels

| Metric | Correct mean ± SD | B2 mean ± SD | Correct − B2 mean ± SD | Seed differences 42 / 7 / 123 |
|---|---:|---:|---:|---|
| Macro-F1 | 70.99 ± 1.64 | 70.45 ± 7.13 | 0.54 ± 5.97 | 3.50 / 4.46 / -6.33 |
| Pick F1 | 91.02 ± 1.11 | 93.35 ± 1.35 | -2.33 ± 0.53 | -1.73 / -2.52 / -2.75 |
| Handoff F1 | 50.97 ± 2.35 | 47.55 ± 12.92 | 3.42 ± 11.62 | 8.73 / 11.43 / -9.90 |
| Pick precision | 93.84 ± 0.55 | 91.71 ± 1.81 | 2.13 ± 2.14 | 3.19 / 3.52 / -0.33 |
| Pick recall | 88.39 ± 2.33 | 95.05 ± 0.99 | -6.67 ± 1.62 | -6.45 / -8.39 / -5.16 |
| Handoff precision | 44.09 ± 4.07 | 55.03 ± 11.72 | -10.94 ± 8.09 | -5.88 / -6.67 / -20.27 |
| Handoff recall | 60.87 ± 4.35 | 42.03 ± 13.28 | 18.84 ± 16.46 | 26.09 / 30.43 / 0.00 |
| Balanced accuracy | 74.63 ± 1.60 | 68.54 ± 7.04 | 6.09 ± 7.53 | 9.82 / 11.02 / -2.58 |
| Ordinary accuracy | 84.83 ± 1.69 | 88.20 ± 2.45 | -3.37 ± 1.12 | -2.25 / -3.37 / -4.49 |

### primary: joint, 565 labels

| Metric | Correct mean ± SD | B2 mean ± SD | Correct − B2 mean ± SD | Seed differences 42 / 7 / 123 |
|---|---:|---:|---:|---|
| Macro-F1 | 80.28 ± 5.24 | 85.23 ± 1.42 | -4.94 ± 6.23 | -6.36 / 1.88 / -10.35 |
| Pick F1 | 93.19 ± 2.78 | 96.12 ± 0.60 | -2.93 ± 3.28 | -2.79 / 0.28 / -6.28 |
| Handoff F1 | 67.38 ± 7.76 | 74.34 ± 2.30 | -6.96 ± 9.31 | -9.93 / 3.47 / -14.42 |
| Pick precision | 97.89 ± 0.63 | 96.34 ± 0.67 | 1.55 ± 1.24 | 0.47 / 1.28 / 2.90 |
| Pick recall | 89.03 ± 5.28 | 95.91 ± 1.62 | -6.88 ± 6.84 | -5.81 / -0.65 / -14.19 |
| Handoff precision | 55.74 ± 10.99 | 73.89 ± 6.74 | -18.15 ± 17.68 | -19.12 / 0.00 / -35.32 |
| Handoff recall | 86.96 ± 4.35 | 75.36 ± 5.02 | 11.59 ± 9.05 | 4.35 / 8.70 / 21.74 |
| Balanced accuracy | 87.99 ± 2.00 | 85.64 ± 1.92 | 2.36 ± 2.68 | -0.73 / 4.03 / 3.77 |
| Ordinary accuracy | 88.76 ± 4.24 | 93.26 ± 0.97 | -4.49 ± 5.06 | -4.49 / 0.56 / -9.55 |

### secondary: joint, 565 labels

| Metric | Correct mean ± SD | B2 mean ± SD | Correct − B2 mean ± SD | Seed differences 42 / 7 / 123 |
|---|---:|---:|---:|---|
| Macro-F1 | 75.69 ± 3.33 | 78.01 ± 3.62 | -2.32 ± 5.84 | 3.06 / -1.50 / -8.53 |
| Pick F1 | 87.91 ± 2.97 | 91.21 ± 1.84 | -3.30 ± 4.74 | 0.55 / -1.85 / -8.59 |
| Handoff F1 | 63.46 ± 4.56 | 64.81 ± 5.45 | -1.35 ± 7.02 | 5.56 / -1.15 / -8.47 |
| Pick precision | 91.82 ± 2.65 | 89.21 ± 0.90 | 2.61 ± 1.76 | 2.67 / 0.83 / 4.34 |
| Pick recall | 84.62 ± 6.71 | 93.33 ± 3.20 | -8.72 ± 9.89 | -1.54 / -4.62 / -20.00 |
| Handoff precision | 57.63 ± 7.50 | 72.00 ± 10.97 | -14.36 ± 18.11 | 0.29 / -8.77 / -34.62 |
| Handoff recall | 72.22 ± 11.11 | 59.26 ± 3.21 | 12.96 ± 8.49 | 11.11 / 5.56 / 22.22 |
| Balanced accuracy | 78.42 ± 3.49 | 76.30 ± 2.56 | 2.12 ± 2.33 | 4.79 / 0.47 / 1.11 |
| Ordinary accuracy | 81.93 ± 3.61 | 85.94 ± 2.78 | -4.02 ± 6.18 | 1.20 / -2.41 / -10.84 |

## Every individual seed and confusion matrix

Confusion rows are true pick / handoff; columns are predicted pick / handoff: `[[correct picks, false handoff alarms], [missed handoffs, correct handoffs]]`. Primary support is 155 picks + 23 handoffs; secondary support is 65 + 18.

| Panel | Mode | Labels | Seed | Condition | Macro-F1 | Pick F1 | Handoff F1 | Pick P / R | Handoff P / R | BACC | Accuracy | Confusion |
|---|---|---:|---:|---|---:|---:|---:|---|---|---:|---:|---|
| primary | frozen | 140 | 42 | correct | 65.72 | 83.82 | 47.62 | 97.44 / 73.55 | 32.79 / 86.96 | 80.25 | 75.28 | [[114, 41], [3, 20]] |
| primary | frozen | 140 | 42 | b2 | 57.07 | 79.26 | 34.88 | 93.04 / 69.03 | 23.81 / 65.22 | 67.12 | 68.54 | [[107, 48], [8, 15]] |
| primary | frozen | 140 | 7 | correct | 61.30 | 82.61 | 40.00 | 94.21 / 73.55 | 28.07 / 69.57 | 71.56 | 73.03 | [[114, 41], [7, 16]] |
| primary | frozen | 140 | 7 | b2 | 59.69 | 80.30 | 39.08 | 94.74 / 69.68 | 26.56 / 73.91 | 71.80 | 70.22 | [[108, 47], [6, 17]] |
| primary | frozen | 140 | 123 | correct | 61.52 | 83.57 | 39.47 | 93.60 / 75.48 | 28.30 / 65.22 | 70.35 | 74.16 | [[117, 38], [8, 15]] |
| primary | frozen | 140 | 123 | b2 | 61.52 | 83.57 | 39.47 | 93.60 / 75.48 | 28.30 / 65.22 | 70.35 | 74.16 | [[117, 38], [8, 15]] |
| primary | frozen | 565 | 42 | correct | 71.57 | 88.34 | 54.79 | 97.66 / 80.65 | 40.00 / 86.96 | 83.80 | 81.46 | [[125, 30], [3, 20]] |
| primary | frozen | 565 | 42 | b2 | 75.27 | 91.53 | 59.02 | 96.43 / 87.10 | 47.37 / 78.26 | 82.68 | 85.96 | [[135, 20], [5, 18]] |
| primary | frozen | 565 | 7 | correct | 72.70 | 88.65 | 56.76 | 98.43 / 80.65 | 41.18 / 91.30 | 85.97 | 82.02 | [[125, 30], [2, 21]] |
| primary | frozen | 565 | 7 | b2 | 62.71 | 83.87 | 41.56 | 94.35 / 75.48 | 29.63 / 69.57 | 72.52 | 74.72 | [[117, 38], [7, 16]] |
| primary | frozen | 565 | 123 | correct | 70.43 | 86.55 | 54.32 | 99.17 / 76.77 | 37.93 / 95.65 | 86.21 | 79.21 | [[119, 36], [1, 22]] |
| primary | frozen | 565 | 123 | b2 | 68.66 | 87.32 | 50.00 | 96.12 / 80.00 | 36.73 / 78.26 | 79.13 | 79.78 | [[124, 31], [5, 18]] |
| primary | joint | 140 | 42 | correct | 71.80 | 90.97 | 52.63 | 94.44 / 87.74 | 44.12 / 65.22 | 76.48 | 84.83 | [[136, 19], [8, 15]] |
| primary | joint | 140 | 42 | b2 | 68.30 | 92.70 | 43.90 | 91.25 / 94.19 | 50.00 / 39.13 | 66.66 | 87.08 | [[146, 9], [14, 9]] |
| primary | joint | 140 | 7 | correct | 69.10 | 89.93 | 48.28 | 93.71 / 86.45 | 40.00 / 60.87 | 73.66 | 83.15 | [[134, 21], [9, 14]] |
| primary | joint | 140 | 7 | b2 | 64.65 | 92.45 | 36.84 | 90.18 / 94.84 | 46.67 / 30.43 | 62.64 | 86.52 | [[147, 8], [16, 7]] |
| primary | joint | 140 | 123 | correct | 72.08 | 92.16 | 52.00 | 93.38 / 90.97 | 48.15 / 56.52 | 73.74 | 86.52 | [[141, 14], [10, 13]] |
| primary | joint | 140 | 123 | b2 | 78.40 | 94.90 | 61.90 | 93.71 / 96.13 | 68.42 / 56.52 | 76.33 | 91.01 | [[149, 6], [10, 13]] |
| primary | joint | 565 | 42 | correct | 80.16 | 93.65 | 66.67 | 97.22 / 90.32 | 55.88 / 82.61 | 86.47 | 89.33 | [[140, 15], [4, 19]] |
| primary | joint | 565 | 42 | b2 | 86.52 | 96.44 | 76.60 | 96.75 / 96.13 | 75.00 / 78.26 | 87.19 | 93.82 | [[149, 6], [5, 18]] |
| primary | joint | 565 | 7 | correct | 85.59 | 95.71 | 75.47 | 97.97 / 93.55 | 66.67 / 86.96 | 90.25 | 92.70 | [[145, 10], [3, 20]] |
| primary | joint | 565 | 7 | b2 | 83.71 | 95.42 | 72.00 | 96.69 / 94.19 | 66.67 / 78.26 | 86.23 | 92.13 | [[146, 9], [5, 18]] |
| primary | joint | 565 | 123 | correct | 75.10 | 90.21 | 60.00 | 98.47 / 83.23 | 44.68 / 91.30 | 87.27 | 84.27 | [[129, 26], [2, 21]] |
| primary | joint | 565 | 123 | b2 | 85.45 | 96.49 | 74.42 | 95.57 / 97.42 | 80.00 / 69.57 | 83.49 | 93.82 | [[151, 4], [7, 16]] |
| secondary | joint | 565 | 42 | correct | 79.52 | 90.62 | 68.42 | 92.06 / 89.23 | 65.00 / 72.22 | 80.73 | 85.54 | [[58, 7], [5, 13]] |
| secondary | joint | 565 | 42 | b2 | 76.47 | 90.08 | 62.86 | 89.39 / 90.77 | 64.71 / 61.11 | 75.94 | 84.34 | [[59, 6], [7, 11]] |
| secondary | joint | 565 | 7 | correct | 73.92 | 88.37 | 59.46 | 89.06 / 87.69 | 57.89 / 61.11 | 74.40 | 81.93 | [[57, 8], [7, 11]] |
| secondary | joint | 565 | 7 | b2 | 75.42 | 90.23 | 60.61 | 88.24 / 92.31 | 66.67 / 55.56 | 73.93 | 84.34 | [[60, 5], [8, 10]] |
| secondary | joint | 565 | 123 | correct | 73.62 | 84.75 | 62.50 | 94.34 / 76.92 | 50.00 / 83.33 | 80.13 | 78.31 | [[50, 15], [3, 15]] |
| secondary | joint | 565 | 123 | b2 | 82.15 | 93.33 | 70.97 | 90.00 / 96.92 | 84.62 / 61.11 | 79.02 | 89.16 | [[63, 2], [7, 11]] |

## Every game, seed and panel

Per-game results show the same budget and seed dependence. At joint 140, correct has higher mean macro-F1 in game 188630 but B2 is higher in game 191313. At joint 565, B2 has higher mean macro-F1 in both primary games; secondary83 splits by game (B2 higher in 188630, correct higher in 191313). These are two games, not six independent game replications. Full per-game precision/recall/F1, balanced accuracy, accuracy and confusions are retained below and in final_agent_review.json.

| Panel | Mode | Labels | Game | Seed | Condition | n | Macro-F1 | Pick F1 | Handoff F1 | Pick P / R | Handoff P / R | BACC | Accuracy | Confusion |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---|---|---:|---:|---|
| primary | frozen | 140 | 188630 | 42 | correct | 90 | 70.56 | 83.97 | 57.14 | 98.21 / 73.33 | 41.18 / 93.33 | 83.33 | 76.67 | [[55, 20], [1, 14]] |
| primary | frozen | 140 | 191313 | 42 | correct | 88 | 58.99 | 83.69 | 34.29 | 96.72 / 73.75 | 22.22 / 75.00 | 74.38 | 73.86 | [[59, 21], [2, 6]] |
| primary | frozen | 140 | 188630 | 42 | b2 | 90 | 58.25 | 78.20 | 38.30 | 89.66 / 69.33 | 28.12 / 60.00 | 64.67 | 67.78 | [[52, 23], [6, 9]] |
| primary | frozen | 140 | 191313 | 42 | b2 | 88 | 55.53 | 80.29 | 30.77 | 96.49 / 68.75 | 19.35 / 75.00 | 71.88 | 69.32 | [[55, 25], [2, 6]] |
| primary | frozen | 140 | 188630 | 7 | correct | 90 | 72.05 | 86.96 | 57.14 | 95.24 / 80.00 | 44.44 / 80.00 | 80.00 | 80.00 | [[60, 15], [3, 12]] |
| primary | frozen | 140 | 191313 | 7 | correct | 88 | 49.66 | 78.26 | 21.05 | 93.10 / 67.50 | 13.33 / 50.00 | 58.75 | 65.91 | [[54, 26], [4, 4]] |
| primary | frozen | 140 | 188630 | 7 | b2 | 90 | 61.23 | 78.46 | 44.00 | 92.73 / 68.00 | 31.43 / 73.33 | 70.67 | 68.89 | [[51, 24], [4, 11]] |
| primary | frozen | 140 | 191313 | 7 | b2 | 88 | 57.22 | 82.01 | 32.43 | 96.61 / 71.25 | 20.69 / 75.00 | 73.12 | 71.59 | [[57, 23], [2, 6]] |
| primary | frozen | 140 | 188630 | 123 | correct | 90 | 69.98 | 87.32 | 52.63 | 92.54 / 82.67 | 43.48 / 66.67 | 74.67 | 80.00 | [[62, 13], [5, 10]] |
| primary | frozen | 140 | 191313 | 123 | correct | 88 | 53.01 | 79.71 | 26.32 | 94.83 / 68.75 | 16.67 / 62.50 | 65.62 | 68.18 | [[55, 25], [3, 5]] |
| primary | frozen | 140 | 188630 | 123 | b2 | 90 | 64.64 | 84.29 | 45.00 | 90.77 / 78.67 | 36.00 / 60.00 | 69.33 | 75.56 | [[59, 16], [6, 9]] |
| primary | frozen | 140 | 191313 | 123 | b2 | 88 | 58.10 | 82.86 | 33.33 | 96.67 / 72.50 | 21.43 / 75.00 | 73.75 | 72.73 | [[58, 22], [2, 6]] |
| primary | frozen | 565 | 188630 | 42 | correct | 90 | 71.85 | 85.93 | 57.78 | 96.67 / 77.33 | 43.33 / 86.67 | 82.00 | 78.89 | [[58, 17], [2, 13]] |
| primary | frozen | 565 | 191313 | 42 | correct | 88 | 70.27 | 90.54 | 50.00 | 98.53 / 83.75 | 35.00 / 87.50 | 85.62 | 84.09 | [[67, 13], [1, 7]] |
| primary | frozen | 565 | 188630 | 42 | b2 | 90 | 77.89 | 90.91 | 64.86 | 95.59 / 86.67 | 54.55 / 80.00 | 83.33 | 85.56 | [[65, 10], [3, 12]] |
| primary | frozen | 565 | 191313 | 42 | b2 | 88 | 71.05 | 92.11 | 50.00 | 97.22 / 87.50 | 37.50 / 75.00 | 81.25 | 86.36 | [[70, 10], [2, 6]] |
| primary | frozen | 565 | 188630 | 7 | correct | 90 | 75.94 | 88.24 | 63.64 | 98.36 / 80.00 | 48.28 / 93.33 | 86.67 | 82.22 | [[60, 15], [1, 14]] |
| primary | frozen | 565 | 191313 | 7 | correct | 88 | 67.85 | 89.04 | 46.67 | 98.48 / 81.25 | 31.82 / 87.50 | 84.38 | 81.82 | [[65, 15], [1, 7]] |
| primary | frozen | 565 | 188630 | 7 | b2 | 90 | 66.84 | 84.89 | 48.78 | 92.19 / 78.67 | 38.46 / 66.67 | 72.67 | 76.67 | [[59, 16], [5, 10]] |
| primary | frozen | 565 | 191313 | 7 | b2 | 88 | 58.10 | 82.86 | 33.33 | 96.67 / 72.50 | 21.43 / 75.00 | 73.75 | 72.73 | [[58, 22], [2, 6]] |
| primary | frozen | 565 | 188630 | 123 | correct | 90 | 71.59 | 84.85 | 58.33 | 98.25 / 74.67 | 42.42 / 93.33 | 84.00 | 77.78 | [[56, 19], [1, 14]] |
| primary | frozen | 565 | 191313 | 123 | correct | 88 | 68.30 | 88.11 | 48.48 | 100.00 / 78.75 | 32.00 / 100.00 | 89.38 | 80.68 | [[63, 17], [0, 8]] |
| primary | frozen | 565 | 188630 | 123 | b2 | 90 | 74.48 | 89.51 | 59.46 | 94.12 / 85.33 | 50.00 / 73.33 | 79.33 | 83.33 | [[64, 11], [4, 11]] |
| primary | frozen | 565 | 191313 | 123 | b2 | 88 | 62.55 | 85.11 | 40.00 | 98.36 / 75.00 | 25.93 / 87.50 | 81.25 | 76.14 | [[60, 20], [1, 7]] |
| primary | joint | 140 | 188630 | 42 | correct | 90 | 70.99 | 89.04 | 52.94 | 91.55 / 86.67 | 47.37 / 60.00 | 73.33 | 82.22 | [[65, 10], [6, 9]] |
| primary | joint | 140 | 191313 | 42 | correct | 88 | 72.49 | 92.81 | 52.17 | 97.26 / 88.75 | 40.00 / 75.00 | 81.88 | 87.50 | [[71, 9], [2, 6]] |
| primary | joint | 140 | 188630 | 42 | b2 | 90 | 62.61 | 90.45 | 34.78 | 86.59 / 94.67 | 50.00 / 26.67 | 60.67 | 83.33 | [[71, 4], [11, 4]] |
| primary | joint | 140 | 191313 | 42 | b2 | 88 | 75.25 | 94.94 | 55.56 | 96.15 / 93.75 | 50.00 / 62.50 | 78.12 | 90.91 | [[75, 5], [3, 5]] |
| primary | joint | 140 | 188630 | 7 | correct | 90 | 74.62 | 90.41 | 58.82 | 92.96 / 88.00 | 52.63 / 66.67 | 77.33 | 84.44 | [[66, 9], [5, 10]] |
| primary | joint | 140 | 191313 | 7 | correct | 88 | 61.40 | 89.47 | 33.33 | 94.44 / 85.00 | 25.00 / 50.00 | 67.50 | 81.82 | [[68, 12], [4, 4]] |
| primary | joint | 140 | 188630 | 7 | b2 | 90 | 62.61 | 90.45 | 34.78 | 86.59 / 94.67 | 50.00 / 26.67 | 60.67 | 83.33 | [[71, 4], [11, 4]] |
| primary | joint | 140 | 191313 | 7 | b2 | 88 | 67.20 | 94.41 | 40.00 | 93.83 / 95.00 | 42.86 / 37.50 | 66.25 | 89.77 | [[76, 4], [5, 3]] |
| primary | joint | 140 | 188630 | 123 | correct | 90 | 77.52 | 93.51 | 61.54 | 91.14 / 96.00 | 72.73 / 53.33 | 74.67 | 88.89 | [[72, 3], [7, 8]] |
| primary | joint | 140 | 191313 | 123 | correct | 88 | 66.23 | 90.79 | 41.67 | 95.83 / 86.25 | 31.25 / 62.50 | 74.38 | 84.09 | [[69, 11], [3, 5]] |
| primary | joint | 140 | 188630 | 123 | b2 | 90 | 77.57 | 94.27 | 60.87 | 90.24 / 98.67 | 87.50 / 46.67 | 72.67 | 90.00 | [[74, 1], [8, 7]] |
| primary | joint | 140 | 191313 | 123 | b2 | 88 | 79.35 | 95.54 | 63.16 | 97.40 / 93.75 | 54.55 / 75.00 | 84.38 | 92.05 | [[75, 5], [2, 6]] |
| primary | joint | 565 | 188630 | 42 | correct | 90 | 79.17 | 91.67 | 66.67 | 95.65 / 88.00 | 57.14 / 80.00 | 84.00 | 86.67 | [[66, 9], [3, 12]] |
| primary | joint | 565 | 191313 | 42 | correct | 88 | 81.08 | 95.48 | 66.67 | 98.67 / 92.50 | 53.85 / 87.50 | 90.00 | 92.05 | [[74, 6], [1, 7]] |
| primary | joint | 565 | 188630 | 42 | b2 | 90 | 88.00 | 96.00 | 80.00 | 96.00 / 96.00 | 80.00 / 80.00 | 88.00 | 93.33 | [[72, 3], [3, 12]] |
| primary | joint | 565 | 191313 | 42 | b2 | 88 | 83.72 | 96.86 | 70.59 | 97.47 / 96.25 | 66.67 / 75.00 | 85.62 | 94.32 | [[77, 3], [2, 6]] |
| primary | joint | 565 | 188630 | 7 | correct | 90 | 81.87 | 93.15 | 70.59 | 95.77 / 90.67 | 63.16 / 80.00 | 85.33 | 88.89 | [[68, 7], [3, 12]] |
| primary | joint | 565 | 191313 | 7 | correct | 88 | 91.15 | 98.09 | 84.21 | 100.00 / 96.25 | 72.73 / 100.00 | 98.12 | 96.59 | [[77, 3], [0, 8]] |
| primary | joint | 565 | 188630 | 7 | b2 | 90 | 82.46 | 93.96 | 70.97 | 94.59 / 93.33 | 68.75 / 73.33 | 83.33 | 90.00 | [[70, 5], [4, 11]] |
| primary | joint | 565 | 191313 | 7 | b2 | 88 | 85.25 | 96.82 | 73.68 | 98.70 / 95.00 | 63.64 / 87.50 | 91.25 | 94.32 | [[76, 4], [1, 7]] |
| primary | joint | 565 | 188630 | 123 | correct | 90 | 75.16 | 88.41 | 61.90 | 96.83 / 81.33 | 48.15 / 86.67 | 84.00 | 82.22 | [[61, 14], [2, 13]] |
| primary | joint | 565 | 191313 | 123 | correct | 88 | 74.52 | 91.89 | 57.14 | 100.00 / 85.00 | 40.00 / 100.00 | 92.50 | 86.36 | [[68, 12], [0, 8]] |
| primary | joint | 565 | 188630 | 123 | b2 | 90 | 80.39 | 94.12 | 66.67 | 92.31 / 96.00 | 75.00 / 60.00 | 78.00 | 90.00 | [[72, 3], [6, 9]] |
| primary | joint | 565 | 191313 | 123 | b2 | 88 | 93.12 | 98.75 | 87.50 | 98.75 / 98.75 | 87.50 / 87.50 | 93.12 | 97.73 | [[79, 1], [1, 7]] |
| secondary | joint | 565 | 188630 | 42 | correct | 41 | 76.02 | 88.89 | 63.16 | 90.32 / 87.50 | 60.00 / 66.67 | 77.08 | 82.93 | [[28, 4], [3, 6]] |
| secondary | joint | 565 | 191313 | 42 | correct | 42 | 83.00 | 92.31 | 73.68 | 93.75 / 90.91 | 70.00 / 77.78 | 84.34 | 88.10 | [[30, 3], [2, 7]] |
| secondary | joint | 565 | 188630 | 42 | b2 | 41 | 81.45 | 92.31 | 70.59 | 90.91 / 93.75 | 75.00 / 66.67 | 80.21 | 87.80 | [[30, 2], [3, 6]] |
| secondary | joint | 565 | 191313 | 42 | b2 | 42 | 71.72 | 87.88 | 55.56 | 87.88 / 87.88 | 55.56 / 55.56 | 71.72 | 80.95 | [[29, 4], [4, 5]] |
| secondary | joint | 565 | 188630 | 7 | correct | 41 | 73.55 | 87.10 | 60.00 | 90.00 / 84.38 | 54.55 / 66.67 | 75.52 | 80.49 | [[27, 5], [3, 6]] |
| secondary | joint | 565 | 191313 | 7 | correct | 42 | 74.19 | 89.55 | 58.82 | 88.24 / 90.91 | 62.50 / 55.56 | 73.23 | 83.33 | [[30, 3], [4, 5]] |
| secondary | joint | 565 | 188630 | 7 | b2 | 41 | 78.65 | 90.62 | 66.67 | 90.62 / 90.62 | 66.67 / 66.67 | 78.65 | 85.37 | [[29, 3], [3, 6]] |
| secondary | joint | 565 | 191313 | 7 | b2 | 42 | 71.59 | 89.86 | 53.33 | 86.11 / 93.94 | 66.67 / 44.44 | 69.19 | 83.33 | [[31, 2], [5, 4]] |
| secondary | joint | 565 | 188630 | 123 | correct | 41 | 72.81 | 84.75 | 60.87 | 92.59 / 78.12 | 50.00 / 77.78 | 77.95 | 78.05 | [[25, 7], [2, 7]] |
| secondary | joint | 565 | 191313 | 123 | correct | 42 | 74.37 | 84.75 | 64.00 | 96.15 / 75.76 | 50.00 / 88.89 | 82.32 | 78.57 | [[25, 8], [1, 8]] |
| secondary | joint | 565 | 188630 | 123 | b2 | 41 | 81.45 | 92.31 | 70.59 | 90.91 / 93.75 | 75.00 / 66.67 | 80.21 | 87.80 | [[30, 2], [3, 6]] |
| secondary | joint | 565 | 191313 | 123 | b2 | 42 | 82.86 | 94.29 | 71.43 | 89.19 / 100.00 | 100.00 / 55.56 | 77.78 | 90.48 | [[33, 0], [4, 5]] |

## QA before activity training

All QA Validation remains correctly paired. Fixed final QA checkpoints were used; QA quality did not choose or extend a stage. These QA scores precede activity adaptation and are not activity F1. Individual-family generation is measured at the end of stage 5; group generation at the end of stage 6. The retained individual NLL after group training is reported separately.

| Individual family (150 Validation questions each) | Correct generated accuracy | B2 generated accuracy | Correct choice accuracy | B2 choice accuracy |
|---|---:|---:|---:|---:|
| x_direction | 66.00 | 16.67 | 66.00 | 16.67 |
| y_direction | 76.67 | 17.33 | 76.67 | 17.33 |
| separation | 40.67 | 28.00 | 40.67 | 28.67 |
| ball_movement | 58.67 | 22.00 | 58.67 | 22.67 |
| player_ball | 36.67 | 19.33 | 39.33 | 20.67 |

| Group module (250 Validation questions each) | Correct factual accuracy | B2 factual accuracy | Correct claim-F1 | B2 claim-F1 |
|---|---:|---:|---:|---:|
| G1 | 49.20 | 24.80 | 49.20 | 24.80 |
| G2 | 41.20 | 30.80 | 41.20 | 30.80 |
| G3 | 1.20 | 2.40 | 36.60 | 34.59 |

G3 strict complete-answer accuracy is low in both (1.2% correct; 2.4% B2), so it would be wrong to describe every QA metric as worse for B2. G3 claim-F1 is 36.60% versus 34.59%. All 750 final group generations replayed exactly. Individual stage-by-stage matched/zero/contrasting scores and all group NLL evaluations are included in the JSON review, with source hashes.

| Correctly paired Validation NLL after stage 6 (lower is better) | Correct | B2 |
|---|---:|---:|
| G1 | 0.122294 | 0.144976 |
| G2 | 0.137850 | 0.139537 |
| G3 | 0.196814 | 0.204684 |
| x_direction | 1.794683 | 2.558914 |
| y_direction | 1.408683 | 1.353259 |
| separation | 1.626522 | 2.958733 |
| ball_movement | 1.321232 | 1.384521 |
| player_ball | 1.065096 | 2.474339 |

## Corruption and interpretation limits

- Primary Testing: 178 scenes from two games (188630 and 191313), including only 23 handoffs; one handoff changes balanced accuracy by about 2.17 percentage points.
- One alignment initialization/optimization seed (42) and one donor-map seed (4242). Classifier seeds 42, 7 and 123 are not independent alignment/donor replications. Sample SD describes classifier/subset variation, not a confidence interval or significance.
- Both Testing panels were inspected during development; this is development-informed Testing, not untouched or new-game confirmation.
- Secondary83 contains 65 picks and 18 handoffs in the same two games and already represented possessions. It is reported separately and is not independent confirmation.
- Original B corrupted only the later group-QA stage after a correctly trained individual warm start, allowing accidental correct targets (666/3000 exact answer matches, 33.1% fact agreement). B2 corrupts all six stages from the untrained projector and requires incompatible complete answers. It changes both corruption coverage and strictness; B-versus-B2 does not isolate warm-start removal.
- B2 is deliberate negative supervision, not a neutral no-training baseline. All complete donor answers disagree in at least one requested fact; multi-fact group answers still retain 23.44% individual-fact agreement.
- Correct references are previously completed and hash-locked, not newly retrained. Validation BACC selects checkpoints; F1 is a reporting focus, not a post-hoc selection rule.
- No claim of language semantics, necessity, significance, generalization to new games, or overall metric/seed dominance follows.

## Completion and preservation evidence

- Strict documented audit overlay passed with include_large=True; all other source/data/runtime/reference hashes stayed strict. No source re-locking or gate relaxation occurred.
- QA updates by stage: 900 / 1200 / 1200 / 1200 / 1200 / 2000 = 7700; own-checkpoint stage chain, donor targets, Adam counters, frozen identities and saved QA scores pass CPU verification.
- All twelve Validation selections were locked before Testing. CPU replay verifies starts, seed heads, selected-Training-only scalers/class weights, Adam counters, stopping/patience and fixed buffers; saved Testing predictions replay exactly.
- 12 primary + 3 secondary B2 records and 15 correct-reference records were verified. All per-seed, per-game and paired tables reproduce byte-for-byte; saved means/SD match.
- All 55 artifacts in finalization_record.json match; the existing finalization record is preserved. --record-completion was unnecessary.
- All 224 completed scientific artifacts match the pre-amendment inventory before and after this review. No prior A/B/C or B2 scientific artifact was edited.
- The audit-only fix distinguishes the fixed role_one_hot buffer from trainable encoder parameters. All trainable parameters still must change and buffers must remain exactly unchanged. The original training/execution/runtime locks are byte-identical.
- Review work used CPU saved-feature/head replay only: zero training steps and zero encoder/Qwen forwards. No trainer was active and all four process/recording locks were free.
- Summary and review live in the suite, outside audited activity artifacts. Both saved B2 schedule IDs are disabled (enabled=false, nextRunAt=null); successful service responses are recorded in the JSON review.

### SHA256 anchors

| Artifact | SHA256 |
|---|---|
| outputs/experiments/b2-full-pairing-2026-11-16/complete.json | `83fe5b353548286ddd4e3c0fa8aa2e2d5e5725b3f2adcd5d48baabed3112e418` |
| outputs/experiments/b2-full-pairing-2026-11-16/finalization_record.json | `fb70da8a80eee04a6814dca8b39d884d7a6040b4471eb1091b8b1c1a91fb0e83` |
| outputs/classification/activity-b2-full-pairing-2026-11-16/completion_verification.json | `2f6de97b524fa937f3da50d31d3b8af65544d3ede9a22bb77767483eead842cb` |
| B2_FULL_PAIRING_RESULTS.md | `ebb6503db306445e898650fd00360563ab23b8342d7cac92b4717b85d4c2635b` |
| outputs/experiments/b2-full-pairing-2026-11-16/recovery/audit_buffer_amendment.json | `63e10922381bfef74a583ffb3a99fd41e948c9704ee58e1e323e5a534d7c4263` |
| outputs/classification/activity-b2-full-pairing-2026-11-16/testing_lock.json | `85a64d70fb98b7b563fb3ed99825a3e82808b13ea43b20dba48136cc605cb56d` |
| outputs/alignment/alignment-b2-full-pairing-2026-11-16/complete.json | `89623c8633fdbee4fd5f34a1e83d4e13168d01b971172d3895f46b67201a0e2a` |
| outputs/experiments/b2-full-pairing-2026-11-16/source_lock.json | `275630e84b2c5cc733f1e89034c76ba639bb7f04ea828832883b62140d4726cb` |
| outputs/experiments/b2-full-pairing-2026-11-16/execution_lock.json | `bc33074b1f4f18b5a1c46c40de5c5f9ad1af2ee02ed8723f5c1c54ea730941c4` |
| outputs/experiments/b2-full-pairing-2026-11-16/orchestrator_source_hashes.json | `b7cfd6c93a7ac7b5f6b69665724566649d271f7dd3700662bafe74d5e3566111` |
| outputs/classification/activity-b2-full-pairing-2026-11-16/execution_lock.json | `56e2c784d4da034a6154d5767c0ede2edbaf6dcdf4a971e48fa47a475382a2a3` |
| outputs/classification/activity-b2-full-pairing-2026-11-16/runtime_hashes.json | `697f37fc47f5fb60550383b63aea431d8cf63bba29842c1a4149f28f6ab11089` |
| outputs/alignment/alignment-b2-full-pairing-2026-11-16/reference_lock.json | `3e6da3dcf3cb1655634bd54d46b87585ee8b896d4b8aa60706c9fee8d11f5840` |
| outputs/alignment/alignment-b2-full-pairing-2026-11-16/donor_map_individual.json | `67ac93528f9f40caa58e0ff4249fe9377fc7d58cc4a9ec5d35820bdb685223fd` |
| outputs/alignment/alignment-b2-full-pairing-2026-11-16/donor_map_group.json | `5779fba0aa7a7dfb9235f65db178338ca607bc72693f7c6e5d2b1f915470bcf6` |
| outputs/classification/activity-b2-full-pairing-2026-11-16/reference_replay.json | `f242b42b13dd8da74f6e31d4b144364aeba71603a4783db021de0964fa0759ef` |
| outputs/classification/activity-b2-full-pairing-2026-11-16/reports/b2_metrics_by_seed.csv | `1599fae73315e8e6d2cbfcf8c3cb3769a7964c9c26248260607c2e18897810b3` |
| outputs/classification/activity-b2-full-pairing-2026-11-16/reports/b2_summary.json | `9bf8c8ed79b24030f723076a65b2ca09b28e3cccf99c15e3b22352fcd1a48612` |
| outputs/classification/activity-b2-full-pairing-2026-11-16/reports/b2_paired_differences.csv | `2b74fdada106b3c61817059fab6f5f606d660ee07def25f92d6bc921feaedd28` |
| outputs/classification/activity-b2-full-pairing-2026-11-16/reports/b2_metrics_by_game.csv | `27425580299301cac32c47cd6f0d7330d3b839d183855eec5ccb924fa2b8ecbb` |

The full original results report is B2_FULL_PAIRING_RESULTS.md. The saved machine-readable review contains every metric, seed, game, paired difference, QA diagnostic and verification anchor. The fixed experiment is complete; no additional condition or rerun is warranted by this completion task.
