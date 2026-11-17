# B2 full-history pairing — audited results

Correct question–answer pairing throughout movement–language alignment versus B2, where every QA stage used incompatible answers from other Training histories (one fixed donor map, seed 4242) starting from the original untrained projector. Encoder277 and Qwen3-1.7B stayed frozen during QA. Both conditions used the same correct pick/handoff labels, subsets, seeds, readout and classifier policies.

All numbers below were recomputed on CPU from saved predictions by an independent audit. All twelve new fits and all three seeds are reported; nothing was selected or dropped by outcome. Checkpoints were selected by Validation balanced accuracy (reference rule); F1 is the reporting focus.

## Prespecified main comparison

**correct-pair minus B2 mean macro-F1, joint mode, 565 labels, original178: -4.94 percentage points** (seed 42/7/123 differences: -6.36, 1.88, -10.35; sample SD 6.23). Positive means correct pairing scored higher.

SD describes classifier-run variation (subset, initialization, shuffle) only — not a confidence interval over new games or alignment seeds. No significance test is claimed.

## Original 178 Testing scenes — joint mode, 565 Training labels

| Metric (%) | Correct mean ± SD | B2 mean ± SD | Correct − B2 (42 / 7 / 123) | Mean difference |
|---|---|---|---|---|
| macro_f1 | 80.28 ± 5.24 | 85.23 ± 1.42 | -6.36 / 1.88 / -10.35 | -4.94 |
| balanced_accuracy | 87.99 ± 2.00 | 85.64 ± 1.92 | -0.73 / 4.03 / 3.77 | 2.36 |
| accuracy | 88.76 ± 4.24 | 93.26 ± 0.97 | -4.49 / 0.56 / -9.55 | -4.49 |
| picks_precision | 97.89 ± 0.63 | 96.34 ± 0.67 | 0.47 / 1.28 / 2.90 | 1.55 |
| picks_recall | 89.03 ± 5.28 | 95.91 ± 1.62 | -5.81 / -0.65 / -14.19 | -6.88 |
| picks_f1 | 93.19 ± 2.78 | 96.12 ± 0.60 | -2.79 / 0.28 / -6.28 | -2.93 |
| handoffs_precision | 55.74 ± 10.99 | 73.89 ± 6.74 | -19.12 / 0.00 / -35.32 | -18.15 |
| handoffs_recall | 86.96 ± 4.35 | 75.36 ± 5.02 | 4.35 / 8.70 / 21.74 | 11.59 |
| handoffs_f1 | 67.38 ± 7.76 | 74.34 ± 2.30 | -9.93 / 3.47 / -14.42 | -6.96 |

## Original 178 Testing scenes — joint mode, 140 Training labels

| Metric (%) | Correct mean ± SD | B2 mean ± SD | Correct − B2 (42 / 7 / 123) | Mean difference |
|---|---|---|---|---|
| macro_f1 | 70.99 ± 1.64 | 70.45 ± 7.13 | 3.50 / 4.46 / -6.33 | 0.54 |
| balanced_accuracy | 74.63 ± 1.60 | 68.54 ± 7.04 | 9.82 / 11.02 / -2.58 | 6.09 |
| accuracy | 84.83 ± 1.69 | 88.20 ± 2.45 | -2.25 / -3.37 / -4.49 | -3.37 |
| picks_precision | 93.84 ± 0.55 | 91.71 ± 1.81 | 3.19 / 3.52 / -0.33 | 2.13 |
| picks_recall | 88.39 ± 2.33 | 95.05 ± 0.99 | -6.45 / -8.39 / -5.16 | -6.67 |
| picks_f1 | 91.02 ± 1.11 | 93.35 ± 1.35 | -1.73 / -2.52 / -2.75 | -2.33 |
| handoffs_precision | 44.09 ± 4.07 | 55.03 ± 11.72 | -5.88 / -6.67 / -20.27 | -10.94 |
| handoffs_recall | 60.87 ± 4.35 | 42.03 ± 13.28 | 26.09 / 30.43 / 0.00 | 18.84 |
| handoffs_f1 | 50.97 ± 2.35 | 47.55 ± 12.92 | 8.73 / 11.43 / -9.90 | 3.42 |

## Original 178 Testing scenes — frozen mode, 565 Training labels

| Metric (%) | Correct mean ± SD | B2 mean ± SD | Correct − B2 (42 / 7 / 123) | Mean difference |
|---|---|---|---|---|
| macro_f1 | 71.57 ± 1.14 | 68.88 ± 6.28 | -3.70 / 9.99 / 1.77 | 2.69 |
| balanced_accuracy | 85.33 ± 1.33 | 78.11 ± 5.15 | 1.12 / 13.45 / 7.08 | 7.22 |
| accuracy | 80.90 ± 1.49 | 80.15 ± 5.63 | -4.49 / 7.30 / -0.56 | 0.75 |
| picks_precision | 98.42 ± 0.76 | 95.64 ± 1.12 | 1.23 / 4.07 / 3.04 | 2.78 |
| picks_recall | 79.35 ± 2.23 | 80.86 ± 5.85 | -6.45 / 5.16 / -3.23 | -1.51 |
| picks_f1 | 87.85 ± 1.14 | 87.57 ± 3.83 | -3.19 / 4.78 / -0.78 | 0.27 |
| handoffs_precision | 39.70 ± 1.64 | 37.91 ± 8.93 | -7.37 / 11.55 / 1.20 | 1.79 |
| handoffs_recall | 91.30 ± 4.35 | 75.36 ± 5.02 | 8.70 / 21.74 / 17.39 | 15.94 |
| handoffs_f1 | 55.29 ± 1.29 | 50.19 ± 8.73 | -4.22 / 15.20 / 4.32 | 5.10 |

## Original 178 Testing scenes — frozen mode, 140 Training labels

| Metric (%) | Correct mean ± SD | B2 mean ± SD | Correct − B2 (42 / 7 / 123) | Mean difference |
|---|---|---|---|---|
| macro_f1 | 62.85 ± 2.49 | 59.43 ± 2.24 | 8.65 / 1.62 / 0.00 | 3.42 |
| balanced_accuracy | 74.05 ± 5.40 | 69.76 ± 2.39 | 13.13 / -0.24 / 0.00 | 4.30 |
| accuracy | 74.16 ± 1.12 | 70.97 ± 2.88 | 6.74 / 2.81 / 0.00 | 3.18 |
| picks_precision | 95.08 ± 2.06 | 93.79 ± 0.86 | 4.39 / -0.52 / 0.00 | 1.29 |
| picks_recall | 74.19 ± 1.12 | 71.40 ± 3.55 | 4.52 / 3.87 / 0.00 | 2.80 |
| picks_f1 | 83.33 ± 0.64 | 81.04 ± 2.25 | 4.56 / 2.31 / 0.00 | 2.29 |
| handoffs_precision | 29.72 ± 2.66 | 26.22 ± 2.27 | 8.98 / 1.51 / 0.00 | 3.50 |
| handoffs_recall | 73.91 ± 11.50 | 68.12 ± 5.02 | 21.74 / -4.35 / 0.00 | 5.80 |
| handoffs_f1 | 42.36 ± 4.56 | 37.81 ± 2.54 | 12.74 / 0.92 / 0.00 | 4.55 |

## Secondary 83 real events (same two games; reported separately, never pooled) — joint mode, 565 Training labels

| Metric (%) | Correct mean ± SD | B2 mean ± SD | Correct − B2 (42 / 7 / 123) | Mean difference |
|---|---|---|---|---|
| macro_f1 | 75.69 ± 3.33 | 78.01 ± 3.62 | 3.06 / -1.50 / -8.53 | -2.32 |
| balanced_accuracy | 78.42 ± 3.49 | 76.30 ± 2.56 | 4.79 / 0.47 / 1.11 | 2.12 |
| accuracy | 81.93 ± 3.61 | 85.94 ± 2.78 | 1.20 / -2.41 / -10.84 | -4.02 |
| picks_precision | 91.82 ± 2.65 | 89.21 ± 0.90 | 2.67 / 0.83 / 4.34 | 2.61 |
| picks_recall | 84.62 ± 6.71 | 93.33 ± 3.20 | -1.54 / -4.62 / -20.00 | -8.72 |
| picks_f1 | 87.91 ± 2.97 | 91.21 ± 1.84 | 0.55 / -1.85 / -8.59 | -3.30 |
| handoffs_precision | 57.63 ± 7.50 | 72.00 ± 10.97 | 0.29 / -8.77 / -34.62 | -14.36 |
| handoffs_recall | 72.22 ± 11.11 | 59.26 ± 3.21 | 11.11 / 5.56 / 22.22 | 12.96 |
| handoffs_f1 | 63.46 ± 4.56 | 64.81 ± 5.45 | 5.56 / -1.15 / -8.47 | -1.35 |

## Validation selections (B2 fits)

| Fit | Selected epoch | Stopped epoch | Updates | Validation BACC | Validation macro-F1 |
|---|---|---|---|---|---|
| b2_frozen-three_ball-seed42-pct025 | 12 | 20 | 360 | 70.72 | 65.74 |
| b2_frozen-three_ball-seed42-pct100 | 18 | 22 | 1562 | 78.96 | 74.76 |
| b2_frozen-three_ball-seed7-pct025 | 2 | 10 | 180 | 70.26 | 64.53 |
| b2_frozen-three_ball-seed7-pct100 | 7 | 15 | 1065 | 79.98 | 75.48 |
| b2_frozen-three_ball-seed123-pct025 | 12 | 15 | 270 | 65.24 | 63.60 |
| b2_frozen-three_ball-seed123-pct100 | 12 | 20 | 1420 | 78.22 | 73.74 |
| b2_joint-three_ball-seed42-pct025 | 4 | 12 | 216 | 72.09 | 73.66 |
| b2_joint-three_ball-seed42-pct100 | 15 | 23 | 1633 | 76.73 | 76.90 |
| b2_joint-three_ball-seed7-pct025 | 7 | 15 | 270 | 68.00 | 69.66 |
| b2_joint-three_ball-seed7-pct100 | 7 | 15 | 1065 | 77.47 | 78.01 |
| b2_joint-three_ball-seed123-pct025 | 4 | 12 | 216 | 67.07 | 69.09 |
| b2_joint-three_ball-seed123-pct100 | 11 | 19 | 1349 | 76.26 | 78.17 |

## Alignment and donor checks

- QA stage audit: PASS via `src.training.alignment_b2_full_pairing.audit`; final projector `outputs/checkpoints/alignment/alignment-b2-full-pairing-2026-11-16/stage6/epoch4.pt` (SHA256 acb79c6b7ed26e84e5ed77bccb0dd08f7babeb463c96817877caee48a53f827b).
- Donor maps: 3000 individual and 3000 group Training rows; every complete donor answer disagrees in at least one requested fact; group residual fact agreement 23.44% (multi-fact answers can keep some correct facts). Validation QA stayed correctly paired.

## Interpretation rules fixed before running

| Possible result | Allowed interpretation |
|---|---|
| Correct pairing has higher F1 in frozen and joint modes | Correct pairing throughout alignment helps under both specified evaluations; negative supervision is not a neutral control |
| Correct pairing has higher frozen F1, but joint F1 is similar | The frozen representations differ in usable activity information; later adaptation reduces the observed gap, without proving the mechanism |
| QA is worse for B2, but activity F1 is similar | QA corruption affects the description task without a clear activity-F1 effect in this setup |
| Correct and mismatched conditions remain similar | No clear activity advantage from correct full-history pairing is established by this control |
| Results disagree by budget, seed, or metric | Report the disagreement; do not pick the most favorable panel |

## Limitations

- Both Testing panels were inspected during earlier development: development-informed, not untouched confirmation. Only two Testing games and 23 primary handoffs; one handoff changes balanced accuracy by about 2.2 points.
- One alignment run and one donor map; three classifier seeds are not alignment replications.
- Deliberately incompatible answers are negative supervision, not a neutral no-training baseline. B versus B2 does not isolate warm-start removal.
- Correct-pair references are the previously completed, hash-locked fits (not retrained); their saved Testing predictions were re-scored by this audit and the joint ones match the final-ABC replay exactly.

## Audit recovery disclosure

The original final audit incorrectly treated the fixed `role_one_hot` buffer as a trainable parameter. The corrected audit requires every trainable parameter to change and every registered buffer to remain unchanged. All original training/execution locks and all224 completed scientific artifacts were preserved byte-for-byte. Only CPU auditing/reporting was resumed; no model was retrained, no inference rerun, and no metric, selection rule or numerical tolerance changed. Original and corrected source hashes are recorded in `outputs/experiments/b2-full-pairing-2026-11-16/recovery/audit_buffer_amendment.json` (reason: Fixed role_one_hot is a buffer, not a trainable parameter).
