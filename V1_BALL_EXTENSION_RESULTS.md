# V1 cumulative Ball alignment extension — 28 October 2026

**Outcome:** stage 1 improved Ball QA by 20 percentage points and passed the declared QA review. Stage 2 retained earlier skills but its player–Ball gains did not pass the declared gain/input-control criteria. The stage-1 activity comparison did not improve mean Validation balanced accuracy: 59.13% → 56.72% (-2.41 points). Better Ball QA did not establish downstream benefit.
Stage 2 is now included by explicit user request: mean activity balanced accuracy 58.17% (+1.45 points vs stage 1; -0.96 vs original V1 with the same Ball input). It improves over stage 1 but does not exceed the original V1 mean. Its earlier QA review is unchanged.


Original epoch-277 encoder and Qwen3-0.6B stay frozen. Only a separate original-V1 MLP copy learns. The original non-thinking interface and word answers are retained. All earlier questions remain in each stage.

Four fixed epochs per stage, 1,200 updates, AdamW lr 1e-5, weight decay 0.01, clip 1, seed 42. Every Training example occurs once per epoch, with two questions per family in each effective batch. Microbatch is one. Checkpoint selection is the final fourth epoch; Validation does not select an epoch.

## Stage 1: Ball x/y

2400 Training / 600 Validation QA. Non-training preflight passed; 3000 histories/targets matched prepared source coordinates, including float32 labels.

The encoder sees ten observed frames (1.08 seconds). The same MLP maps each queried object separately; Ball questions use its one vector, while player–Ball questions use two separately named vectors. Coordinate numbers calculate targets outside Qwen and are never inserted into embedding prompts.

Example Training question (`114086:3817:h10`): Compare Ball's final and initial x coordinates in this observed window. Answer only negative, positive, or unchanged: negative means net x decreases by more than 1 foot; positive means it increases by more than 1 foot; unchanged means the absolute net x change is at most 0.5 feet. Target: **negative**.

Its recorded endpoint measurement is -29.056 → -39.657 feet. These numbers appear in this explanatory report, not in the embedding prompt.

| Completed epoch | Updates | Online Training answer-token NLL |
|---|---:|---:|
| 1 | 300 | 0.29196 |
| 2 | 600 | 0.26565 |
| 3 | 900 | 0.24975 |
| 4 | 1200 | 0.24154 |

Training NLL averages losses encountered during updates; it is not a frozen final-checkpoint Training evaluation.

| Family | Initial generation | Latest generation | Initial choice | Latest choice | Latest zero generation | Latest contrasting generation |
|---|---:|---:|---:|---:|---:|---:|
| ball_movement | 52/150 (34.67%) | 82/150 (54.67%) | 52/150 (34.67%) | 82/150 (54.67%) | 50/150 (33.33%) | 34/150 (22.67%) |
| separation | 63/150 (42.00%) | 64/150 (42.67%) | 64/150 (42.67%) | 64/150 (42.67%) | 50/150 (33.33%) | 42/150 (28.00%) |
| x_direction | 97/150 (64.67%) | 102/150 (68.00%) | 97/150 (64.67%) | 103/150 (68.67%) | 50/150 (33.33%) | 18/150 (12.00%) |
| y_direction | 105/150 (70.00%) | 113/150 (75.33%) | 105/150 (70.00%) | 113/150 (75.33%) | 50/150 (33.33%) | 24/150 (16.00%) |

Latest saved evaluation: **epoch4**. Choice means summed answer-plus-EOS log probability; generation is greedy with at most eight new tokens. These are separate metrics.

| New question | Initial generation | Latest generation | Latest choice |
|---|---:|---:|---:|
| ball:x | 25/75 (33.33%) | 37/75 (49.33%) | 37/75 (49.33%) |
| ball:y | 27/75 (36.00%) | 45/75 (60.00%) | 45/75 (60.00%) |

All class recalls, confusion counts, paired old-answer losses/gains and per-game scores are saved in each stage’s `metric_details.json` and evaluation JSON files.

| Family | Generation recall by target word |
|---|---|
| ball_movement | negative: 21/50; positive: 28/50; unchanged: 33/50 |
| separation | closer: 19/50; farther: 19/50; unchanged: 26/50 |
| x_direction | toward: 38/50; away: 31/50; unchanged: 33/50 |
| y_direction | negative: 30/50; positive: 43/50; unchanged: 40/50 |

| Old family | Previously correct retained | Previously correct lost | New correct |
|---|---:|---:|---:|
| separation | 52 | 11 | 12 |
| x_direction | 91 | 6 | 11 |
| y_direction | 93 | 12 | 20 |

Completed in 42.1 minutes, 1,200 updates. Source originals and frozen backbones passed preservation checks. Final checkpoint SHA256: `842b8413b3b51f147748885b263266324e0bb3b89a60b243fb752fbed427f4b9`.

Elapsed time includes feature extraction, preflight, initial and per-epoch evaluations. Saved AdamW state has exactly 1,200 steps for each of the four MLP tensors, confirming the per-stage optimizer budget.

Stage-1 review: **PASS**.

Review accepted stage1 for stage2.

Review requires old-family declines no greater than 5 percentage points, new gain of 10 points (with the specified high-initial-score exception), and 10 points above both input controls, for generation and choice. These are development heuristics.

Generation Ball: 34.67% → 54.67%; gain +20.00 points; zero 33.33%, contrasting 22.67%.

Choice Ball: 34.67% → 54.67%; gain +20.00 points; zero 33.33%, contrasting 22.67%.

![Validation curves](outputs/alignment/alignment-v1-ball-old-interface-2026-10-28/stage1/validation_curve.png)

## Stage 2: player–Ball distance change

3000 Training / 750 Validation QA. Non-training preflight passed; 3750 histories/targets matched prepared source coordinates, including float32 labels.

The encoder sees ten observed frames (1.08 seconds). The same MLP maps each queried object separately; Ball questions use its one vector, while player–Ball questions use two separately named vectors. Coordinate numbers calculate targets outside Qwen and are never inserted into embedding prompts.

Example Training question (`114169:94687:h10`): Compare the planar distance between A1 and Ball at the end versus the start of this observed window. Answer only closer, farther, or unchanged: closer means a decrease of more than 1 foot; farther means an increase of more than 1 foot; unchanged means the absolute change is at most 0.5 feet. Target: **closer**.

Its recorded endpoint measurement is 38.527 → 31.868 feet. These numbers appear in this explanatory report, not in the embedding prompt.

| Completed epoch | Updates | Online Training answer-token NLL |
|---|---:|---:|
| 1 | 300 | 0.32025 |
| 2 | 600 | 0.28656 |
| 3 | 900 | 0.27313 |
| 4 | 1200 | 0.26084 |

Training NLL averages losses encountered during updates; it is not a frozen final-checkpoint Training evaluation.

| Family | Initial generation | Latest generation | Initial choice | Latest choice | Latest zero generation | Latest contrasting generation |
|---|---:|---:|---:|---:|---:|---:|
| ball_movement | 82/150 (54.67%) | 83/150 (55.33%) | 82/150 (54.67%) | 83/150 (55.33%) | 50/150 (33.33%) | 33/150 (22.00%) |
| player_ball | 51/150 (34.00%) | 64/150 (42.67%) | 51/150 (34.00%) | 63/150 (42.00%) | 50/150 (33.33%) | 37/150 (24.67%) |
| separation | 64/150 (42.67%) | 71/150 (47.33%) | 64/150 (42.67%) | 71/150 (47.33%) | 50/150 (33.33%) | 42/150 (28.00%) |
| x_direction | 102/150 (68.00%) | 101/150 (67.33%) | 103/150 (68.67%) | 102/150 (68.00%) | 50/150 (33.33%) | 19/150 (12.67%) |
| y_direction | 113/150 (75.33%) | 117/150 (78.00%) | 113/150 (75.33%) | 117/150 (78.00%) | 50/150 (33.33%) | 18/150 (12.00%) |

Latest saved evaluation: **epoch4**. Choice means summed answer-plus-EOS log probability; generation is greedy with at most eight new tokens. These are separate metrics.

| New question | Initial generation | Latest generation | Latest choice |
|---|---:|---:|---:|
| ball:x | 37/75 (49.33%) | 39/75 (52.00%) | 39/75 (52.00%) |
| ball:y | 45/75 (60.00%) | 44/75 (58.67%) | 44/75 (58.67%) |
| player_ball:A1 | 6/15 (40.00%) | 6/15 (40.00%) | 6/15 (40.00%) |
| player_ball:A2 | 5/15 (33.33%) | 6/15 (40.00%) | 6/15 (40.00%) |
| player_ball:A3 | 5/15 (33.33%) | 9/15 (60.00%) | 9/15 (60.00%) |
| player_ball:A4 | 5/15 (33.33%) | 4/15 (26.67%) | 4/15 (26.67%) |
| player_ball:A5 | 4/15 (26.67%) | 6/15 (40.00%) | 6/15 (40.00%) |
| player_ball:D1 | 5/15 (33.33%) | 3/15 (20.00%) | 2/15 (13.33%) |
| player_ball:D2 | 5/15 (33.33%) | 8/15 (53.33%) | 8/15 (53.33%) |
| player_ball:D3 | 5/15 (33.33%) | 7/15 (46.67%) | 7/15 (46.67%) |
| player_ball:D4 | 6/15 (40.00%) | 7/15 (46.67%) | 7/15 (46.67%) |
| player_ball:D5 | 5/15 (33.33%) | 8/15 (53.33%) | 8/15 (53.33%) |

All class recalls, confusion counts, paired old-answer losses/gains and per-game scores are saved in each stage’s `metric_details.json` and evaluation JSON files.

| Family | Generation recall by target word |
|---|---|
| ball_movement | negative: 22/50; positive: 28/50; unchanged: 33/50 |
| player_ball | closer: 23/50; farther: 13/50; unchanged: 28/50 |
| separation | closer: 20/50; farther: 25/50; unchanged: 26/50 |
| x_direction | toward: 39/50; away: 32/50; unchanged: 30/50 |
| y_direction | negative: 38/50; positive: 43/50; unchanged: 36/50 |

| Old family | Previously correct retained | Previously correct lost | New correct |
|---|---:|---:|---:|
| ball_movement | 75 | 7 | 8 |
| separation | 61 | 3 | 10 |
| x_direction | 97 | 5 | 4 |
| y_direction | 108 | 5 | 9 |

Completed in 54.0 minutes, 1,200 updates. Source originals and frozen backbones passed preservation checks. Final checkpoint SHA256: `3beb8777a799e8774c4dad5bfd6f9a14d33403976d4de875794ee42463bb9f78`.

Elapsed time includes feature extraction, preflight, initial and per-epoch evaluations. Saved AdamW state has exactly 1,200 steps for each of the four MLP tensors, confirming the per-stage optimizer budget.

Stage-2 review: **FAIL**. The same retention, new-gain and input-control criteria are applied to the added player–Ball family, including retention of Ball movement. See `stage2/review.json` for each criterion.

Generation player–Ball: 34.00% → 42.67%; gain +8.67 points; zero 33.33%, contrasting 24.67%. Old-family retention passed: True.

Choice player–Ball: 34.00% → 42.00%; gain +8.00 points; zero 33.33%, contrasting 24.67%. Old-family retention passed: True.

![Validation curves](outputs/alignment/alignment-v1-ball-old-interface-2026-10-28/stage2/validation_curve.png)

## Frozen-head activity comparison

Only classifier heads learn here. The encoder, MLP and Qwen are frozen. All new branches receive A1–A5, D1–D5, then an explicit Ball vector in the same order. Each uses the exact existing 140-label subsets, seeds 42/7/123, head initialization, Training-only scaling rule, eight fixed epochs and 144 updates. No Validation model/threshold selection.

Training scope: original V1 learned player movement and player–player distance; stage 1 adds Ball x/y QA; stage 2 additionally adds player–Ball distance QA. Both extension stages retain all earlier questions. All classification rows below receive the same explicit Ball vector, including original V1.

| Primary readout: final Qwen input state | Subset 42 | Subset 7 | Subset 123 | Mean ± subset SD |
|---|---:|---:|---:|---:|
| original_v1 + Ball | 57.66% | 59.59% | 60.14% | 59.13 ± 1.31% |
| stage1 + Ball | 59.60% | 57.18% | 53.38% | 56.72 ± 3.14% |
| stage2 + Ball | 60.98% | 57.46% | 56.07% | 58.17 ± 2.53% |

| Existing reference/control on the same label subsets | Mean Validation balanced accuracy |
|---|---:|
| Historical V1, ten players | 63.42% |
| geometry | 72.83% |
| movement_pool_ball | 57.81% |

The primary readout uses the same exact 1,024-input initial head tensors across branches. Existing movement+ball and geometry controls retain their earlier fixed fitting procedure; they share subsets but use a different optimizer from the neural heads.

| Before/after Qwen diagnostic (same explicit Ball access) | Before-Qwen pool | After-Qwen pool |
|---|---:|---:|
| original_v1 | 56.35% | 51.28% |
| stage1 | 55.88% | 52.89% |
| stage2 | 57.15% | 50.20% |

Both pooled diagnostics concatenate attacker sum, defender sum and Ball (3,072 inputs), with the same head initialization rule/seed and fixed fitting procedure. Their heads have more parameters than the 1,024-input primary head; compare matching readouts. Qwen is causal and order-sensitive; this is feature accessibility under a fixed readout, not proof that information is destroyed.

All saved head predictions/accuracy/recalls/confusions were reconstructed from saved coefficients and features. Class recalls and per-game results are in the classification results JSON. The three seeds vary label subsets, not backbone/MLP initialization. This is reused development Validation, not an independent benchmark.

Stage 2 is included at the user’s explicit request despite its earlier QA heuristic failure. This directly tests activity performance; it does not change the recorded QA review. Original V1 and stage-1 features and 18 head fits are reused unchanged. Nine new stage-2 heads (three readouts × three label subsets) complete the comparison.

## Decision

Preserve original V1 as the research reference. Keep stage 1 as a Ball-QA candidate and stage 2 as a recorded partial relationship-learning result; neither replaces the original model. Stage 2 was directly evaluated at the user’s request despite its QA heuristic failure. No extra alignment epochs, Validation-selected checkpoint, larger model, or V2 training was launched. The separate fresh-MLP V2 plan remains for later review.

## Interpretation and limits

This evaluates coordinate-derived questions over the ten observed frames. Ball coordinates may be extrapolated. Each selected encoder context vector can contain information from the whole observed scene. Nearest-player or distance changes do not establish possession, a pass, or a handoff. No activity labels or future frames occur in QA. No Testing, downloads, thinking branch, or model promotion was used.

Validation is reused development data, with one MLP seed. Improved QA does not establish improved activity recognition. Additional QA and additional optimization change together, so this does not isolate the effect of Ball question content. The planned frozen-head classification comparison is conditional on accepted alignment stages and uses the existing 140-label subsets (42/7/123), matched explicit Ball access/order, and movement+ball/geometry controls. No classification result should be inferred from QA accuracy.
