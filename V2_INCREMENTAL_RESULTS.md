# V2 full incremental non-thinking training — 28 October 2026

**COMPLETE:** all five stages,5,700 alignment updates and27 matched classifier heads finished. The user-requested pause was resumed from the verified recovery checkpoint, without repeating completed training updates. No training process or automatic continuation remains.

User authorized the complete fresh-MLP1.7B curriculum and matched classification. Thinking mode is reserved for V3. The failed numerical-text reader checks remain a recorded limitation and do not gate this experiment.

Original epoch277 encoder and Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` are frozen. Only the new seed42 MLP96→512→2048 learns. Later stages continue the preceding fixed final checkpoint, with a fresh AdamW optimizer at each stage. No learned V1 MLP weights are loaded.

| Stage | Combined Training / Validation QA | Epochs | Batch / microbatch | Learning rate | Updates |
|---|---:|---:|---:|---:|---:|
| 1: player_x | 600 / 150 | 6 | 4 / 1 | 0.0001 | 900 |
| 2: player_xy | 1200 / 300 | 4 | 4 / 1 | 5e-05 | 1200 |
| 3: player_relationships | 1800 / 450 | 4 | 6 / 1 | 5e-05 | 1200 |
| 4: ball_movement | 2400 / 600 | 4 | 8 / 1 | 1e-05 | 1200 |
| 5: player_ball | 3000 / 750 | 4 | 10 / 1 | 1e-05 | 1200 |

Every example is used once per epoch; every earlier question is retained verbatim. Question IDs, targets, donor histories and matching scopes reproduce V1 exactly. Total budget: **5,700 updates**,22epochs across stages. AdamW weight decay0.01,clip1,shuffle seed42. Final fixed epochs are used, with no Validation best-epoch selection or score-based stage exclusion.

Latest progress: stage5,epoch4, 5700/5700 updates; online Training answer-token NLL0.22063.

## Stage 1: player_x

| Family | Initial generation | Latest generation | Latest choice | Zero generation | Contrasting generation |
|---|---:|---:|---:|---:|---:|
| x_direction | 50/150 (33.33%) | 94/150 (62.67%) | 94/150 (62.67%) | 50/150 (33.33%) | 20/150 (13.33%) |

Latest complete evaluation: epoch6. Choice is summed word+EOS likelihood; generation is greedy max8. Zero and contrasting controls use the same question and interface.

| Family | Generation recall by target | Previously correct lost | Newly correct |
|---|---|---:|---:|
| x_direction | toward: 33/50; away: 30/50; unchanged: 31/50 | 17 | 61 |

Paired correctness compares this stage’s source checkpoint with the latest evaluation; net retention does not mean every old answer stayed correct. Per-game counts and invalid-word counts are saved in `metric_details.json`.

Completed 900 updates; fixed final epoch6. All four MLP tensors changed; source/backbone preservation and checkpoint reload passed.

## Stage 2: player_xy

| Family | Initial generation | Latest generation | Latest choice | Zero generation | Contrasting generation |
|---|---:|---:|---:|---:|---:|
| x_direction | 94/150 (62.67%) | 95/150 (63.33%) | 95/150 (63.33%) | 50/150 (33.33%) | 27/150 (18.00%) |
| y_direction | 50/150 (33.33%) | 90/150 (60.00%) | 90/150 (60.00%) | 50/150 (33.33%) | 30/150 (20.00%) |

Latest complete evaluation: epoch4. Choice is summed word+EOS likelihood; generation is greedy max8. Zero and contrasting controls use the same question and interface.

| Family | Generation recall by target | Previously correct lost | Newly correct |
|---|---|---:|---:|
| x_direction | toward: 26/50; away: 31/50; unchanged: 38/50 | 14 | 15 |
| y_direction | negative: 32/50; positive: 38/50; unchanged: 20/50 | 30 | 70 |

Paired correctness compares this stage’s source checkpoint with the latest evaluation; net retention does not mean every old answer stayed correct. Per-game counts and invalid-word counts are saved in `metric_details.json`.

Completed 1200 updates; fixed final epoch4. All four MLP tensors changed; source/backbone preservation and checkpoint reload passed.

## Stage 3: player_relationships

| Family | Initial generation | Latest generation | Latest choice | Zero generation | Contrasting generation |
|---|---:|---:|---:|---:|---:|
| separation | 50/150 (33.33%) | 59/150 (39.33%) | 59/150 (39.33%) | 50/150 (33.33%) | 39/150 (26.00%) |
| x_direction | 95/150 (63.33%) | 95/150 (63.33%) | 95/150 (63.33%) | 50/150 (33.33%) | 20/150 (13.33%) |
| y_direction | 90/150 (60.00%) | 114/150 (76.00%) | 114/150 (76.00%) | 50/150 (33.33%) | 21/150 (14.00%) |

Latest complete evaluation: epoch4. Choice is summed word+EOS likelihood; generation is greedy max8. Zero and contrasting controls use the same question and interface.

| Family | Generation recall by target | Previously correct lost | Newly correct |
|---|---|---:|---:|
| separation | closer: 19/50; farther: 22/50; unchanged: 18/50 | 32 | 41 |
| x_direction | toward: 39/50; away: 33/50; unchanged: 23/50 | 18 | 18 |
| y_direction | negative: 39/50; positive: 42/50; unchanged: 33/50 | 6 | 30 |

Paired correctness compares this stage’s source checkpoint with the latest evaluation; net retention does not mean every old answer stayed correct. Per-game counts and invalid-word counts are saved in `metric_details.json`.

Completed 1200 updates; fixed final epoch4. All four MLP tensors changed; source/backbone preservation and checkpoint reload passed.

## Stage 4: ball_movement

| Family | Initial generation | Latest generation | Latest choice | Zero generation | Contrasting generation |
|---|---:|---:|---:|---:|---:|
| ball_movement | 52/150 (34.67%) | 87/150 (58.00%) | 87/150 (58.00%) | 50/150 (33.33%) | 30/150 (20.00%) |
| separation | 59/150 (39.33%) | 62/150 (41.33%) | 62/150 (41.33%) | 50/150 (33.33%) | 40/150 (26.67%) |
| x_direction | 95/150 (63.33%) | 98/150 (65.33%) | 98/150 (65.33%) | 50/150 (33.33%) | 18/150 (12.00%) |
| y_direction | 114/150 (76.00%) | 109/150 (72.67%) | 109/150 (72.67%) | 50/150 (33.33%) | 23/150 (15.33%) |

Latest complete evaluation: epoch4. Choice is summed word+EOS likelihood; generation is greedy max8. Zero and contrasting controls use the same question and interface.

| Family | Generation recall by target | Previously correct lost | Newly correct |
|---|---|---:|---:|
| ball_movement | negative: 25/50; positive: 33/50; unchanged: 29/50 | 19 | 54 |
| separation | closer: 20/50; farther: 23/50; unchanged: 19/50 | 7 | 10 |
| x_direction | toward: 39/50; away: 30/50; unchanged: 29/50 | 6 | 9 |
| y_direction | negative: 33/50; positive: 40/50; unchanged: 36/50 | 10 | 5 |

Paired correctness compares this stage’s source checkpoint with the latest evaluation; net retention does not mean every old answer stayed correct. Per-game counts and invalid-word counts are saved in `metric_details.json`.

| Ball question | Initial generation | Latest generation |
|---|---:|---:|
| ball:x | 25/75 (33.33%) | 40/75 (53.33%) |
| ball:y | 27/75 (36.00%) | 47/75 (62.67%) |

Completed 1200 updates; fixed final epoch4. All four MLP tensors changed; source/backbone preservation and checkpoint reload passed.

## Stage 5: player_ball

| Family | Initial generation | Latest generation | Latest choice | Zero generation | Contrasting generation |
|---|---:|---:|---:|---:|---:|
| ball_movement | 87/150 (58.00%) | 88/150 (58.67%) | 88/150 (58.67%) | 50/150 (33.33%) | 32/150 (21.33%) |
| player_ball | 20/150 (13.33%) | 55/150 (36.67%) | 59/150 (39.33%) | 5/150 (3.33%) | 43/150 (28.67%) |
| separation | 62/150 (41.33%) | 61/150 (40.67%) | 61/150 (40.67%) | 50/150 (33.33%) | 40/150 (26.67%) |
| x_direction | 98/150 (65.33%) | 99/150 (66.00%) | 99/150 (66.00%) | 50/150 (33.33%) | 19/150 (12.67%) |
| y_direction | 109/150 (72.67%) | 115/150 (76.67%) | 115/150 (76.67%) | 50/150 (33.33%) | 19/150 (12.67%) |

Latest complete evaluation: epoch4. Choice is summed word+EOS likelihood; generation is greedy max8. Zero and contrasting controls use the same question and interface.

| Family | Generation recall by target | Previously correct lost | Newly correct |
|---|---|---:|---:|
| ball_movement | negative: 27/50; positive: 31/50; unchanged: 30/50 | 9 | 10 |
| player_ball | closer: 25/50; farther: 12/50; unchanged: 18/50 | 12 | 47 |
| separation | closer: 16/50; farther: 27/50; unchanged: 18/50 | 10 | 9 |
| x_direction | toward: 39/50; away: 31/50; unchanged: 29/50 | 3 | 4 |
| y_direction | negative: 38/50; positive: 42/50; unchanged: 35/50 | 2 | 8 |

Paired correctness compares this stage’s source checkpoint with the latest evaluation; net retention does not mean every old answer stayed correct. Per-game counts and invalid-word counts are saved in `metric_details.json`.

| Ball question | Initial generation | Latest generation |
|---|---:|---:|
| ball:x | 40/75 (53.33%) | 44/75 (58.67%) |
| ball:y | 47/75 (62.67%) | 44/75 (58.67%) |

Completed 1200 updates; fixed final epoch4. All four MLP tensors changed; source/backbone preservation and checkpoint reload passed.

## Matched activity classification

Only classifier heads learned: exact existing140-label subsets42/7/123,8fixed epochs/144updates,Adam0.001,L2.01,clip1. Own selected-Training normalization and weights; encoder/MLP/LLM frozen. All branches receive A1–A5,D1–D5,Ball in the same order. No QA-based exclusions, Validation model selection or extra label fractions.

| Matching QA scope | 0.6B mean BACC | 1.7B subset42 | subset7 | subset123 | 1.7B mean ± subset SD | Difference |
|---|---:|---:|---:|---:|---:|---:|
| player_relationships | 59.13% | 65.90% | 54.50% | 53.01% | 57.80 ± 7.05% | -1.33pp |
| ball_movement | 56.72% | 65.16% | 58.95% | 50.41% | 58.17 ± 7.41% | +1.45pp |
| player_ball | 58.17% | 68.96% | 60.25% | 52.91% | 60.71 ± 8.03% | +2.53pp |

| Matching scope | Paired BACC differences, seeds42/7/123 | Subsets improved |
|---|---|---:|
| player_relationships | +8.24pp, -5.09pp, -7.14pp | 1/3 |
| ball_movement | +5.56pp, +1.77pp, -2.97pp | 2/3 |
| player_ball | +7.97pp, +2.79pp, -3.16pp | 2/3 |

| 1.7B before/after-Qwen diagnostic | Before-Qwen pool | After-Qwen pool |
|---|---:|---:|
| v2_stage3 | 54.74% | 55.48% |
| v2_stage4 | 55.42% | 57.61% |
| v2_stage5 | 54.12% | 53.69% |

Primary heads have1024/2048 inputs for0.6B/1.7B; pooled heads3072/6144. Initialization RULE/seed is matched; different dimensions prevent identical tensors. This changes backbone, projector and head capacity, and is not a pure parameter-count causal experiment. 

Existing same-subset geometry and movement+Ball controls, historical ten-player V1 reference, per-game/class results and all head coefficients/predictions remain in the saved classification JSON/artifacts.

| Existing control, same140-label subsets | Mean Validation BACC |
|---|---:|
| Historical ten-player V1 | 63.42% |
| geometry | 72.83% |
| movement_pool_ball | 57.81% |

These existing geometry/movement controls share scenes/subsets but retain their earlier fixed fitting method, which differs from the Adam neural heads. Differences across three reused label subsets are descriptive, not significance tests.

## Interpretation

The full player–Ball scope reaches 60.71% mean balanced accuracy, +2.53 percentage points versus matching V1, with improvement on 2/3 label subsets. Its subset standard deviation is 8.03 points. This is a modest mean gain with substantial subset dependence, not consistent evidence that a larger model is better.

Within V2, adding the Ball and player–Ball stages changes the mean by +2.90 points versus the player-relationship scope. QA and classification must be assessed separately: the final player–Ball generated-answer accuracy is only 36.67%, despite the higher mean activity result. One alignment seed and reused Validation limit generalization claims. Thinking remains a future V3 experiment; no V3 run was started.

## Scope and limits

One MLP initialization seed; three activity label-subset seeds, not three independent alignments. Validation is reused development data. QA targets use only10observed frames/1.08seconds and recorded coordinates, including extrapolated Ball positions. No future frames/activity metadata in QA; no possession/pass claims. Better QA alone is not activity benefit. Reader failures remain an empirical limitation, not a reason to hide later stages. No Testing, downloads, model promotion, thinking, or V3 execution. Online Training NLL is averaged during updates, not a fixed post-training evaluation.
