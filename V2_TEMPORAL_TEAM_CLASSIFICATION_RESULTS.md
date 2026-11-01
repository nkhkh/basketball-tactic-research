# Temporal/team activity classification comparison

Sixteen independent branches: A/B/C new alignment models and original alignment-only V2, each with head_only, mlp_head, encoder_head and joint adaptation. All use the same565Training (450picks/115handoffs) and184Validation (135/49) scenes; six/two disjoint games. Provider picks includes pick-and-pop, not an independently verified pick-and-roll-only class. No Testing.

All models now use the same17observed timestamps in three overlapping H10windows, original encoder277 starts, team sums /5 with separate Ball, nine explicitly named temporal/group tokens, frozen Qwen3-1.7B non-thinking float32/eager, final normalized last-input hidden state2048. Thus the originalV2 reference is recomputed under matched observations/pooling/input interface; historical68.96%head-only and60.71%140label scores have different protocols and are not matched baselines. No labels/event metadata or QA numerical claims enter the LLM prefix. Ball coordinates follow the provider trajectories; Ball detection flags are false, as in the previous studies.

Head only learns a2048→2linear classifier; MLP+head learns projector/classifier; encoder+head learns the LSTM/Transformer encoder and classifier with MLP frozen; joint learns encoder/MLP/classifier. Qwen remains frozen in all cases. Independent originalencoder+selectedalignmentMLP starts, never another branch's task-tuned weights. Each alignment model has its own initial fullTraining mean/population std, shared and fixed across its four branches. Identical seed42normal(.01)/bias0head tensors and Training shuffle. Max30epochs,patience8; bestValidationBACC selects checkpoint, exact ties lower weightedCE. Patience resets only for >.001BACC gain. Effectivebatch8, initialmicro4 with preflightOOMfallback1. Adam:encoder/MLPlr1e-5,headlr.001,headL2.01,componentclip1. Classweights fromTraining only. One seed/reusedValidation: development comparison, not significance evidence. No alignment-QA/forecast preservation claim after supervised adaptation.

| Alignment start | Branch | Status | Selected/stopped epoch | Validation BACC | Picks recall | Handoff recall |
|---|---|---|---|---:|---:|---:|
| A | head_only | complete | 5/13 | 74.52% | 67.41% | 81.63% |
| A | mlp_head | complete | 6/14 | 71.91% | 78.52% | 65.31% |
| A | encoder_head | complete | 9/17 | 75.90% | 84.44% | 67.35% |
| A | joint | complete | 6/14 | 76.92% | 76.30% | 77.55% |
| B | head_only | complete | 15/23 | 75.72% | 71.85% | 79.59% |
| B | mlp_head | complete | 8/16 | 74.88% | 84.44% | 65.31% |
| B | encoder_head | complete | 6/14 | 75.71% | 80.00% | 71.43% |
| B | joint | complete | 17/25 | 81.65% | 83.70% | 79.59% |
| C | head_only | complete | 5/13 | 71.83% | 68.15% | 75.51% |
| C | mlp_head | complete | 6/14 | 75.44% | 73.33% | 77.55% |
| C | encoder_head | complete | 11/19 | 69.68% | 82.22% | 57.14% |
| C | joint | complete | 11/19 | 75.99% | 78.52% | 73.47% |
| original_v2 | head_only | complete | 6/14 | 67.01% | 66.67% | 67.35% |
| original_v2 | mlp_head | complete | 2/10 | 66.53% | 80.00% | 53.06% |
| original_v2 | encoder_head | complete | 9/17 | 70.88% | 86.67% | 55.10% |
| original_v2 | joint | complete | 6/14 | 74.13% | 82.96% | 65.31% |

**Completed: 16/16 branches.** Training job complete; saved-only audit/review remains the next step.

The highest observed score is **B joint: 81.65% Validation balanced accuracy**, versus 74.13% for originalV2 joint under the same classification layout: **+7.51 percentage points**. B joint picks recall is 83.70% and handoff recall 79.59%, with confusion matrix [[113, 22], [10, 39]] (rows truth picks/handoffs, columns prediction picks/handoffs).

With all backbones frozen, head-only scores A74.52/B75.72/C71.83 exceed originalV267.01 by7.51/8.71/4.82points. This supports the new alignment recipes for classification under the pooled temporal interface in this development study. D/time-collapse and zero/shuffle controls were not run, so the gain cannot be attributed uniquely to separate temporal windows, pooling or richer wording.

B joint also has higher BACC than originalV2 joint in both Validation games (85.57vs71.26 and78.25vs75.97). Its Training BACC is96.24vs81.65Validation, so generalization remains imperfect. This is a Validation-selected result from one alignment seed and two Validation games; multiple branches and reusedValidation limit confidence. No significance or final Testing claim. B joint is a candidate for confirmation, not an automatically promoted model.

A preserves old QA more strongly before task adaptation, while B provides the highest activity score here. C does not win the activity comparison. Weak temporal-description accuracy and stronger supervisedclassification coexist; neither proves the LLM can faithfully verbalize temporal relationships. QA/forecast retention after task adaptation has not been measured. HistoricalV1joint64.95 andNETS-only76.18 are context-dependent references, not matched baselines.

Completion audit: **PASS**, all16 independent initial encoders/MLPs, identical heads, Training-only fixed scales, best-epoch/patience rules, optimizer counters, shuffle states, frozen components, source/checkpoint hashes and all11,984saved Training/Validation predictions independently replayed without GPU inference or optimizer updates. No training process remains.

Recovery uses checkpoints every10completed updates plus epoch boundaries, including optimizer moments, shuffle, CPU/MPS RNG and selection/patience state. After process termination only, use `caffeinate -i .venv/bin/python -m src.training.activity_temporal_team_finetuning --train --resume`. Unsaved updates roll back to the saved boundary; never save an interrupted partial gradient accumulation. Verify source hashes before resuming and never start a duplicate process. Original alignment/encoder files remain preserved; task-adapted copies are separate artifacts.
