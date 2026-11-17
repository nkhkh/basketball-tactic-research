# Final results explained using all 261 real events

## Which data now counts as the final comparison?

The user confirmed that the larger panel means **178 original events plus 83 additional events**, not the 83 alone. Every final classifier in this report is scored on the same 261 distinct windows: **220 picks and 41 handoffs**. Nothing was retrained. The old and extra events remain separately reported for transparency.

This is more event coverage, but still only the same two games and already represented possessions. We changed the reporting panel after seeing previous results, so this is a disclosed post-hoc extension, not a new independent confirmation. More Testing events can make the evaluation broader without making the score higher.

## Full-data joint comparison

“Full-data” here means 565 activity-labelled Training examples. “Joint” means the movement encoder, projector and classifier learned from correct activity labels; Qwen stayed frozen. The numbers below are means of three classifier seeds, not three independent datasets.

| Model | Macro-F1 | Handoff F1 | Ordinary accuracy | Balanced accuracy |
|---|---:|---:|---:|---:|
| Correct-pair Qwen | 78.69 | 65.76 | 86.59% | 84.11% |
| NETS-style | 72.41 | 54.93 | 83.52% | 75.34% |
| A: ordered no-Qwen | 73.25 | 57.19 | 82.89% | 78.60% |
| B: group-only mismatched QA | 77.43 | 63.44 | 86.21% | 81.57% |
| Unaligned Qwen | 74.82 | 59.96 | 83.65% | 80.38% |
| B2: all-stage mismatched QA | 82.52 | 70.39 | 90.93% | 81.72% |

Macro-F1 gives equal importance to pick F1 and handoff F1. Each class F1 balances finding that action with avoiding false alarms. Ordinary accuracy counts every correctly classified event. Balanced accuracy gives equal importance to the two class recalls and does not directly penalize false alarms through precision.

## What A tells us

The correct-pair Qwen pipeline has higher average macro-F1 than the ordered no-Qwen comparison at both activity-label budgets: 70.47 versus 62.70 with 140 labels, and 78.69 versus 73.25 with 565 labels. The full-data difference is 5.45 points, calculated before rounding.

This supports the Qwen pathway over this particular ordered no-Qwen readout. It does not isolate language semantics: A retains aligned projected features, and the heads differ in width and parameter count.

## What B and B2 tell us

Original B shuffles only group QA after a correctly aligned individual-QA warm start. Correct pairing is ahead by about 1.26 mean macro-F1 points at both budgets. This remains a narrow control, not strong evidence that correct pairing is essential throughout alignment.

B2 removes that correct-QA warm start and uses incompatible answers in every QA stage. The later pick/handoff labels are still correct. B2 does **not** consistently lose:

| Evaluation | Correct-pair macro-F1 | B2 macro-F1 | Higher mean |
|---|---:|---:|---|
| Head only, 140 Training labels | 62.23 | 58.92 | Correct pairing |
| Head only, 565 Training labels | 72.42 | 70.85 | Correct pairing |
| Joint, 140 Training labels | 70.47 | 67.44 | Correct pairing |
| Joint, 565 Training labels | 78.69 | 82.52 | B2 |

“Head only” means the upstream representation stays fixed and only the classifier learns. Correct pairing has higher mean F1 in that evaluation. With joint learning and more correct activity labels, B2 instead has higher mean F1. Later activity training may compensate for the mismatched starting representation, but this experiment does not prove how.

The full-data joint F1 result is not a win in every seed: B2 is higher in two of three runs. B2 also has higher ordinary accuracy, but correct pairing has higher balanced accuracy and handoff recall. We must report the disagreement rather than choose whichever metric supports the original hypothesis.

## A concrete handoff example on the expanded panel

Across the three full-data joint runs, averaging predictions on the same 41 actual handoffs:

- Correct pairing finds **33 of 41 handoffs**, but falsely calls about **27 of the 220 picks** handoffs.
- B2 finds **28 of 41 handoffs**, but falsely calls only about **11 picks** handoffs.

These are averages across runs, not extra independent observations. Correct pairing catches more handoffs. B2 creates substantially fewer false alarms, giving it higher handoff F1 and ordinary accuracy. Therefore, there is a hit to handoff recall and balanced accuracy from mismatched QA, but not a general collapse in classification performance.

## What can be written in the research paper?

> On an expanded evaluation panel of 261 real events from two games, the correctly aligned Qwen pipeline outperformed the specified NETS-style and ordered no-Qwen baselines in mean macro-F1. Correct QA pairing improved mean frozen-representation F1 and low-label joint F1, but did not establish a consistent advantage after joint activity adaptation: the all-stage mismatched control achieved higher mean macro-F1 with 565 activity labels. Its advantage reflected fewer false-positive handoff predictions, despite lower handoff recall.

Do not claim that wrong QA generally helps, that language alignment never matters, or that correct pairing is necessary. There is only one alignment run and one donor map per condition. Classifier seeds do not resolve alignment-run variation, and the Testing games were already inspected during development.

## Coverage and verification

All 48 planned method/mode/budget/seed comparisons are complete. Both 140 and 565 Training-label budgets use the same 261-event evaluation panel. The additional events were inferred only where predictions were missing; already completed predictions were reused. All model checkpoints, scalers, heads, labels, argmax decisions and Validation-based selection rules stayed unchanged.

The CPU audit recomputed scene-level metrics and replayed classifier predictions. The independent audit also verified all original178 metrics, exact predictions and stricter head-logit parity. All 224 original B2 scientific artifacts remain byte-identical. Eleven focused CPU tests passed. Evaluation took about 6.2 minutes, plus independent checking, not a new training run.

Detailed means, SDs and tables: `EXPANDED_FINAL_RESULTS_261.md`. Full class precision/recall/F1, confusions, per-seed/per-game results, paired differences and original178/additional83 breakdowns: `outputs/experiments/expanded-final-evaluation-2026-11-17/`.

Historical C reflection/noise scores still describe the original178 panel. No new transformed-event study was executed or silently labelled as a 261-event robustness result.
