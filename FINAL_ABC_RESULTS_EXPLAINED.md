# Final A/B/C results, in plain English

## The main conclusion

Our correctly aligned Qwen pipeline has the highest **mean balanced accuracy** on both original Testing budgets and the 83-event secondary panel. A stronger no-Qwen comparison narrows its advantage but does not remove it. However, shuffling the later group-QA answers has only a modest, inconsistent effect on activity classification, and mirroring the court almost removes the original advantage over NETS-style.

That is a more useful conclusion than “the model wins.” We now know more about the strength of the comparison, the limits of the alignment explanation, and an important reliability weakness.

These are final audited **Testing** results, not the preliminary Validation results discussed earlier. The run finished at 04:52 Beirut time on 15 November 2026. This explanation reads saved results only; it launches no new experiments.

## How to read the scores

There are 155 picks and 23 handoffs in the original 178-scene Testing panel. Ordinary accuracy can look good while a model misses handoffs, because picks are much more common.

**Balanced accuracy** gives equal weight to the percentage of picks found and the percentage of handoffs found. It is not the overall percentage of all scenes classified correctly.

For example, the full-data correct-Qwen model finds about 89% of picks and 87% of handoffs. Their average is about 88% balanced accuracy. NETS-style finds about 89% of picks but only 64% of handoffs, giving about 77% balanced accuracy. In counts, that is about 20 of 23 handoffs found by correct Qwen versus about 15 by NETS-style, averaged across classifier seeds.

**Macro-F1** also considers false alarms: how often a predicted handoff really is a handoff. “Found many handoffs” and “made reliable handoff predictions” are different questions.

## The original Testing comparison

The models use either 140 or all 565 Training activity labels. Every number below is a mean over classifier seeds 42, 7 and 123. The ± figures are sample standard deviations across those three runs, **not confidence intervals or independent-game uncertainty**.

| Method | 140 labels: balanced accuracy | 565 labels: balanced accuracy | 565 labels: macro-F1 |
|---|---:|---:|---:|
| Correct-pair Qwen: our main model | 74.63 ± 1.60% | 87.99 ± 2.00% | 80.28% |
| NETS-style reference | 64.99 ± 4.69% | 76.51 ± 0.65% | 73.11% |
| A: ordered movement vectors, no Qwen | 71.73 ± 3.16% | 81.63 ± 4.94% | 74.32% |
| B: Qwen with shuffled group-QA answers | 71.81 ± 8.41% | 86.04 ± 2.05% | 79.63% |
| Earlier unaligned-Qwen reference | 68.27 ± 3.88% | 82.89 ± 0.86% | 76.02% |

“Unaligned” here is the earlier component-study condition with its fixed random projector start. It is not the same as B: B inherits the individual-QA warm start and then receives shuffled group-QA supervision.

## A: does Qwen still help against a stronger no-Qwen model?

### What we changed

The earlier no-Qwen comparison averaged projected vectors. A instead keeps all nine vectors separate: offense, defense and ball at each of three times. It concatenates them and trains a classifier without passing them through Qwen.

For example, early ball movement and later defensive movement keep separate positions in A's input rather than being mixed into an average.

### What happened

- At 140 labels, correct Qwen leads A by **2.90 percentage points** in mean balanced accuracy.
- At 565 labels, correct Qwen leads by **6.36 points**.
- Correct Qwen wins **all six matched seed/budget balanced-accuracy comparisons**. This is not an all-metrics or statistical-significance claim.
- The old full-data aligned averaging bypass scored 75.05%; A scores 81.63%. The no-Qwen alternative was therefore substantially stronger when its ordered vectors were retained. The main model's mean gap shrank from 12.94 to 6.36 points.

**Interpretation:** the earlier averaging baseline was not the strongest possible alternative. Nevertheless, retaining the ordered vectors did not eliminate the main model's advantage in this evaluation.

**Limit:** A has a larger head, 36,866 parameters versus 12,290, and different effective regularization. The Qwen pathway also has a large frozen network. A still uses the correctly language-aligned projector; it is not a model with all language-related training removed. This supports the Qwen pathway relative to the specified alternative, not a proof of basketball understanding or uniquely necessary language reasoning.

## B: do the movement and text need to be correctly paired?

### What we changed

The correct model sees each movement history with its own answer. B keeps the movement and question but substitutes another history's answer from the same question family and group. The answer inventory, training count, update count and warm start stay matched. One donor map is fixed for all four passes.

Some answers remain accidentally correct: 666 of 3,000, or 22.2%. Both conditions also inherit earlier individual-QA alignment. After alignment, both receive correctly labelled activity examples during joint classifier fitting.

At the individual-fact level, 2,152 of 6,503 facts still match, or 33.1%. This is an observed residual match rate, not a calibrated chance-level estimate. The shuffle meaningfully corrupts the supervision without making every fact wrong.

### What happened

- At 140 labels: correct pairing scores 74.63%, shuffled pairing 71.81%; the exact mean gap is **2.81 points** before rounding.
- At 565 labels: 87.99% versus 86.04%; a **1.96-point gap**.
- Correct pairing wins balanced accuracy in **two of three seeds at each budget**, not all three.
- At 140 labels, shuffled pairing is much less stable across seeds: SD 8.41 points versus 1.60. But its mean macro-F1 is slightly higher, 71.72% versus 70.99%.
- At 565 labels, macro-F1 differs by only 0.65 points, 80.28% versus 79.63%.

Even within one run, metrics can disagree. At 565 labels with seed 42, correct pairing has higher balanced accuracy, while shuffled pairing has higher macro-F1 and ordinary accuracy. B should be presented as a secondary control with all metrics, not as proof that pairing is necessary.

**Interpretation:** correct pairing has a modest mean advantage in this particular comparison, but activity classification remains strong after shuffled group-QA supervision. This experiment does **not** show that correct group-stage movement-text pairing is essential, or that it explains most of the full-data advantage over NETS-style.

It also does not prove that text is irrelevant. The warm start already contains individual-movement alignment, some donor answers still match, and supervised activity fitting may compensate for corrupted group-QA alignment. There is only one alignment seed and donor map; three classifier seeds do not provide three independent alignment replications.

### What about describing the movements in words?

On the unchanged Validation questions, correct pairing improves strict factual accuracy for simple direction questions, 49.2% versus 26.8%, and simple relationship questions, 41.2% versus 33.2%. Neither condition reliably produces fully correct temporal descriptions: the strict complete-answer score is 1.2% for correct pairing and 2.4% for shuffled pairing; their temporal claim-F1 scores are approximately 36.6% and 36.9%.

So describing movement facts and classifying picks/handoffs are not interchangeable measures of success. Do not claim successful general basketball-language understanding from the classification scores.

## C1: what happened on the 83 additional real events?

These are 65 picks and 18 handoffs, with no source-frame overlap with the primary panel or each other. They are real provider-labelled events, not synthetic labels.

| Method | Secondary balanced accuracy | Secondary macro-F1 |
|---|---:|---:|
| Correct-pair Qwen | 78.42% | 75.69% |
| NETS-style | 72.76% | 70.66% |
| A: no Qwen | 73.85% | 70.95% |
| B: shuffled text | 75.23% | 73.53% |
| Unaligned Qwen | 75.85% | 72.08% |

The main model retains the highest mean balanced accuracy, ahead of NETS-style by **5.66 points**, with a positive paired gap in all three seeds. It also has the highest mean macro-F1 on this panel. Its absolute balanced accuracy is lower than on the original panel, 78.42% versus 87.99%, as is the score of every other method.

This is additional within-game event coverage, **not fresh independent-game confirmation**: all 83 events come from the same two Testing games and 67 possessions already represented in the original panel. They also use a different selection policy, allowing later events in a possession. Keep the panels separate rather than pooling them into a larger independent test sample.

The added panel contributes **zero new possessions**. Game 188630 contributes 32 picks and 9 handoffs; game 191313 contributes 33 picks and 9 handoffs. The classes remain picks and handoffs: these are additional labelled examples, not new activity categories. Provider event labels are generated by SkillCorner's automated Game Intelligence system, not independently expert-adjudicated ground truth.

## C2: are the conclusions stable when observations change?

The same 178 primary scenes are measured again after frozen, prespecified transforms. No model is retrained and predictions are not averaged into a new classifier.

| Observation condition | Correct-pair Qwen balanced accuracy | NETS-style balanced accuracy |
|---|---:|---:|
| Original | 87.99% | 76.51% |
| Mirror across the court's long axis | 83.40% | 82.30% |
| Sampling starts 40 ms later | 86.04% | 73.39% |
| Sampling starts 80 ms later | 84.59% | 73.39% |
| Constant object-position bias, sigma 0.25 ft | 87.79% | 76.92% |
| Constant object-position bias, sigma 1.0 ft | 86.69% | 75.77% |

Bias scores first average the three draw-specific metrics within each seed, then average across seeds. Offsets are constant through time for each object, preserving its displacement and velocity. These are uncalibrated sensitivity scenarios, not a measured distribution of real tracking error.

### Good news: small coordinate biases

The main model's mean balanced accuracy changes little under the small offsets and decreases by about 1.31 points at the larger scale. Its advantage over NETS-style remains around 11 points. This supports robustness to the particular constant-position-bias scenarios tested, not all forms of tracking noise.

### Qualification: timing shifts

The main model remains clearly ahead of NETS-style on average, but its own score falls by about 1.96 and 3.41 points for the two sampling shifts. It is not completely insensitive to when we sample an event.

### Biggest warning: court mirroring

Imagine reflecting every player's and the ball's path to the other side of the court. Under our stated label-inheritance assumption, a pick remains a pick and a handoff remains a handoff. That does not guarantee a mirrored history has an independently verified provider label or an identical real-world distribution.

The main model drops by **4.59 points**, while NETS-style improves by **5.80 points**. The original mean balanced-accuracy gap of **11.49 points shrinks to 1.10 points**. NETS-style slightly beats the main model in one paired seed and has slightly higher mean macro-F1 on mirrored scenes, 76.67% versus 75.99%. Shuffled-pair Qwen also has a slightly higher mean mirrored balanced accuracy, 84.10% versus 83.40%.

The main model changes its prediction for 27, 23 and 36 of the 178 mirrored scenes across the three seeds. This is evidence of court-side sensitivity, not a rounding-level difference. It does not prove the whole model is invalid or that one particular component caused the sensitivity. It does mean we cannot claim an invariant or uniformly robust advantage.

**This sensitivity is shared by every method, not a weakness unique to Qwen.** Changed predictions for seeds 42/7/123 are: NETS-style 26/15/21, A 31/37/29, B 15/30/43, and unaligned Qwen 20/29/54. The specific concern for our comparison is that our score falls while NETS-style's score rises, so the large original gap is orientation-dependent. Mirroring does not make all models fail; their scores and rankings change.

The architecture receives absolute x/y coordinates and has no reflection constraint; preprocessing normalizes the attacking basket but does not enforce equal predictions under y-reflection. Learned location patterns, team habits, handedness, and direction-specific QA features are plausible contributors, not established causal explanations. The classification prompt contains no scene-specific movement sentence, so it did not need regenerating after reflection. This geometric test is different from the numerical player-slot permutation check corrected during recovery.

## Independent finalization review

Claude Opus 5.5 independently reviewed the saved code and artifacts on 15 November 2026. It found no integrity blocker and recommended ending experiments and finalizing the course report, conditional on the course rubric. The agreed framing is: A strengthens the main comparison; B is a limited secondary alignment-stage control; C adds same-game coverage and identifies shared orientation sensitivity. The full review is saved at `outputs/research/research-directions-2026-11-14/claude_finalization_review_2026_11_15.md`. The final plain-English decision is `FINAL_RESEARCH_DECISION_2026_11_15.md`.

## What the paper can honestly say

> In a small basketball tracking evaluation, the correctly aligned frozen-Qwen pathway achieved higher mean balanced accuracy than NETS-style and an ordered no-Qwen alternative. A matched shuffled-answer control showed only a modest and inconsistent incremental benefit from correct group-QA pairing after supervised activity adaptation. Additional same-game events retained a mean advantage, while a prespecified robustness audit revealed substantial court-mirror sensitivity and greater stability to constant per-object coordinate biases.

That gives a defensible research-course contribution: a stronger baseline, a controlled alignment-stage probe, and an identified reliability limitation. It is not a claim that the algorithm is novel across all literature, that Qwen reasons about basketball, that pairing is indispensable, or that we have demonstrated generalization to new games.

## Limits and stopping point

- The primary panel contains only two Testing games and 23 handoffs. One handoff changes balanced accuracy by about 2.17 points for a single checkpoint.
- These Testing games already informed development. They are not untouched independent confirmation.
- Seeds measure classifier variation, not new games or independent alignment runs. There is no significance claim.
- Do not inflate sample size by counting transformed copies as new events. The 83 secondary events are also not independent new possessions.
- The numerical preflight correction was documented before B classifier training; model/data/optimization choices were unchanged, and completed work was preserved. It was not a response to Testing scores.
- All planned A/B/C stages and the independent audit passed. The audit replayed 6,438 saved Training/Validation predictions, 30,081 inference predictions and 750 QA generation scores. Technical audit success establishes execution integrity, not statistical significance or external validity.
- The agreed next step is consolidation and writing, not automatic retraining, augmentation, or another search for a higher score.

## Evidence

The numerical source is `outputs/classification/activity-final-abc-2026-11-14/reports/`: `metrics_seed_mean_sd.csv`, `metrics_per_seed.csv`, `paired_gaps_per_seed.csv`, `metrics_per_game.csv`, and `flips_by_true_class.json`. The original and shuffled group-QA scores come from their respective `B/complete.json` alignment records. Completion is verified by `outputs/classification/activity-final-abc-2026-11-14/completion_verification.json`. The earlier averaging bypass is the aligned-bypass condition in `QWEN_ALIGNMENT_COMPONENT_RESULTS.md` and its locked component-study Testing artifacts.
