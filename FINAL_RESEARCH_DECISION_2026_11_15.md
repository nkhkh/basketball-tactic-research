# Final research decision — 15 November 2026

## Decision: finalize the course research now

After checking the saved results and obtaining an independent Claude Opus 5.5 review, we recommend **ending experiments and completing the course paper**. There is no identified integrity failure that requires more training. All planned A/B/C stages and the independent audit passed.

This is a recommendation for the stated master's-level research-course project, not a guarantee of a grade, publication, or methodological novelty. The instructor's rubric remains authoritative. The contribution should be an empirical evaluation with controlled comparisons and a robustness diagnosis, not a claim that we invented an entirely new method or proved language reasoning.

The evidence has mixed outcomes. That is acceptable: a controlled experiment does not need a large positive effect to be informative.

## What each experiment contributes

- **A is part of the main evidence:** a stronger ordered no-Qwen alternative narrows, but does not erase, the correctly aligned Qwen pathway's mean balanced-accuracy advantage. Head capacity and effective regularization still differ, so A does not isolate language semantics.
- **B is a secondary, exploratory control:** it tests the extra benefit of correct group-QA answer pairing after an already aligned warm start and subsequent supervised activity training. The small, seed-inconsistent difference is the finding. Do not sell it as proof that pairing is essential, and do not hide it.
- **C1 is secondary same-game event evaluation:** the model retains a smaller advantage on additional real provider-labelled events. It adds coverage, not independent games or possessions.
- **C2 is a robustness audit:** every method is sensitive to reflection. The main-versus-NETS gap depends substantially on court orientation. This is an empirical limitation to report, not something that must be repaired before the course study is valid.

## C1: what did the model do on the additional labels?

“Additional labels” means more examples of the same two classes, **pick** and **handoff**. It does not mean adding new activity categories, training on the Testing examples, or finding new games.

We evaluated 83 extra events: **65 picks and 18 handoffs**. None shares source frames with the original panel or with another extra event. However, they come from the same two Testing games and 67 already represented possessions: **zero new games and zero new possessions**. One game contributes 32 picks/9 handoffs; the other contributes 33 picks/9 handoffs.

| Method | Additional-event balanced accuracy | Additional-event macro-F1 |
|---|---:|---:|
| Correct-pair Qwen | 78.42% | 75.69% |
| NETS-style | 72.76% | 70.66% |
| A: no Qwen | 73.85% | 70.95% |
| B: shuffled text | 75.23% | 73.53% |
| Unaligned Qwen reference | 75.85% | 72.08% |

All entries are means across three classifier seeds. The main model has the highest mean balanced accuracy and macro-F1 in this panel. It beats NETS-style in balanced accuracy in each of the three paired seeds.

In everyday terms, averaged across runs, the main model correctly finds:

- **55 of 65 picks**, or 84.62%.
- **13 of 18 handoffs**, or 72.22%.
- About **68 of 83 events overall**, or 81.93% ordinary accuracy.

Balanced accuracy is lower, 78.42%, because it gives equal weight to the pick and handoff recognition rates instead of allowing the more common picks to dominate. NETS-style finds about 53.7 of 65 picks and 11.3 of 18 handoffs on average.

The main model's score is lower than its original-panel score. These extra events use a different selection policy, including later events within possessions, so this difference is not a controlled causal estimate of generalization loss. The valid claim is a smaller advantage on additional same-game events. Labels are produced by the provider's automated Game Intelligence system; they are not independent expert adjudications.

## B: the exact process, without confusing the two kinds of labels

### Step 1: give both conditions the same starting model

The projector already learned earlier individual-player movement QA. Both conditions inherit exactly that same warm start. We are not comparing all language training against no language training.

### Step 2: change only the answers in group-movement QA

An actual saved example is:

> Question: “In the middle window, what is the net y-direction of the Ball?”
>
> Correct answer: “The Ball moves in the positive y direction.”
>
> B's substituted answer: “The Ball moves in the negative y direction.”

Both conditions receive the recipient scene's same movement and question. B substitutes only an answer from a different history in the same question family and group. The donor assignment is one-to-one, fixed across all four passes, and never takes an answer from the same history.

Both use 3,000 QA examples, four passes and 2,000 updates. **Only the small projector learns in this step; the movement encoder and Qwen are frozen.** The correctly paired Validation questions are unchanged. The final alignment checkpoint is fixed at pass four, not selected for the best activity score.

The shuffle is not perfect corruption: 22.2% of answer strings and 33.1% of individual facts still match by accident. These are measured residual-match rates, not a calibrated chance baseline.

### Step 3: train the activity classifier with correct labels in BOTH conditions

Both conditions then learn to distinguish picks from handoffs using the same correct provider activity labels: 140 or 565 Training examples, each repeated with three classifier seeds. The encoder, projector and classifier learn jointly; Qwen stays frozen. The same Validation selection rules apply.

**The pick/handoff labels were never shuffled. Only the earlier movement-description answers were shuffled.**

### What B tells us, and why the effect can be small

At full Training data, correct pairing scores 87.99% balanced accuracy and B scores 86.04%. Correct pairing wins two of three seeds, not all three; the mean macro-F1 gap is only 0.65 points. At the smaller budget, B is more variable and has slightly higher mean macro-F1 despite lower mean balanced accuracy.

This is a valid but narrow intervention: **how much does correct pairing in this later QA stage add to the final supervised classifier?** The answer here is a modest mean benefit, inconsistent across seeds and metrics.

Plausible explanations include the already aligned warm start, later supervised training compensating for the corrupted projector, residual correct answers, and the possibility that the QA facts do not target everything needed for pick/handoff classification. These mechanisms are not established by the experiment. There is one alignment seed and one donor map, so classifier seeds do not make this three independent alignment studies.

Present B as a secondary control, not the central reason the method works. A small or inconclusive effect is not a reason to replace the experiment after seeing its results.

## C2: why mirroring changes performance

### What exactly was mirrored

Every player's and the ball's y coordinate changes sign. The attack stays toward the same negative-x basket. Time, team membership and x coordinates stay unchanged. The class definitions do not mention court side, so inheriting the pick/handoff label is a stated geometric assumption. The provider did not independently annotate the reflected history.

### What we know

The model sees absolute x/y coordinates. Its architecture does not force a reflected play to receive the same prediction, and Training contains no mirror-augmentation step. The fixed classification prompt contains no scene-specific directional sentence that would need changing.

The original/mirrored balanced accuracies are:

- Main model: **87.99% / 83.40%**.
- NETS-style: **76.51% / 82.30%**.
- B: **86.04% / 84.10%**.

The main model's mirrored score remains reasonable. What mostly disappears is its large advantage over NETS-style: 11.49 points becomes 1.10 points. This happens both because our model falls and because NETS-style improves.

Every method changes predictions under reflection. For seeds 42/7/123, the numbers of changed predictions out of 178 are: main 27/23/36; NETS-style 26/15/21; A 31/37/29; B 15/30/43; unaligned Qwen 20/29/54. This is not a Qwen-only failure.

### What might explain the changes

The models may learn location and court-side patterns as well as action motion. Real teams can favor particular sides, and handedness can make the reflected trajectories less typical. Directional QA could also encourage features that distinguish positive from negative y. These are plausible explanations, not proven causes of the observed score changes.

The defensible conclusion is **shared reflection sensitivity and orientation-dependent rankings**, not “the mirrored examples do not work,” “Qwen is broken,” or “we proved the model memorizes court side.” Do not equate this with the earlier numerical player-slot permutation check: reflecting coordinates changes the model input in a different way.

## Final paper framing

Suggested scope/title:

> Evaluating a Language-Aligned Movement Pipeline for Basketball Activity Classification: Baselines, Pairing Controls, and Robustness

Defensible conclusion:

> In this small, development-informed basketball evaluation, the correctly aligned Qwen pathway achieved higher mean balanced accuracy than NETS-style and an ordered no-Qwen alternative. Correct group-QA pairing provided only a modest, seed-inconsistent incremental benefit after earlier alignment and supervised activity fitting. Additional same-game events preserved a smaller advantage, while a prespecified audit exposed reflection sensitivity across all methods and a substantial reduction of the main model's advantage under mirroring.

Avoid claims of novel algorithm design, essential language semantics, invariant superiority, significance, or confirmation on new games.

## What remains: writing only

1. Describe the question and the adapted NETS-style baseline accurately; do not call it an exact reproduction of the published architecture.
2. Show the three-stage pipeline and separate movement-QA answers from activity labels.
3. Report primary/A results, B as a secondary control, C1 separately, and C2 as a robustness audit. Include balanced accuracy, macro-F1, class recalls and the classifier-seed SDs.
4. State the main limits: two Testing games, 23 primary handoffs, development-informed Testing, automated provider labels, one alignment/shuffle seed, no new C1 possessions, inherited mirror labels, and uncalibrated offsets. Seeds are not new games; SDs are not confidence intervals; one primary handoff moves balanced accuracy by about 2.17 points.
5. Include the documented recovery amendment and the successful independent audit. Do not edit the frozen experimental protocols to change their historical status notes.
6. Submit the course report according to its rubric. No additional model training, augmentation, threshold tuning or search for favorable transformations is recommended or authorized by this finalization decision.

The independent Claude review is preserved in `outputs/research/research-directions-2026-11-14/claude_finalization_review_2026_11_15.md`. The detailed numbers and original audit references are in `FINAL_ABC_RESULTS_EXPLAINED.md`.
