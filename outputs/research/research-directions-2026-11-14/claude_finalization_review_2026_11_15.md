# Independent Claude review — 15 November 2026

Model: Claude Opus 5.5. Read-only review of saved code and audited artifacts; no new experiments.

The review below is preserved verbatim. Parent clarification: its description of the observed 33.1% fact agreement as approximately chance is not a calibrated chance-baseline analysis. Our final conclusion uses 33.1% only as the measured residual match rate. Exact numerical comparisons are taken from the audited CSVs.

---

# Final A/B/C results: independent review

I only read saved files. I ran no models, inference or training, edited nothing and committed nothing. Every number below is one I checked in the audited CSVs and JSON files. **There is no integrity failure that would stop you drawing conclusions, so additional training should stop.** `completion_verification.json` is `PASS`, the shuffled-answer map for B checks out as a proper one-to-one swap, and the parent report's numbers match the artifacts.

---

## 1. Are the results enough for the course?

**Conditional answer: yes, for a master's-level research course, provided the write-up is honest about its limits.** I can't see the rubric, and none of this guarantees novelty, a grade or publication.

The study has what course examiners usually look for:
- A clear question.
- A matched baseline (NETS-style) and a stronger no-Qwen alternative (A).
- A deliberate check on whether correct text pairing matters (B).
- A robustness audit that was fixed in advance and turned up a real weakness (C2).
- Selections locked on Validation before Testing, plus an independent audit.

The main weakness is not B. It is the small Testing set: two games, 23 handoffs, and games that had already informed development. The write-up has to say this plainly. That is a limitation to state, not a reason to run more experiments.

---

## 2. What B is, exactly

### The pipeline, step by step

1. **Starting point (shared with the main model).** The frozen movement encoder (epoch 277) and frozen Qwen3-1.7B. The small projector (96→512→2048) comes from the earlier individual-player QA alignment checkpoint (`stage5/epoch4.pt`, sha `eb4af…`). Both the main model and B start from this same checkpoint.
2. **Group-QA stage. This is the only step where B differs.**
   - Each Training example is one movement history, summarised as nine vectors (offense, defense and ball, at Earlier, Middle and Later), a question, and a coordinate-derived answer. An example answer is "The Ball moves in the positive x direction."
   - There are 3,000 such examples. Training runs 4 passes, 2,000 updates, AdamW at 5e-5, seed 42. Only the projector learns.
   - **Main model:** each history gets its own answer.
   - **B:** each history keeps its own movement and question, but gets the answer of a *different history* from the same module and question family. One fixed swap map (seed 4242) is used for all four passes.
   - The pool of answers, the number of examples, the update count, the order and the exposure are all identical to the main model.
   - I checked `donor_summary.json`:
     - 666 of 3,000 swapped answers happen to equal the true one (22.2%).
     - 2,152 of 6,503 individual facts match (33.1%). That is about chance for three-way answers, so the corruption is effective.
     - No history receives its own answer, and no answer comes from the same history.
     - In 1,225 rows the question wording differs from the donor's, e.g. it asks about a different time window. I checked examples: the G1/G2 answers never name the window, so the swapped text is still grammatical. It is just usually false.
   - Validation is not shuffled. The checkpoint is fixed at pass 4, with no best-epoch choice.
3. **Activity stage, identical for every method.** This is the pick-versus-handoff classifier.
   - It is fitted jointly: encoder, projector and a 6144→2 head all learn, and Qwen stays frozen.
   - It uses the *correct* provider pick/handoff labels: 140 or 565 Training labels, seeds 42/7/123, with the same subsets, scaling and selection rules.

**Keep the two kinds of supervision separate:**
- **QA answers** are movement-fact sentences. Only these were shuffled, and only in step 2.
- **Pick/handoff labels** are the activity classes. They were never corrupted.

### Finding

Correct pairing gives a small mean advantage that is not consistent across seeds:

| Labels | Balanced accuracy, main vs B | Seeds where main wins | Macro-F1, main vs B |
|---|---|---|---|
| 140 | 74.63 vs 71.81 | 2 of 3 | 70.99 vs 71.72 (B higher) |
| 565 | 87.99 vs 86.04 | 2 of 3 | 80.28 vs 79.63 |

One per-seed detail the report doesn't state: at 565 labels with seed 42, main wins balanced accuracy by 2.41 points but **loses** macro-F1 by 2.09 and accuracy by 2.25. So the metrics disagree even within one seed.

On the QA task itself, correct pairing is clearly better:
- Simple direction questions (G1): 49.2% vs 26.8%.
- Relationship questions (G2): 41.2% vs 33.2%.

So the projector did learn something from correct answers. That learning just barely shows up in activity classification.

### Is B weak or invalid?

**Neither. It is informative, and its result is a modest effect.**

What B actually measures is: *"after individual-QA warm-start and full supervised activity fine-tuning, how much does correct group-QA pairing add?"* The answer is: a little, inconsistently.

It is **not**:
- a test of alignment from scratch;
- a test of "language versus no language";
- a test of whether text matters at all.

I found no design flaw. The narrow question is a property of the design, not an error. It cannot be treated as replicated, though: there is one alignment seed and one swap map.

**Possible reasons for the small gap. These are plausible, not established:**
- The individual-QA warm start already carries movement-to-language alignment.
- Joint activity fitting retrains the projector and may override the group-QA stage.
- 22% of swapped answers are still correct.
- Two-class pick/handoff recognition may depend on features that the QA facts don't target.

**How to present it:** report it in full as a *secondary, exploratory control* with its own table. Say in the abstract that correct pairing showed only a modest, inconsistent added benefit. Do not drop it from the paper.

---

## 3. C1: the 83 additional events

I checked `panel.json` directly:
- 83 events: 65 picks and 18 handoffs.
- By game: 188630 has 32 picks and 9 handoffs; 191313 has 33 picks and 9 handoffs.
- They come from 67 possessions, and **all 67 already appear in the primary panel** (0 new possessions).
- They are chosen greedily in time order, with no frame overlap with the primary panel or with each other. This is a different rule from the primary panel, which takes the earliest event in each possession. So the added set includes later events within a possession.
- No model was fitted to them.
- The labels come from the provider's automated model ("Game Intelligence", per `PRIMER.md`), not from expert adjudication. That applies to the primary labels too.

**Scores (mean over seeds):**

| Method | Balanced accuracy | Macro-F1 | Pick recall | Handoff recall |
|---|---|---|---|---|
| Main | 78.42 | 75.69 | 84.62 | 72.22 (≈13 of 18) |
| NETS-style | 72.76 | 70.66 | 82.56 | 62.96 (≈11.3 of 18) |

- Main minus NETS, per seed: +7.39, +2.78 and +6.79. All three are positive.
- Main by game: 77.1 / 75.5 / 78.0 on 188630 and 84.3 / 73.2 / 82.3 on 191313, across the three seeds.
- One handoff out of 18 moves handoff recall by 5.6 points.

**What you can say:** main keeps a smaller lead on additional events from the same games. This is extra coverage within those games, not confirmation on new games.

**What you can't say:**
- That the drop from 87.99 to 78.42 is a causal "generalisation drop". The selection rules differ.
- That the two panels can be pooled into a larger independent sample.

---

## 4. The mirror result

### What was observed

The transform is `y → −y` for all players and the ball in every frame. The origin is centre court, per `PRIMER.md`, so x, time order and team membership are unchanged.

| | Original | Mirror |
|---|---|---|
| Main | 87.99 | 83.40 |
| NETS-style | 76.51 | 82.30 |
| B | 86.04 | 84.10 |

- The main-minus-NETS gap falls from 11.49 to 1.10. Per seed it is +0.32, −0.57 and +3.53.
- On mirrored scenes NETS has slightly higher macro-F1: 76.67 vs 75.99.
- Main's predictions change on **27, 23 and 36** of the 178 scenes for seeds 42, 7 and 123. The brief's "23/27/36" has the order wrong; the parent report is correct.
- Main drops in both games, for example from 85.3 to 75.3 on game 188630 with seed 7.
- Mirrored performance is still reasonable, not a collapse.

### Architectural reasons (verified in the code)

- The inputs are raw absolute x/y coordinates.
- Nothing in the encoder, projector, Qwen interface or head enforces reflection symmetry, and Training is never mirrored.
- The classification prompt is fixed: nine names ("Earlier Offense" … "Later Ball") from `three_ball_features`, with no scene-specific text. Nothing needed regenerating, so the result is not a prompt artifact.
- Mirroring keeps the attacking hoop on negative x. Each window still passes `xy[:, :10, 0] < 0`.

### Plausible causes (not established)

- Real play is asymmetric between the two sides of the court: handedness, sides where screens are set, and team habits. A mirrored scene can therefore fall outside what the models saw in Training.
- The group-QA stage trained y-direction answers such as "positive y" and "negative y" (the `ball_y` families and others). That could make the projector's features more sensitive to the sign of y. This is a hypothesis only.

### Correction to the parent report

**The sensitivity is not specific to the main model.** Every method changes many predictions under mirroring:

| Method | Changed predictions (seeds 42/7/123) |
|---|---|
| NETS-style | 26 / 15 / 21 |
| A (no Qwen) | 31 / 37 / 29 |
| B (shuffled) | 15 / 30 / 43 |
| Unaligned Qwen | 20 / 29 / 54 |
| Main | 27 / 23 / 36 |

What is specific is the direction: main loses on mirrored scenes and NETS gains. NETS's rise shows its original-orientation score also depends on orientation. **The fair reading is that no method is mirror-invariant, and that the 11.5-point lead holds in the observed orientation only.**

### Label assumption

Inheriting the original label after mirroring is a stated geometric assumption. It is not a verified provider label, and the mirrored distribution is not guaranteed to match real play.

### The other robustness conditions

- **Offset bias** adds one constant offset per object for the whole history. That preserves each object's velocities but shifts the distances between objects. It is not jitter that varies frame to frame, so it says nothing about real tracking noise.
- **Phase shifts** start sampling 40 or 80 ms later. Main falls about 1.96 and 3.41 points but keeps its lead over NETS.

---

## 5. Corrections and additions to `FINAL_ABC_RESULTS_EXPLAINED.md`

1. **Mirror section (the material one).** Add that every method flips 15–54 scenes, and that the shrinking gap is driven both by main falling and by NETS rising. Rephrase "court-side sensitivity" as a shared property of the models, with orientation-specific rankings.
2. **B section.** Add the seed-42 full-budget result where the metrics disagree: B is ahead on macro-F1 and accuracy. Add that only 33.1% of facts match after shuffling, which shows the corruption worked.
3. **C1 section.** Explicitly state "0 new possessions" from `completion_verification.json` and the per-game event counts.

Everything else I checked is correct: all means, the paired-win counts, the head parameter counts (36,866 / 12,290), the flip counts, the C1 recalls, and the recovery disclosure (only the post-Qwen preflight tolerance was relaxed; no results were changed).

---

## 6. A claim you can defend, and a writing-only checklist

> In a two-game basketball tracking evaluation (178 scenes, 23 handoffs; development-informed Testing), a frozen-Qwen pathway fed with language-aligned group movement embeddings achieved higher mean balanced accuracy for classifying picks versus handoffs than a NETS-style baseline and an ordered no-Qwen alternative, at both 140 and 565 labels. A matched shuffled-answer control suggested correct group-QA pairing adds only a modest, seed-inconsistent benefit after individual-QA warm-start and supervised fine-tuning. Additional same-game events preserved a smaller advantage. A prespecified audit showed all methods are sensitive to court mirroring; under mirroring the advantage over NETS-style largely disappears, so it should not be read as orientation-invariant.

**Writing-only checklist:**
- [ ] One results table per experiment: primary, A, B (secondary), C1 (separate panel), C2 (robustness). Use means ± SD across classifier seeds, labelled as *not* confidence intervals.
- [ ] Show the pipeline as a figure with three stages: individual-QA warm start, then group QA (correct or shuffled), then joint activity fit. Show which parts are frozen in each, and keep QA answers visually separate from activity labels.
- [ ] Keep balanced accuracy, macro-F1 and per-class recall together. Never report balanced accuracy alone.
- [ ] Have a limitations section covering:
  - two games and 23 handoffs, so one handoff ≈ 2.17 points;
  - Testing was development-informed;
  - provider labels are automated;
  - seeds are not new games or new alignment runs;
  - one swap map;
  - C1 comes from the same possessions;
  - the mirror labels are inherited by assumption;
  - offsets are uncalibrated;
  - no significance testing;
  - the recovery amendment.
- [ ] Present mirror sensitivity as a finding and a direction for future work (mirror augmentation or symmetry constraints), stated as untested.
- [ ] Avoid claims of Qwen "reasoning" or basketball understanding, of pairing being necessary, of generalisation to new games, or of novelty.
- [ ] Apply the three corrections in section 5.

