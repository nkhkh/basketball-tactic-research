# Final research experiments: A, B, and C

Prepared 14 November 2026, after a Codex and Claude Opus 5.5 review.

**Status: proposal and read-only data audit only. No training, model inference, synthetic-data generation, downloads, or external contact has started.** The user has expressed a preference for A and B and asked us to design C. This document defines a proposed stopping point, not an instruction that launches jobs.

## 1. The short version

We recommend finishing with three questions:

| Direction | Plain-English question | What it adds |
|---|---|---|
| A: better model without Qwen | Does Qwen help beyond a simpler model that keeps all the same movement inputs separate? | A stronger comparison. |
| B: shuffled movement answers | Does matching movement to its correct answer help more than the same training with reassigned answers? | A more focused check of the alignment stage. |
| C: additional events and robustness | Do the findings hold on additional real events from the same games, and on controlled changes to existing observations? | Broader within-game evaluation and a reliability check. |

**The aim is stronger evidence, not a guaranteed higher score.** A negative result can explain when the method is unnecessary or unreliable. After these experiments and their audits, stop adding experiments and write the course paper.

This can be a defensible research-course contribution. It does not guarantee journal acceptance, prove that Qwen reasons about basketball, or remove the need to disclose the small number of evaluation games.

## 2. Direction A: a stronger comparison without Qwen

For each clip, we already create nine movement vectors: offense, defense, and ball for the earlier, middle, and later windows.

The current no-Qwen replacement averages vectors together. The new replacement would keep all nine vectors in order, join them, and send them directly to a linear classifier. It keeps the aligned projector but removes Qwen.

**Example:** instead of blending the offense and ball information into an average, keep a separate place for each. This asks whether Qwen adds value when the simpler alternative also receives the separate information.

- Train at **140 and 565 activity labels**, each with seeds **42, 7, and 123**: **six new joint classification fits**.
- Start from the original movement encoder and existing 3,000-QA aligned projector, never an activity-adapted full-label checkpoint.
- Let the encoder, projector, and classifier learn under the inherited fitting rules. There is no Qwen forward pass.
- Keep the exact paired label subsets, Training-only feature scaling, class weights, maximum 30 epochs, patience 8, and Validation checkpoint-selection rule.
- Reuse the existing aligned-Qwen and NETS-style references without retraining them.

The new classifier has 18,432 inputs and 36,866 parameters; the three-Ball Qwen classifier has 6,144 inputs and 12,290 parameters. Report that difference. The same weight penalty is not necessarily the same effective regularization for different widths. This is a stronger alternative, not an exactly capacity-matched experiment or a search for each architecture's best settings.

If A is close to Qwen, the simpler route may explain much of the benefit. If A is worse, that supports Qwen relative to this alternative. Neither outcome alone proves equivalence or identifies language understanding as the cause.

## 3. Direction B: correct answers versus reassigned answers

Repeat the original group-QA alignment stage, but reassign its Training answers between compatible examples.

**Example:** clip A's ball moves right; clip B's ball moves left. The correct condition gives A its own answer. The shuffled condition gives A an answer from another movement history. A ball-direction question must still receive a compatible ball-direction answer.

### Keep the comparison controlled

- Use the same original **pre-group alignment checkpoint**, the same 3,000 Training examples, frozen encoder, frozen Qwen, four passes, 500 updates per pass, and original optimizer/loss/batching rules.
- Keep the recipient movement input and question unchanged. Reassign answers only within the same module and question family; each donor must come from a different history.
- Fix one bijective donor mapping before training and reuse it for all four passes. Do not redraw until results look favorable.
- Preserve the overall answer inventory, QA count, update count, and question order. Per-update answer lengths can change; per-example token-mean loss remains the same objective.
- Some donor answers will accidentally still be correct. Count identical answers and, where the existing structured facts permit it, fact-level matches. Do not force every answer to be false.
- Keep Validation correctly paired and unchanged. Retain the original checks: masking/EOS, gradients, frozen weights, recovery, source hashes, initial/every-epoch NLL on 750 new plus 750 old Validation questions, and final generation on all 750 new Validation questions under the original scoring rules.
- Use the fixed fourth alignment checkpoint, not whichever epoch later gives the best activity score.
- Run **six new joint classifiers**: 140/565 activity labels × three seeds. Compare with the existing correct-pairing references.

**Important limits:** the warm start already learned earlier individual-movement alignment. B tests correct pairing in the later group-QA stage, not all language alignment from scratch. One alignment run and one donor mapping are not independent alignment replications; the three classifier seeds do not fix that. Shuffled answers can actively damage the projector, so a gain for correct pairing is not proof that natural-language meaning is uniquely necessary.

## 4. Direction C has two parts, not a synthetic replacement for real testing

### C1. Additional real events already exist locally

We inspected the saved Testing manifest and coordinates, without loading a model.

The original classifier keeps only the earliest clean event in each possession. More provider-labeled events from those same possessions are stored locally.

| Filtering step | Picks | Handoffs | Total |
|---|---:|---:|---:|
| Original primary Testing panel | 155 | 23 | 178 |
| Additional clean events before overlap exclusions | 73 | 18 | 91 |
| Additional events without frame overlap with the original panel | 70 | 18 | 88 |
| Also remove overlap between additional events, using a fixed chronological rule | 65 | 18 | **83** |

The proposed secondary panel contains **83 real events: 65 picks and 18 handoffs**. All records have finite 51 × 11 × 2 coordinates, ten unique player IDs, and the original canonical half-court orientation. This was a data-integrity check, not an expert re-annotation of the provider labels.

Selection is outcome-independent: preserve the original clean flags; exclude original window IDs and overlapping frame intervals; sort by game, start frame, and event ID; then greedily keep non-overlapping intervals. Do not alter the original 178-event panel.

**These are not 83 new independent plays from new games.** They come from the same two Testing games and 67 possessions that already have an event in the original panel. There are zero new games and zero new possessions. Removing shared frames does not remove shared tactical context. The extra panel also relaxes the original one-event-per-possession policy, so report it separately as **secondary same-game event evaluation**, not fresh confirmation or a replacement primary result.

The exact IDs, source hashes, selection rule, per-game counts, and coordinate checks are recorded in `outputs/research/research-directions-2026-11-14/additional_testing_events_audit.json`.

### C2. Controlled variants test robustness, not independent sample size

**Example:** a mirrored copy of one real handoff is still a version of that handoff. Ten copies do not become ten independently observed handoffs. Our primary panel remains 178 events, including 23 handoffs, from two games.

Recommended fixed panel on the original 178 events:

1. **Original observations:** replay saved predictions to verify checkpoint loading.
2. **Court-side mirror:** change y to −y for every player and the ball across all frames; leave x, time order, and team membership unchanged. A pick should remain a pick under this geometric transformation. This is an inherited-label assumption, not a new provider annotation or a claim that handedness is irrelevant to real play distributions.
3. **Sampling phase +1 and +2 raw frames:** use the same 17 offsets shifted within the already stored 51-frame window. These are 40 ms and 80 ms later observations of the same event. Label inheritance is an explicit small-timing-shift assumption; no claim about the provider's timing-error accuracy is made.
4. **Small position-bias stress:** add one random 2D offset per object, constant throughout the window, with Gaussian standard deviation 0.25 feet per coordinate; three fixed draws.
5. **Larger position-bias stress:** the same construction at 1.0 foot; three fixed draws. Use the same standardized draws scaled to the two severities so the difference is interpretable.

That gives **ten observation conditions including the original**. Constant offsets preserve each object's within-window displacement while perturbing relationships between objects and fixed court locations. These are declared sensitivity scenarios, not a calibrated model of the provider's error distribution. Gaussian draws are unbounded; record realized displacement statistics and boundary crossings. Do not silently clip, filter, rotate, or regenerate unfavorable variants. All models receive exactly the same variants.

Apply transformations to the stored coordinates before temporal extraction and encoding. Keep all learned weights, Training-fitted scalers, class mapping, fixed role/time prompt, and decision rule frozen. Classification prompts do not contain coordinate-derived movement answers, so there is no scene-description text to regenerate for C.

**Player permutations belong in software checks, not the main robustness panel.** The shared per-object LSTM, team-only role codes, Transformer without player-slot positional codes, and within-team pooling make the representation invariant to within-team slot order in exact arithmetic. Preserve each player's full trajectory and keep the ball separate. Check numerical agreement in evaluation mode on Training examples; tiny near-boundary prediction changes require numerical inspection, not an automatic claim of a structural bug. This is not a new source of basketball examples.

Exclude time reversal, offense/defense swaps, arbitrary rotations, play splicing, model-generated activity labels, and editing a ball path to manufacture a handoff. We do not have verified ground truth for those invented events. Also exclude augmentation during training and averaging transformed predictions to improve accuracy: those would be new methods, outside this robustness-only scope.

## 5. Which models and scores?

To keep C bounded, use **full 565-label checkpoints only** for five prespecified methods:

- NETS-style baseline;
- existing aligned Qwen with 3,000 QA;
- existing unaligned Qwen;
- new A: aligned, ordered no-Qwen model;
- new B: shuffled-group-QA Qwen model.

Three seeds each give **15 checkpoints**. This is smaller than applying the entire panel at both training budgets. A and B still receive their ordinary 140- and 565-label evaluation; C focuses on the strongest-data setting. Do not replace a prespecified method with a better-scoring one after seeing C.

Evaluate the 83 additional events in their original form only. Evaluate the ten-condition robustness panel on the original 178 events only. Do not take every possible product of transformations or expand the secondary panel with synthetic copies.

Report balanced accuracy, macro-F1, both class recalls/precision, confusion matrices, and each game separately. For transformed primary scenes also report original-to-transformed score changes, prediction flips, and probability changes. Compare the Qwen-minus-NETS gap under each condition, not just each model's isolated score.

For the three random draws, compute metrics separately for each complete draw and average those metrics; retain all draw results. Equivalently for recall/BACC, average correctness within each original scene first. Do not average probabilities and classify the average: that would be test-time augmentation. Macro-F1 needs its declared per-draw aggregation because it is nonlinear.

Keep each seed visible and summarize seed means and SDs. Do not count copies or draws as independent event samples. Secondary-event analyses must preserve game/possession relationships; no nominal significance claims or narrow confidence intervals based on treating every copy or every event as independent. We are not adding more independent games.

## 6. Execution boundaries and stopping rule

Before starting:

1. Accept or amend this scope; finalize and hash the complete A/B/C protocol before new Testing predictions are produced. This is a prospectively fixed extension of development-informed results, not untouched preregistered confirmation.
2. Implement separate drivers without editing historical locked experiment sources. Verify reference checkpoints, subsets, source hashes, all data exclusions, and original prediction replay tolerances.
3. Run CPU tests and small real-device preflights on Training data. Check A's feature/readout shape, B's donor map and training parity, mirror reversibility, phase bounds, deterministic noise, frozen-scaler policy, and permutation invariance. Set numerical tolerances from reproducibility checks, not from how they affect the model ranking.
4. Measure local memory and throughput before committing to a duration. Use one accelerator job at a time. Save recovery, optimizer, random-state, and deadline records if a deadline is agreed. No new time cap has been specified; earlier 12-hour limits belonged to earlier runs.
5. Finish the fixed alignment stage and all **12 new Validation-selected classifiers** from A and B; lock all selections before any new Testing evaluation. Then evaluate both budgets on the original panel, and run C last. Preserve the old references unchanged.
6. Run an independent saved-prediction and provenance audit. Report missing work as incomplete; do not select favorable completed seeds or silently simplify the protocol to meet an estimate.

Workload: **one new alignment run, 12 new joint classification fits, and inference-only C**. C contains 15 × (10 × 178 + 83) = **27,945 scene/checkpoint evaluations**, including the original replay. Nine of the 15 checkpoints use Qwen, giving 16,767 Qwen scene evaluations; batching determines actual forward-call count. These are workload counts, not new independent samples or a runtime estimate. QA Validation/generation and A/B ordinary evaluation are additional work.

**Stop after A, B, C, their audits, and the write-up, regardless of who wins.** Do not add noise levels, new seeds, test-time averaging, or more architectures merely to get a better number. Correct genuine implementation bugs transparently; do not use that exception to tune on Testing.

No claim that synthetic data solve new-game generalization; additional unseen games remain a future limitation rather than a mandatory fourth direction. No provider email, paid access, dataset registration, new downloads, model promotion, or publication action is authorized by this plan.

## 7. Sources and review decisions

Local sources: `RESEARCH_DIRECTIONS_REVIEW_2026_11_14.md`, `QWEN_ALIGNMENT_COMPONENT_RESULTS.md`, `THREE_BALL_JOINT_COMPARISON.md`, `NEW_GAME_TESTING_FEASIBILITY.md`, the current Testing manifest, `src/data/activity.py`, `src/data/temporal_team.py`, `src/data/preparation.py`, `src/models/movement.py`, and the original temporal-team training config/driver.

Primary research and documentation consulted:

- Zaheer et al., **Deep Sets**: set permutation invariance, not proof of this project's behavior without inspecting its architecture. https://arxiv.org/abs/1703.06114
- Hendrycks and Dietterich, **Benchmarking Neural Network Robustness to Common Corruptions and Perturbations**: precedent for a separate perturbation-robustness evaluation; it does not validate our basketball transforms or chosen noise scales. https://arxiv.org/abs/1903.12261
- Kapoor and Narayanan, **Leakage and the reproducibility crisis in machine-learning-based science**: dependence and leakage threats to scientific generalization claims. https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/
- SkillCorner official tracking dictionary: feet, court-centred coordinates, detection flags, and provider-estimated `predError`; estimated errors do not calibrate our synthetic bias scenarios. https://github.com/SkillCorner/opendata-basketball/blob/main/docs/data_dictionary/tracking_data.md

Claude independently checked the architecture and proposed mirrors, phase shifts, noise, and an unused-event audit. Codex then verified the exact additional-event counts and full stored-coordinate integrity. The final proposal narrows C to full-budget models, uses two declared constant-bias scenarios, retains B's original generation checks, and makes the same-possession dependence explicit. It does not adopt an unsupported claim about provider timestamp precision or empirical tracking-noise calibration.
