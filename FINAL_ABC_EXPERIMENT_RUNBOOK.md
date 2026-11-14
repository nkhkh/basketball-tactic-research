# Final A, B and C experiments — code ready, not executed

Prepared on **November 14, 2026**, for a master's-level research course, on the existing M4 Pro / 24 GB machine.

**No research training, Qwen inference, GPU preflight, new Testing predictions, or downloads were started.** The validation performed during implementation uses CPU unit tests, toy tensors/models/optimizers, and read-only checks of existing metadata. Unit-test optimizer steps are not research-model training.

## The short explanation

The existing results suggest that the aligned movement-to-Qwen pipeline works well on our current evaluation. These experiments ask three more focused questions. A negative answer is still a useful research result: the aim is to understand the method, not to guarantee a higher score.

| Direction | Simple question | What changes? | What stays fixed? |
| --- | --- | --- | --- |
| **A: a stronger comparison without Qwen** | Can an ordinary classifier use all the movement information just as well? | Remove Qwen; give the classifier all nine projected movement vectors in their original order. | Original encoder and correctly aligned projector starts, labels, subsets, optimization and Validation selection rules. |
| **B: correct movement–text pairing** | Does matching each movement to its correct description help? | Reassign Training answers within the same question family and group, then repeat alignment and classifier fitting. | Recipient questions and movement, answer inventory, warm start, number of QA updates, correctly paired Validation, classifier policy. |
| **C: additional events and robustness** | Do the conclusions hold on additional available events and small, prespecified changes to tracking? | Evaluate frozen checkpoints on 83 additional real events, and on mirrored, slightly shifted and perturbed views of the original scenes. | Weights, Training-fitted normalization, class mapping and argmax decision rule. No training or tuning in C. |

### A: ordered movement features, no Qwen

Each scene has nine vectors: offense, defense and ball for each of three time windows. A concatenates them without averaging them together: `9 × 2048 = 18,432` inputs to a two-class linear classifier. For example, an early ball movement and a later defense movement remain in separate positions instead of being mixed into one average.

There are six new **joint** fits: 140 and 565 Training scenes, each with seeds 42, 7 and 123. The encoder, projector and classifier learn; Qwen is never loaded in A. Each fit starts again from encoder277 and the original correct-3000-QA alignment-only projector, not an activity-trained checkpoint.

If A approaches the aligned-Qwen score, the earlier no-Qwen pooling comparison may have been too restrictive. If aligned Qwen remains better, that supports its pathway relative to this stronger alternative. Neither result proves that language semantics caused the difference. A's head has **36,866 parameters**, versus **12,290** for the three-ball Qwen head. The same L2 coefficient is not equal effective regularization across different input widths.

### B: shuffle answers, not movements or questions

Example: one scene asks whether the ball moved toward or away from the hoop. Instead of its own answer, it receives an answer from another scene in the same question family and temporal group. The question and the nine movement vectors still belong to the recipient scene. The assignment is a deterministic one-to-one donor cycle, fixed across all four passes.

The code uses the original **3,000 QA × four passes = 12,000 QA exposures**, or 2,000 AdamW updates. Only the projector learns in this alignment stage; the encoder and pinned Qwen stay frozen. Validation stays correctly paired: 750 group QA plus 750 older individual QA before training and after each pass. Final greedy generation evaluates all 750 group Validation questions, with the original scoring rules and 256-token cap. The fixed fourth-pass checkpoint then supplies six new joint classification fits at 140/565 labels × three seeds.

Shuffle seed 4242 is separate from optimization seed 42. Accidental correct donor answers are counted, not rejected. The metadata-only donor check found **666/3000 exact answer matches (22.2%)** despite reassignment. This is a partially corrupted-pairing control, not 100% incorrect text.

Important limit: the shared warm start already learned individual-movement QA. B isolates correct pairing in the subsequent **group-QA stage**, not the entire history of movement–language training. There is one alignment seed and one donor-map seed. Shuffled targets may actively damage a projector rather than provide a neutral alternative.

### C1: 83 additional real event windows

These are provider-labelled windows already present locally, not invented actions or pseudo-labels. Keep the original clean-event flags, remove the original 178 IDs, remove source-frame overlaps with the primary panel, and greedily remove overlaps among the remaining windows. This fixed rule yields **65 picks and 18 handoffs**, with 41 and 42 events in the two Testing games.

They add useful event coverage, but **not new games or independent possessions**. All 83 are in 67 possessions already represented in the original panel. Report them separately as secondary same-game evaluation. Do not combine them with the 178 to claim an independent larger test set.

### C2: ten paired observations of each original scene

1. Original coordinates.
2. Mirror across the court's long axis: `y → −y`.
3. Sample one raw frame later (40 ms).
4. Sample two raw frames later (80 ms).
5–7. Three deterministic draws of a constant per-object coordinate offset, standard deviation **0.25 feet** per axis.
8–10. The same standardized draws at **1 foot** per axis.

An offset stays constant across all 51 raw frames for an object, so its displacement and velocity stay unchanged. These are uncalibrated stress scenarios, not a measured distribution of provider error. No clipping, rejection or regeneration is allowed. Record realized displacements and boundary crossings. The nominal full-court boundary diagnostic assumes 28 × 15 metres; it is descriptive, not an eligibility filter or a venue measurement.

Apply transforms to raw histories before selecting the 17 observations and encoding them. Mirroring and small timing changes inherit the original label as a stated assumption; they are not independently annotated actions.

Within-team player-slot permutations are a Training-only structural preflight, not extra test data. They should preserve this architecture's features up to rounding. Do not reverse time, swap teams, splice scenes, invent counterfactual labels, add test-time prediction averaging, or train with the transforms.

**C evaluates five methods × three seeds = 15 full-data checkpoints:** NETS-style, correctly aligned Qwen, unaligned Qwen, A ordered-no-Qwen and B shuffled-Qwen. It does not repeat the low-label curve. The extra 83 events are evaluated unmodified, not crossed with the transforms.

That is **27,945 scene/checkpoint evaluations**, including **16,767 Qwen evaluations**. This is a compute count, not the number of independent samples.

## Controls and safeguards

- Preserve the existing 6 Training / 2 Validation / 2 Testing game assignments and exact nested 140/565 label subsets.
- Match the historical joint policy: Adam, encoder/projector LR `1e-5`, head LR `.001`, head-weight L2 `.01`, effective batch 8, initial microbatch 4, maximum 30 epochs, patience 8, same BACC/tie-breaking rules. A microbatch fallback can be selected only by the preflight before its execution lock.
- Fit class weights and initial feature mean/std using each fit's selected Training scenes only. Freeze these statistics throughout fitting and evaluation.
- Complete and lock **all twelve new Validation selections before any new Testing score**. C's protocol is locked before training. C runs after primary A/B evaluation.
- Check hashes of source files, raw/prepared data, upstream starts and immutable historical references. Preserve code snapshots and a deterministic perturbation seed/ID rule.
- Recover classifier Adam/order/CPU+MPS RNG state every ten updates and each epoch; recover B alignment every 25 updates. Discard unfinished accumulation and unsaved updates. Do not change seeds, patience or deadlines on recovery.
- Process guards prevent duplicate runs of a stage. Run sequentially on this machine, not several manual GPU commands at once.
- Preflight checks use Training only, including all-nine-vector gradient flow, frozen-Qwen integrity, batch parity and a within-team permutation feature check. C must reproduce historical original-scene predictions before its other results can be accepted.
- The independent audit replays saved classifier features through CPU heads, verifies labels/scalers/selection/patience/shuffle/counters/hashes, checks B donor assignments and final generation scores, and makes no encoder or Qwen forward calls.
- Report balanced accuracy, macro-F1, ordinary accuracy, both classes' precision/recall/F1, confusion matrices, paired seed differences, per-game scores, prediction flips and handoff-probability changes. Noise draws are scored separately, then their metrics are averaged; probabilities are **not** averaged into a new classifier.
- No sample-size inflation, naive significance claims or new independent-game claims. One of the primary panel's 23 handoffs changes BACC by approximately 2.17 percentage points.

## Estimated time for the complete run

**Plan on about 8–12 hours. For scheduling, leave 12–16 hours free.** This is an extrapolation, not a newly measured benchmark and not a guaranteed upper bound. No new hard cap has been assumed.

| Phase | Planning allowance |
| --- | --- |
| A: six no-Qwen joint fits | 15–45 minutes |
| B: shuffled alignment, Validation and 750 generated descriptions | 2.5–4 hours |
| B: six joint classifiers through frozen Qwen | 3–5 hours |
| Primary A/B scoring and all of C | 45–90 minutes |
| Preflights, checkpoint overhead, independent CPU audits and reports | 30–60 minutes |

The broad total allows rounding and uncertainty; do not add the low ends and treat that as a promise.

The recorded evidence is:

- Original group alignment: median **0.469 s per QA forward/backward**, giving **1.56 hours for 12,000 Training exposures alone**, excluding Validation and generation.
- Previous Qwen classifier preflight: about **0.929 s per four-example forward/backward** and **0.761 s per eight-example forward**.
- The six existing correctly paired fits at these budgets took **4,360 optimizer updates over 95 epochs**. At the recorded throughput, backward work alone is about **2.25 hours**, with another **0.46 hours** of epoch Validation, before feature extraction, selected-checkpoint evaluation and overhead.
- The maximum for the six new B classifiers is **8,010 updates** if every fit reaches 30 epochs. Shuffled alignment may change convergence substantially.
- C's Qwen forwards have a raw estimate near **27 minutes**, before the other methods, transformations, checkpoint reads, prediction storage and auditing.

The two largest unknowns are how long the shuffled classifiers train and how long their generated answers become. A's larger ordered head has not been benchmarked. Thermal throttling, other GPU applications and checkpoint I/O can also change the time. The future real preflights measure throughput before their optimizers start. They have deliberately **not** been run now.

Allow roughly **3–5 GB of additional local storage** for recovery checkpoints, saved features and audit outputs; this is a planning allowance, not measured new disk use. No model download is needed.

## Files and commands

Main entry point: `src/training/final_abc.py`.

Safe read-only commands, which do not load research models or start a run:

```sh
.venv/bin/python -m src.training.final_abc
.venv/bin/python -m src.training.final_abc --estimate
```

For a future authorized run only — **not executed during implementation**:

```sh
caffeinate -i .venv/bin/python -m src.training.final_abc --run
```

Optional first-launch fixed cap, if that is what you choose:

```sh
caffeinate -i .venv/bin/python -m src.training.final_abc --run --max-hours 16
```

The cap is recorded once and never reset. The launcher rejects an obviously insufficient cap before any optimizer, and stage preflights also check remaining time. This does not guarantee completion under the cap: if it expires, the study is explicitly incomplete. Recovery within the original deadline uses:

```sh
caffeinate -i .venv/bin/python -m src.training.final_abc --run --resume
```

Do not execute a raw training subcommand before the suite's metadata preparation. The suite prepares its protocol automatically when explicitly launched. Advanced `--prepare` is metadata-only; `--preflight-only` / `--preflight` really runs research-model forward/backward checks and is **not** a read-only preview.

Default A/B, C and report commands also describe only; their `--train`, `--evaluate` and `--audit` flags are explicit. No scheduling or background launch has been configured.

New code map:

- `configs/final_abc.json`: classifier policy, C panel, seeds, hashes and unchanged source paths.
- `src/training/final_abc_common.py`: metadata/source/reference locks, snapshots and optional deadline.
- `src/models/activity_final_abc.py`: ordered A features and shared frozen-evaluation dispatch.
- `src/training/activity_final_abc.py`: six fits per method; no Testing access.
- `configs/alignment_final_pairing.json`, `src/training/alignment_final_pairing.py`: B donor map, alignment and recovery.
- `src/data/final_abc_evaluation.py`: deterministic secondary selection and raw-coordinate transforms.
- `src/evaluation/final_abc.py`: twelve-selection gate, original replay and frozen primary/C evaluation.
- `src/evaluation/final_abc_report.py`: independent saved-only CPU audit and CSV/JSON reports.
- `tests/test_final_abc.py`, `tests/test_final_pairing.py`: CPU checks only.

Future outputs are isolated under `outputs/experiments/final-abc-2026-11-14`, `outputs/classification/activity-final-abc-2026-11-14`, and matching ignored checkpoint directories. B alignment has its own `alignment-final-shuffled-pairing-2026-11-14` directories. Historical runners, configurations, checkpoints and results are unchanged.

## Testing status and what “ready” means

CPU tests cover transformations on invented coordinates, donor-map and scheduling logic, original metadata selection, policy parity, toy-model gradients, toy Adam/shuffle/dropout recovery, locked writes/process guards, metric aggregation, original-replay refusal and default CLI non-execution. They are not a completed research experiment or an MPS integration benchmark.

The validation command is:

```sh
.venv/bin/python -m unittest tests.test_final_abc tests.test_final_pairing tests.test_activity_three_ball_joint tests.test_activity_component_ablation -v
```

Implementation checks: **48 CPU tests pass**, including six inherited adjacent regression checks. Syntax compilation also passes. The stored historical timing extrapolation is `outputs/research/research-directions-2026-11-14/final_abc_runtime_estimate.json`; the implementation-only receipt is `outputs/research/research-directions-2026-11-14/final_abc_implementation_checks.json`.

The first future authorized preflight remains the first integration test on the actual research models. Do not describe the new experiments as completed, claim new accuracy, or claim a tested end-to-end runtime before that run and the final audit finish.

After A+B+C and the audit, stop experiments and write the course paper regardless of whether any score improves. Existing Testing data has already informed development; these are prospective extensions on a development-informed evaluation, not an untouched independent confirmation.
