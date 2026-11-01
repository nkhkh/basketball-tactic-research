# V2 plan: a new MLP aligned to a selected larger language model

## V2 COMPLETE — 28 October 2026; ALL FIVE STAGES + CLASSIFICATION

User returned and explicitly resumed. Session52239 completed exit0 after exact
checkpoint recovery: interrupted stage4epoch2 Validation repeated, no completed
training updates repeated. All5700alignment updates/22epochs and27classifier
heads complete. All5fixed final checkpoints, QA/control predictions and27head
predictions/metrics replay verified. Sources and V1 originals preserved.

Primary Validation BACC mean±label-subset SD: V2scope3 57.80±7.05%,scope4
58.17±7.41%,scope5 60.71±8.03%; matching0.6B 59.13±1.31%,56.72±3.14%,
58.17±2.53%. Differences -1.33/+1.45/+2.53pp. Fullscope wins2/3paired subsets,
with substantial variability; no general larger-model or significance claim.
V2 final generated QA x66%,y76.67%,pair40.67%,Ball58.67%,playerBall36.67%;
playerBall choice39.33%. Ball-stage fixed final Ball58%. Better activity mean
does not establish reliable relationship QA. Geometry control72.83% remains higher.

Read V2_INCREMENTAL_RESULTS.md and notebook51. Complete receipt:
outputs/alignment/alignment-v2-cumulative-qwen1.7b-nonthinking-2026-10-28/complete.json.
Training/classification finished; no process or automatic continuation remains.
Thinking stays future V3; no Testing/download/promotion/push. Historical pause,
reader holds and running notes below are superseded. Original pause backup kept.


**Paused by user, 28 October:** 3900/5700updates saved; stages1–3 complete, stage4epoch2 Training complete, its Validation interrupted. Process stopped; no automatic restart. See `V2_RESUME.md`.

**Current execution update, 28 October:** user explicitly authorized the FULL1.7B non-thinking cumulative curriculum and classification despite reader limitations. Thinking is reserved for V3. The prior hold/x-only suggestion below is historical. See `V2_INCREMENTAL_RESULTS.md` and locked `configs/alignment_v2_cumulative_1_7b.json`.

**Later update, 28 October:** reader/gradient preflights and a bounded reader review are complete. The tested short-answer reader failed the heuristic; user chose reader review before training. No optimizer steps occurred. See `V2_READER_PREFLIGHT.md`; setup receipts below remain historical.

**Setup update, 28 October:** Qwen3-1.7B is now downloaded, pinned and frozen-load verified in a separate configuration. See `QWEN3_1_7B_SETUP.md`. User requested setup only: screening, final model selection, gradient preflight and fresh-MLP training remain deferred.

**Prepared 27 October 2026. Start after the V1 extension/classification experiment has been completed and reviewed. No fixed V2 start date, automatic job, model download or training is scheduled.**

## V1 and V2 are separate experiments

- **V1 continuation:** extend a copy of the learned V1 MLP, retaining the original 0.6B Qwen and original short-answer interface. Its current cumulative plan is `V1_BALL_CONTINUATION_PLAN.md` / notebook 47.
- **V2:** select a larger language backbone and train a **new, independently initialized MLP** for it. Do not load the learned V1 MLP or any activity-adapted connector into the primary V2 run. Reuse the original frozen epoch-277 movement encoder.

A new MLP does not mean forgetting the curriculum. V2 learns the basic player questions first, then progressively adds question families while retaining ALL previously introduced questions. Every V2 stage after the first continues the preceding accepted V2 checkpoint.

This supersedes the older same-backbone/thinking-bridge V2 training proposal. The text findings and original V1 checkpoints remain preserved. Thinking-only retraining and partial V1-layer reuse are not part of the primary V2 plan.

## Phase 1: choose the language backbone before alignment

1. Review the completed V1 QA and classification results, including failures. V1 does not need to outperform geometry before V2 can be considered; its outcome is the reference.
2. Screen **Qwen3-1.7B** first as a modest same-family capacity step. If it is unreliable or unsuitable, consider **Qwen3-4B-Instruct-2507**. Neither is selected yet. Resolve and record exact revisions before any permitted download; keep the existing 0.6B installation/configuration unchanged.
3. Use real Training-only coordinate facts and the same question definitions for player x, player y, player-pair separation, Ball x/y and player–ball separation. Include all answer classes and difficult unchanged cases. No activity names, future frames, Validation-based prompt search or Testing.
4. Declare fixtures, prompts, parser, seeds and generation budgets before screening. Keep a disjoint Training confirmation set. Compare candidates under a matched short-answer protocol and their documented decoding guidance; retain the historical greedy baseline separately. Do not repeat the expensive four-family thinking sweep.
5. Report per-family/per-class answer meaning, strict format compliance, completion, latency and peak memory. A proposed development gate is at least 90% overall and 80% in each class on confirmation; it is a heuristic, not a reliability guarantee. Use more than one fixed sampling seed where sampling is used. Select the smallest model that is reliable and feasible. If none passes, review model/interface selection rather than starting a full alignment run anyway.

The primary V2 aims for reliable short answers without long generated reasoning. The 4B-Instruct candidate is non-thinking only; choosing it changes post-training as well as capacity, so results cannot be attributed solely to parameter count. Text success is a prerequisite check, not evidence of successful movement alignment or classification.

## Phase 2: create the new alignment model

Pipeline:

`observed history → ORIGINAL frozen encoder → NEW trainable MLP → selected frozen LLM → answer`

- Fresh MLP initialization, seed 42. No full or partial learned V1 MLP weights in this primary run.
- Input width 96, hidden width 512, GELU, output width taken from the selected model. Expected widths are 2,048 for Qwen3-1.7B and 2,560 for Qwen3-4B-Instruct-2507; verify against the pinned configuration.
- The original movement encoder and selected language backbone remain frozen throughout alignment. Only the new shared MLP learns; do not unfreeze language-model weights or introduce trainable special-token rows in this primary experiment.
- Keep separately named player/Ball vectors. One or two queried vectors are passed through the SAME MLP independently. No pooling or added numerical-text hints.
- Freeze the selected interface before alignment: tokenizer/chat template, name/vector format, word-answer definitions, masks and evaluation protocol. Use it consistently across all V2 stages. Do not silently switch to thinking halfway through training.
- Non-training preflight: check provenance, names/vector positions, padding/answer masks, finite losses, nonzero gradients into the MLP through frozen Qwen, unchanged backbone weights, and actual input-gradient memory feasibility. Inference fitting in memory does not prove projector training will fit. Preflight includes no optimizer step or two-epoch pilot.

The runner still needs implementation after backbone selection. Model loading, precision, attention backend and any memory accommodations must be declared before a training run; no unverified quantized-gradient path is assumed.

## Phase 3: cumulative training curriculum

Reuse the same coordinate-derived QA sets as the V1 comparison wherever available. No new activity labels enter alignment. The reference schedule follows the actual V1 lineage: its first x-only stage used SIX epochs, followed by four-epoch cumulative stages.

| Stage | Newly introduced family | QA used together EACH epoch | Validation QA | Reference epochs | Effective batch | Updates |
|---|---|---:|---:|---:|---:|---:|
| 1 | Player x direction | 600 x | 150 | 6 | 4 | 900 |
| 2 | Player y direction | 600 x + 600 y = 1,200 | 300 | 4 | 4 | 1,200 |
| 3 | Player–player separation | All prior 1,200 + 600 = 1,800 | 450 | 4 | 6 | 1,200 |
| 4 | Ball x/y movement | All prior 1,800 + 600 = 2,400 | 600 | 4 | 8 | 1,200 |
| 5 | Player–ball separation | All prior 2,400 + 600 = 3,000 | 750 | 4 | 10 | 1,200 |

**Each stage keeps ALL earlier questions; no reduced replay subset and no separate two-epoch MLP pilot.** Shuffle within families and mix them throughout training. At stage 1, one family supplies four examples per effective batch. At stage 2, x/y supply two each. From stage 3 onward, every retained family supplies two per effective batch. Every example appears once per epoch. Ball movement contains both axes, balanced across their three answers.

Reference learning rates mirror the corresponding V1 schedules: stage 1 = 1e-4; stages 2–3 = 5e-5; stages 4–5 = 1e-5 (the V1 ball-continuation proposal). AdamW weight decay 0.01, gradient clipping 1.0, seed 42, microbatch 1, fresh optimizer state at each stage boundary. Weights continue from the previous V2 stage; only optimizer state is reset. Accumulate summed answer+EOS cross entropy divided by total answer tokens over the effective batch. Prefix/padding tokens are masked.

These are **proposed reference budgets**, not claims that a new backbone converges under the same settings. Confirm and lock them after backbone/resource selection and before optimizer execution. Record any deviation from V1 before the run; do not choose epochs or hyperparameters retrospectively from Validation performance. The reference total is 5,700 updates across the five stages, with different data/token/compute budgets per stage.

Measure old and new QA before/after each stage and monitor per-family/per-class Training/Validation behavior. Use matched embeddings, zero-context and same-question/different-answer controls. Save initial and fixed final checkpoints independently; no Validation best-epoch selection. Review completed-stage learning, input use and forgetting before advancing. Stop/revise if the experiment is unsupported or invalid; do not automatically expand the curriculum or switch model/interface.

Targets remain observed-coordinate descriptions: negative/positive or toward/away as defined in the original questions; closer/farther/unchanged for separation; unchanged at most 0.5 ft, directional/separation change greater than 1 ft, with the boundary band excluded. Only the ten encoder-observed frames are used. No future targets, activity/participant metadata, possession/pass/handoff claims or numerical hints in embedding prompts. Extrapolated ball coordinates remain a limitation.

Relative-nearness and combined temporal QA are deferred. The primary comparison first matches V1's basic-plus-ball question scope; advanced tasks would be separately validated and recorded later.

## Phase 4: classification comparison

After alignment, freeze the new MLP too and fit the activity classifier only. The first comparison reuses the existing 140-label subsets (seeds 42/7/123), head initialization rule/seed, eight-epoch optimization and branch-specific Training-only scaling rules used for the V1 frozen-head reference. These seeds vary label subsets, not model initialization. Heads have model-specific widths: use the same initialization rule/seed, not a claim of bitwise-identical head tensors across dimensions.

Compare original V1, the accepted V1 ball extension and V2 at matching completed curriculum scope. Give language branches the same Ball information and token order. Keep the historical ten-player V1 reference separately and retain movement+ball/geometry controls. Report balanced accuracy, class recall and per-game behavior, plus representations before/after the LLM where feasible. Account for different hidden widths, connector/head parameter counts, precision and compute; this is not a pure parameter-count causal experiment.

If V1 stopped before its final family, compare its accepted checkpoint with the matching intermediate V2 stage rather than treating unmatched QA scope as a backbone-only effect. Better text QA or movement QA alone does not establish activity benefit. Validation remains reused development data. No Testing, extra-label sweeps, task-aware MLP adaptation or automatic promotion in this initial comparison.

SensorLLM-style joint projector/head task adaptation may be a separate later experiment; it is not silently substituted for this matched frozen-head comparison.

## Records and order of work

1. Complete and review V1's current cumulative experiment.
2. Execute separately specified V2 model selection when work on V2 begins.
3. Lock the selected backbone, interface, new MLP and resource-checked training specification.
4. Run V2's cumulative stages and record each checkpoint.
5. Evaluate the matched classification comparison.

Plan configuration: `configs/alignment_v2_training_plan.json`. Research sources: `V2_INTERFACE_MODEL_RESEARCH.md`. This document prepares the next phase; it does not start it or change tomorrow's V1 plan.
