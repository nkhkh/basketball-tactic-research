# Tomorrow's plan: extend V1 with ball QA using its original interface

**Execution update, 28 October:** both full cumulative alignment stages completed. Stage 1 passed the QA review; stage 2 retained earlier skills but did not pass the player–Ball gain/input-control criteria. See `V1_BALL_EXTENSION_RESULTS.md` and notebook section 49. The design below is the saved pre-run protocol.

**Work date: 28 October 2026. Saved on 27 October. Planning only: no training has started or been scheduled automatically.**

This is the CURRENT continuation plan. It supersedes the thinking-interface training proposal in `BALL_RELATIONSHIP_V2_PLAN.md` / notebook section 46. The measured text results there remain valid; their proposed training interface is not the next experiment.

## What “continue V1” means

V1 has already learned player x movement, player y movement, and attacker–defender distance changes. We will load a **separate copy of its original saved MLP** and add ball-related lessons. We keep asking the old questions as well, so the copy has practice retaining them.

The original V1 checkpoint stays untouched. The movement encoder (original epoch 277) and Qwen3-0.6B remain frozen. Only the copied shared MLP learns. We do not start from activity-tuned weights or random initialization.

The pipeline remains:

`observed movement history → frozen encoder → copied trainable MLP → frozen Qwen → short answer`

**Keep V1's original Qwen interface: thinking OFF, no reasoning context, no reasoning cache, short word answers, and answer+EOS supervision.** Retain the old replay prompts exactly. New Ball prompts extend the allowed object names while preserving the same chat/answer mechanism. Ball and player vectors remain separately named; no pooling or new trainable token embeddings.

## Why this is an experiment, not a confirmed fix

The new numerical-text questions performed poorly with the non-thinking interface. The 95.8% Ball / 90.0% player–ball text results required thinking, so those numbers must NOT be assigned to this old-interface continuation.

The earlier interface-only switch also performed worse with existing V1 embeddings (8/28 versus 15/28 on the same cases, about 12.2 minutes to the last completed batch). We will not repeat that switch as tomorrow's first step.

This experiment asks: **can additional coordinate-derived QA teach the copied MLP useful ball features while retaining V1's existing skills, with the reader interface held fixed?** Success is uncertain. Keeping the interface fixed removes that additional change, but gains would still combine new QA and additional optimization; a matched continuation control would be needed to isolate QA content alone.

## Tomorrow, in order

### 1. Prepare and check the continuation

- Verify original encoder/V1 hashes against `alignment_v1_manifest.json`.
- Use original V1 alignment weights, never activity-adapted connectors or encoders.
- Keep the original six Training and two Validation games; no Testing files, inference, new data or model downloads.
- Audit the prepared coordinate QA selections. Reuse the existing candidate pool, but replace thinking/A/B/C wording with the word-answer questions below.
- Extend single/pair prompt name validation to support `Ball`, retaining old builders for exact old replay. Immediate tasks need one or two named object vectors, not three.
- Before optimizer steps, verify answer/padding masks, correct name/vector associations, nonzero gradients into the copied MLP through frozen Qwen, and unchanged encoder/Qwen. Cache frozen encoder features only; recompute the MLP/Qwen gradient path each update.

### 2. Stage 1: add Ball movement while retaining all V1 QA

- Initialize a separate copied MLP directly from ORIGINAL V1. There is no separate two-epoch pilot and no 450-old/150-new training subset.
- Replay all 1,800 original Training QA, verbatim.
- Add 600 Ball QA: 300 x and 300 y, 100 per axis/answer.
- Total: **2,400 Training / 600 Validation QA** (450 old + 150 Ball).
- Four fixed epochs, effective batch 8, microbatch 1, 300 updates/epoch: **1,200 updates**.
- Fresh AdamW: lr 1e-5, weight decay 0.01, gradient clip 1.0, seed 42. Save separate initial/final checkpoints and old/new metrics. Keep original V1 untouched.

Every epoch uses ALL 2,400 examples once. Shuffle within task families and mix two examples from each family in every effective batch: player-x, player-y, player-pair separation and Ball movement. Thus old and new questions are learned together throughout training, not in separate old-only/new-only phases. Within the Ball family, balance x/y and all three answers.

Measure old/new QA before and after with word generation and answer+EOS choice likelihood reported separately. Check matched embeddings, zero-context inputs and same-question/different-answer donor histories. Preserve exact original replay and donor history IDs; construct one-to-one contrasting mappings for new questions. Monitor each old family and Ball x/y separately each epoch. The checkpoint is the fixed fourth epoch; do not choose the best Validation epoch.

Review the completed stage before stage 2. Proposed development criteria remain: old-family declines at most five percentage points, new input-dependent QA improvement of about ten points over initialization and ten points above zero/contrasting controls. For an already-high initial score, require retention/input use rather than an impossible gain. These are review heuristics, not independently validated standards. Failure means report and revise the plan; it does not prove that ball QA can never help.

### 3. Stage 2: add player–ball distance changes

Only if stage 1 retains old skills and shows meaningful input use:

- Initialize a separate stage-2 copy from the accepted stage-1 final MLP.
- Replay its full 2,400 Training QA.
- Add 600 player–ball QA: all ten player slots, three answers, 20 examples per player/answer.
- Total: **3,000 Training / 750 Validation QA** (450 original + 150 Ball + 150 player–ball).
- Four fixed epochs, effective batch 10, microbatch 1, 300 updates/epoch: **1,200 updates**.
- Fresh optimizer; same fixed settings and final-epoch rule. Monitor every old/new family and the matched/zero/contrasting controls. Every epoch uses ALL 3,000 examples once, with two from each of five families per effective batch: player-x, player-y, player-pair, Ball movement and player–ball separation.

This is the incremental part: **V1 → Ball-movement checkpoint → Ball-plus-player–ball checkpoint.** Each stage preserves ALL earlier question sets. Four fixed epochs per stage follow the earlier V1 incremental schedule; they are a bounded budget, not a convergence claim. Equal update counts do not mean equal examples, tokens or compute. Accumulate summed answer-token loss and divide by the effective batch's total answer-token count; equal family question counts do not guarantee equal loss weights.

### 4. Check activity classification

After accepted alignment stages, freeze each copied MLP as well. Train only the activity classifier, using the existing procedure and exact same scene selection.

The first bounded comparison uses the existing **140-label (25%) subsets**, all three subset seeds 42/7/123, and the same head initialization, fixed eight epochs, batching/optimization and Training-only scaling rule as the frozen-head reference. Fit each branch's scaling on its own selected Training features. No Validation threshold or best-epoch tuning. These are label-subset replicates, not model-initialization replicates.

Compare original V1, stage 1 and stage 2. Give all three the **same explicit Ball input and token order**; retain the historical ten-player V1 score as a separate reference. Use the existing matched-subset movement+ball and geometry controls. Report Validation balanced accuracy, class recall and per-game behavior, with representations before/after Qwen where applicable. No downstream MLP/encoder adaptation in this first comparison.

Better movement QA does not establish better activity classification. Validation is repeatedly used development data, not a new independent benchmark. Do not launch extra label fractions, full-label sweeps or a thinking-interface candidate automatically.

## The new questions, in plain language

**Ball x:** “Compare Ball's final and initial x coordinates. Answer negative, positive, or unchanged.”

**Ball y:** the same question for y. Negative means net change below −1 foot; positive means above +1 foot; unchanged means absolute net change at most 0.5 feet. This describes net coordinate movement, not movement toward a player or possession.

**Player–ball:** “Compare the distance between A2 and Ball at the end versus the start. Answer closer, farther, or unchanged.” Repeat for every attacker and defender slot. Closer means a decrease greater than one foot; farther means an increase greater than one foot; unchanged means absolute change at most 0.5 feet.

Exclude the boundary band (0.5, 1] feet. Calculate labels only from the ten frames actually observed by the encoder (1.08 seconds first-to-last). Numbers are used outside Qwen to calculate targets; embedding prompts contain names, projected vectors, question/rules and no numeric hints. No future frames, activity labels or annotated participants. Ball coordinates can be extrapolated; statements describe recorded coordinates, not verified possession, passes or handoffs.

Relative-nearness and combined temporal questions are **deferred**. The thinking-interface candidate is also deferred and would be a separately specified comparison from original V1, not an automatic continuation or mandatory random restart.

## Artifacts and boundaries

Machine-readable design: `configs/alignment_v1_ball_old_interface_plan.json`.

Proposed outputs: `outputs/alignment/alignment-v1-ball-old-interface-2026-10-28/{stage1,stage2}/`, with separate ignored copied checkpoints. The training runner/name-extension code still needs implementation and verification; this document is not a completed experiment.

Tomorrow begins with implementation/preflight, then stage 1 on the full combined question set. Stage 2 and classification depend on the preceding checks; they are not promised to complete in one day. Nothing has been trained or automatically scheduled by saving this plan.

## After this V1 experiment

The separate next phase is documented in `V2_TRAINING_PLAN.md`: select a larger reader, then train a new independently initialized MLP through its cumulative curriculum. This does not change the V1 extension above or queue V2 automatically.
