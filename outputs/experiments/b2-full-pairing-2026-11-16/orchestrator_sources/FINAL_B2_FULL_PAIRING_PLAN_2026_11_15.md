# B2: mismatched answers throughout movement–language alignment

**Status: DESIGN ONLY — 15 November 2026. No experiment has been launched.**

This document and `configs/alignment_b2_full_pairing_2026_11_15_plan.json` specify a proposed extension. They are not an executable runner or an execution lock. Implementation, focused tests, reference verification, and a real preflight remain necessary before a later authorized launch. The completed A/B/C artifacts stay unchanged.

## 1. The question, in plain English

Does teaching the movement-to-language connector with correct answers throughout its training help the final pick/handoff classifier, compared with teaching the same connector using answers that belong to other movements?

The completed B started after correct individual-movement QA training. B2 removes that correctly trained starting point: **the projector starts with the original untrained random weights, and every subsequent QA stage uses mismatched answers.**

The pretrained movement encoder and pretrained Qwen are retained in both conditions. B2 is not training a language model from scratch, and it does not remove knowledge already in the encoder.

## 2. What the two paths look like

| Part | Correct-pair reference | New B2 condition |
|---|---|---|
| Projector initialization | Original fresh seed-42 weights | Exactly the same weight tensors |
| Five individual-movement QA stages | Correct answers | Incompatible answers from other histories |
| Group/temporal QA stage | Correct answers | Incompatible answers from other histories |
| Activity labels | Correct picks/handoffs | The same correct picks/handoffs |
| Readout and activity policies | Existing three-Ball readout | Exactly the same readout and policies |

Only the projector learns during QA. The movement encoder and Qwen remain frozen. Each later QA stage continues **B2's own preceding checkpoint**, never a correctly aligned checkpoint.

The primary comparison is against the original correct-pairing pipeline, not against the already group-shuffled B. B2 changes both the coverage of corruption and its strictness relative to B; a B-versus-B2 difference cannot be attributed solely to removing the warm start.

## 3. Make the answers genuinely incompatible

Do not write arbitrary false sentences, invent trajectories, shuffle activity labels, or use Testing outcomes to choose the corruption.

Prepare a fixed, one-to-one donor map using **Training QA only**:

1. For individual QA, group rows by `(kind, key, exact question)`. For group QA, group by `(module, family)`, as the existing answer templates are compatible within each family. Keep the recipient question, movement vectors, identifiers, and row order unchanged.
2. A donor must come from a different movement history and the same stratum.
3. Its answer must be incompatible with the recipient's coordinate-derived correct answer. For individual questions, the answer word must differ. For group questions, at least one requested fact must disagree; a mere wording difference does not qualify.
4. Find a complete bipartite matching over these allowed edges, with row IDs sorted before seed-4242 randomized traversal. Freeze and hash the resulting map before any model inference. It is one donor assignment per row, not a new shuffle each epoch.
5. Every donor answer is used exactly once within its stratum. This preserves the answer inventory and its frequencies. Group answers retain their original text; do not change their length or wording.
6. Individual QA is cumulative. A row introduced in stage 1 keeps its donor in stages 2–5, and so on. Donors must be available when that family first appears; no later-stage examples may leak into earlier stages.

**Meaning of “wrong”:** every complete Training answer must contain a wrong requested fact. A multi-fact temporal answer may still contain some correct facts. Report both the complete-answer incompatibility rate and the residual individual-fact agreement; never claim every fact is wrong.

The donor-map construction must not reuse the individual dataset's existing `swap_index` as a training label override. That field belongs to the original contrasting-input diagnostic and stays unchanged. A separately seeded matching avoids deliberately applying one fixed vocabulary reversal to every example.

### Feasibility checked without constructing a donor map

A read-only inspection of existing Training records found:

- Individual QA: 3,000 rows, 57 exact-question strata; each stratum has three equally frequent answer classes.
- Group QA: 3,000 rows, 18 family strata; no complete answer accounts for half a stratum. The largest answer class is 58 of 166 in one family.

These counts pass a necessary answer-frequency condition for a one-to-one incompatible-answer map. They do **not** prove that a full matching exists after history and semantic constraints. CPU preparation must find and independently verify an actual matching. If it cannot, stop before training; do not silently relax the incompatibility rule, duplicate answers, remove rows, or select another seed after looking at model results.

This is a **negative-supervision control**, not a neutral no-training condition. Deliberately incompatible targets can encourage alternative associations or damage useful features. Even a successful result does not prove that language semantics alone causes an activity benefit.

## 4. Exact alignment workload

Retain the original curriculum and all original examples. The individual stages use cumulative QA sets; the group stage uses new group QA only, matching original temporal arm B.

| Stage | Training QA per pass | Passes | Batch | Learning rate | Optimizer updates | Example presentations |
|---|---:|---:|---:|---:|---:|---:|
| 1: player x movement | 600 | 6 | 4 | 0.0001 | 900 | 3,600 |
| 2: add player y movement | 1,200 | 4 | 4 | 0.00005 | 1,200 | 4,800 |
| 3: add player–player relationships | 1,800 | 4 | 6 | 0.00005 | 1,200 | 7,200 |
| 4: add ball movement | 2,400 | 4 | 8 | 0.00001 | 1,200 | 9,600 |
| 5: add player–ball relationships | 3,000 | 4 | 10 | 0.00001 | 1,200 | 12,000 |
| 6: group/temporal movement | 3,000 | 4 | 6 | 0.00005 | 2,000 | 12,000 |
| **Total** | — | — | — | — | **7,700** | **49,200** |

These are 3,000 individual QA rows plus 3,000 group QA rows, not 49,200 unique examples or a claim of 6,000 unique histories across both datasets.

Keep the original per-stage training order, family balance, fresh AdamW optimizer at each stage, weight decay 0.01, gradient clipping 1, and microbatch 1. Preserve the original losses:

- Stages 1–5: summed answer-plus-EOS cross entropy divided by the actual **donor-target** token count in the effective batch.
- Stage 6: mean of six per-example answer-plus-EOS token-mean losses, with two recipient examples from each G1/G2/G3 module.

Do not unify these losses into a new objective. Prefix and padding labels remain masked. Keep the original individual-input conventions and stage-6 team-sum/5, ball/1 scaling.

Use pinned Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, float32/eager, non-thinking, and encoder 277. The projector is the original shared 96→512→2048 MLP. At the group-stage transition, load only B2's own stage-5 projector tensors into the compatible temporal projector; verify exact tensor equality before any update.

Fixed final epochs determine all six QA checkpoints. Poor QA performance is an outcome, not a reason to restart, extend training, or choose a different epoch.

## 5. Check QA ability before activity training can change it

All Validation questions and answers remain correctly paired.

- Stages 1–5: preserve the original initial and per-epoch evaluations on the introduced individual QA families, including matched, zero-input, and contrasting-input diagnostics; retain the original option scorer and short greedy generation settings.
- Stage 6: initial and per-epoch answer loss on 750 group and 750 individual Validation questions; final greedy generation on all 750 group questions, maximum 256 tokens, with the original scorers.
- Report individual QA by family, group QA by module, and temporal claim-F1 separately from activity F1. A QA score is not pick/handoff performance.

No donor answer is used as Validation truth. No Validation score chooses a donor, training seed, learning rate, or QA checkpoint.

## 6. Two downstream evaluations of the same final B2 checkpoint

Both evaluations use the original encoder and B2's final alignment projector as their starts, never a previously activity-adapted B2 checkpoint. Qwen always stays frozen. The readout concatenates the final Qwen hidden states at Earlier/Middle/Later Ball positions into 6,144 features; the classifier is the same 6,144→2 linear head.

### A. Frozen-feature diagnostic: can a head use the learned representation?

Freeze the encoder, projector, and Qwen. Train **only a new activity-classification head** on the correct activity labels.

Run 140 and 565 Training labels × classifier seeds 42/7/123: **six inexpensive new head fits**. This prevents later activity training from rewriting the movement encoder or projector. It measures activity information accessible to this head, not pure language understanding; the head can itself learn to compensate for some changes.

Reuse the six matching `alignment_only-three_ball` correct-pair heads from `activity-three-ball-classifier-comparison-2026-11-01`, if the reference gate passes. Do not substitute its `activity_adapted` fits or its previous-single-output heads.

### B. Joint activity training: does the final pipeline benefit?

Train the encoder, B2 projector, and new classification head jointly on correct pick/handoff labels, exactly as in the primary comparison. Qwen remains frozen.

Run the same 140/565 subsets × seeds 42/7/123: **six new joint fits**. Reuse the six matching correct-pair `three-ball` joint fits from `activity-three-ball-joint-label-budget-2026-11-01`, if the reference gate passes.

This is **12 new classifier fits total**, but only six backpropagate through frozen Qwen to the encoder/projector. The two modes must be reported separately, never averaged together or chosen after seeing Testing.

### Shared classifier policies

- Same exact nested subset IDs, Training 565 / Validation 184, split by the same 6/2 games.
- Head initialization: normal standard deviation 0.01, zero bias, paired seed.
- Fit feature mean/population standard deviation and class weights on the selected Training subset only, separately for each representation. Never fit a scaler on Validation or Testing.
- Adam; batch 8, microbatch 4 where verified; head learning rate 0.001, head L2 0.01 on weights only, component gradient clipping 1.
- Joint mode encoder/projector learning rates 0.00001; frozen mode has no encoder/projector optimizer parameters.
- Maximum 30 epochs, patience 8, existing 0.001 meaningful balanced-accuracy improvement rule.
- Select by maximum Validation balanced accuracy; exact ties use lower weighted Validation cross entropy, as in the reference.

**F1 is the primary reporting focus for this extension, not a retroactive checkpoint-selection rule.** Preserve the reference selection procedure instead of choosing B2 checkpoints by F1 while using balanced-accuracy-selected correct references.

## 7. Reuse the correct reference only after a parity gate

Before any training, a saved CPU provenance report must establish:

1. The correct individual curriculum, its five fixed-final checkpoints, the correct group arm-B checkpoint, and their source/data chains are the intended references.
2. The original untrained projector tensors are identical to the starting tensors for B2. Two existing fresh-initial files have different serialized file hashes; byte equality is not the tensor-equality test.
3. Encoder/Qwen identities, QA rows, stage exposures, optimizer resets, losses, recipient orders, scaling, readout, activity subsets, head initialization rules, and selection policies match.
4. Reference best checkpoints, scalers, predictions, manifests, and existing audit records still match their saved hashes. Account for relevant software/runtime differences; missing compatibility evidence must be disclosed and resolved before reuse.

The existing fresh-init file candidates are:

- Original curriculum `fresh-initial.pt`: SHA256 `9a15c51dfff123492e543ffe78bfe5b40a80ef150d21b8b0691bdf11c5df4384`.
- Original gradient-preflight `fresh-initial.pt`: SHA256 `f378593056bdad029e9f820066db698eb5997866355c1643fdb843d24cac4077`.

The old curriculum source explicitly checked their tensor equality. B2 must verify it again during CPU preparation, and must check `optimizer_steps == 0` where present. Neither file may contain learned alignment weights.

If the reference gate fails, **stop before training and report the mismatch**. A second, freshly trained correct-pairing pipeline is a separate, larger fallback requiring an explicit scope decision. Do not automatically double the run or quietly compare unmatched references.

## 8. Final evaluation and reporting

Lock all 12 new Validation selections before new activity Testing inference.

**Prespecified main comparison:** correct-pair minus B2 **mean macro-F1 at 565 labels in joint mode**, on the original 178 Testing scenes. Show every paired seed difference as well as the mean; do not require an arbitrary improvement threshold to call the study complete.

Required supporting results:

- Frozen-mode macro-F1 at both budgets and joint-mode macro-F1 at 140 labels.
- Pick and handoff precision, recall and F1; balanced accuracy, ordinary accuracy, confusion matrices; per-game results; every seed and mean ± sample SD. SD describes classifier-run variation, not a confidence interval for new games or alignment seeds.
- At 565 labels, the three new joint checkpoints also score the same locked 83 additional real events used in C. Compare with the saved correct joint results, separately from the original 178 scenes.
- Do not pool the 178 and 83 as independent evidence. The 83 share the same two Testing games and already represented possessions. No new labels, games, or categories are generated.
- No new mirroring/noise panel, test-time augmentation, augmentation training, calibration, threshold tuning, or all-budget label curve is included.

Both existing panels have been inspected during development. This is a development-informed follow-up, not untouched confirmation. One alignment seed and one donor map do not become three alignment replications because there are three classifier seeds. Inference and seed variation are descriptive; no significance or universal-generalization claim is planned.

### Interpretation fixed before running

| Possible result | Allowed interpretation |
|---|---|
| Correct pairing has higher F1 in frozen and joint modes | Correct pairing throughout alignment helps under both specified evaluations; negative supervision is not a neutral control |
| Correct pairing has higher frozen F1, but joint F1 is similar | The frozen representations differ in usable activity information; later adaptation reduces the observed gap, without proving the mechanism |
| QA is worse for B2, but activity F1 is similar | QA corruption affects the description task without a clear activity-F1 effect in this setup |
| Correct and mismatched conditions remain similar | No clear activity advantage from correct full-history pairing is established by this control |
| Results disagree by budget, seed, or metric | Report the disagreement; do not pick the most favorable panel |

Never train until B2 becomes worse, choose the worst donor seed, or replace the original B in the paper. Retain B2 as a separately dated extension.

## 9. Implementation and safety requirements before a future run

Use new driver/config/output paths; do not edit completed, source-locked A/B/C or historical trainers to turn them into B2. Default invocation must print a plan and write nothing. CPU preparation, model preflight, and actual training must require separate explicit modes; no automatic launch, scheduling, downloads, network calls, commit, or push.

CPU checks must cover donor bijectivity/incompatibility/history separation, preservation across cumulative stages, unchanged recipient inputs and correctly paired Validation, exact update/exposure counts, sampler/loss policy parity, source/reference hashes, and serialization-only versus tensor-equivalence handling. Test recovery on a small synthetic optimizer, not by beginning the real experiment.

A later model preflight must check masked prefix/padding and EOS, actual donor-token denominators, finite gradients for every family/projector parameter and all nine group vectors, frozen encoder/Qwen integrity, donor-independent generation prefixes, batch/single parity, loading, and a small measured throughput sample **without stepping an optimizer**. Freeze the complete protocol/source/data/donor/reference lock before training updates.

Retain strict projected-vector permutation tolerance `1e-4`, the disclosed post-Qwen feature-parity tolerance `2e-3`, and exact original-scene prediction replay checks. These numerical checks are not scientific robustness outcomes. Failure requires diagnosis, not a weakened gate.

Run one MPS workload at a time, offline, on the local M4 Pro. Use a held process lock, detached stdin, durable stdout/stderr, and verified process metadata for any later authorized launch. Save QA recovery state every 25 updates and activity recovery every 10: model, optimizer/counters, stage/epoch/order/position, Python/CPU/MPS RNG state, selection/patience, all donor/source/reference hashes, and completed-evaluation markers. Resume only incomplete work, without repeating completed stages. Independently replay saved metrics and predictions on CPU before declaring completion.

No hard deadline has been newly requested. An estimate or scheduling allowance is not a time cap. If a cap is later set, persist its absolute deadline once and never reset it on resume.

## 10. Estimated time on this machine

**With eligible existing correct-pair references: plan for approximately 12–18 hours; leave an 18–24-hour scheduling window. This is not a guaranteed upper bound.**

| Work | Planning estimate |
|---|---:|
| Five mismatched individual-QA stages, with original evaluations | 5–7 hours |
| Mismatched group QA, evaluations and final descriptions | 2.5–4 hours |
| Six joint activity fits | 3–5 hours |
| Frozen-feature extraction/six heads, preparation, preflights, final scoring/audit/report | 0.75–1.5 hours |
| **Arithmetic range before rounding** | **11.25–17.5 hours** |

These are historical extrapolations, not new measurements. The evidence and calculations are in `outputs/research/research-directions-2026-11-14/final_b2_design_runtime_2026_11_15.json`:

- Prior group-QA preflight: approximately 0.466 seconds per Training QA forward/backward, making 12,000 presentations about 1.55 hours **before** evaluations/checks/saves.
- The old individual curriculum's saved 7,619-second completion duration covers a **resumed process only**, not all five stages. Its preceding pause left 1,800 updates: the last half of stage 4 plus all of stage 5, approximately 16,800 Training presentations. Scaling that mixed-work duration by 37,200/16,800 gives about 4.69 hours as a rough individual-stage planning anchor, not a clean throughput benchmark.
- Existing six B joint fits used 4,271 updates over 93 epochs. They took fewer than the maximum possible 8,010 updates over 180 epochs. B2 may converge differently; do not shorten patience based on the estimate.
- The old 103-second frozen-head study used cached features. It does not mean new Qwen feature extraction is free.

If historical references cannot be reused and both full paths must be trained anew, a rough planning range is **24–36 hours**, not the 12–18-hour one-new-path estimate. That fallback is not automatically included. No claim is made that either path fits within an old study's 12-hour cap.

## 11. Stopping rule

After the six QA stages, the two prespecified activity evaluations, the locked secondary panel, and the independent audit/report, **stop regardless of whether correct pairing wins**. No extra seed search, altered corruption, retraining to worsen B2, added transformations, or changed metrics is automatically authorized.
