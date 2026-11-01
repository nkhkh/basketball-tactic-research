> 30 October execution update: three main runs A/B/C are now authorized and launched under configs/alignment_v2_temporal_team_training.json. See V2_TEMPORAL_TEAM_TRAINING_RESULTS.md/notebook60 and live.json for actual progress. D remains deferred. The historical design and illustrative budgets below are superseded by this executable protocol.

## Schedule correction — 30 October 2026

Temporal supervision is included throughout training, not introduced as a separate final stage. Mix all 3,000 new G1/G2/G3 questions from the first epoch, balancing exposure across movement, relationships and temporal descriptions. A/B/C use all nine temporal/group vectors for every new question; G1/G2 can ask about a specific window while G3 asks for the ordered changes across windows. Do not rewrite every basic question into a three-window summary. D alone collapses the same observations into three group vectors as the temporal control. A also retains all old individual QA on their original input path; B/C/D do not replay them. All prior proposals for sequential G1→G2→G3 stages are superseded. Exact batch composition, epochs, loss weighting, scaling and runtime remain to lock before optimizer updates. No training launched by this planning correction.

> Update 29 October: selected descriptions are now exported. Use **V2_TEMPORAL_TEAM_DESCRIPTION_DATASETS.md** and its versioned budget3000 files for the 30 October session. No training today; executable schedule and preflights remain pending. Earlier preparation counts and dates below are historical.

# Tomorrow: temporal team alignment experiment

Prepared 28 October 2026 for 29 October 2026 (Asia/Beirut).

**Status update, 29 October: team pooling and draft QA preparation are complete; no training or Qwen reader inference.** See V2_TEMPORAL_TEAM_PREPARATION.md and notebook55. Expanded full86300/27130QA and a nested3000/750budget subset are now prepared; see V2_TEMPORAL_TEAM_DATASETS.md and notebook56. Original600/module budget figures below are historical provisional illustrations; no optimizer schedule is locked. The schedule below remains a design. The1620-response controlled investigation is now complete; see V2_TEMPORAL_TEAM_WORDING_CONTROLLED_RESULTS.md/notebook58. Working answer forms are fullsentencesG1/G2 and short ordered sentencesG3; exactG3question phrasing is not robust to grading. No training launched. The144-generation wording investigation is now complete with weak confirmation; see V2_TEMPORAL_TEAM_WORDING_RESULTS.md/notebook57. Explicit within-window wording is only a provisional choice; gradient preflights and optimizer runs remain unlaunched. Nothing is scheduled or running. The study combines consecutive movement embeddings, NETS-style team pooling, and richer temporal descriptions. Thinking remains a later V3 study.

## What we learned and what stays fixed

Completed V2 is the reference: Qwen3-1.7B, frozen original epoch277 movement encoder, independently trained V2 MLP, non-thinking interface. Full player–Ball scope gives 60.71% mean Validation balanced accuracy over label subsets42/7/123. The matching V1 mean is58.17%. These are development results with substantial subset variability.

The layer investigation is finished. Layers14/21/28 scored57.15/57.61/60.71% respectively. Training-only CV selected21 but its Validation result was lower on all3subsets. Keep the existing last-input-position, final-layer28 readout; no further layer search is part of tomorrow's experiment.

Freeze the movement LSTM/interaction Transformer and Qwen throughout alignment. Train only separate alignment MLP branches. During subsequent activity evaluation, freeze each learned MLP too and train only small classification heads. No learned special-token rows, generated reasoning, larger model, task-aware encoder/MLP adaptation, downloads, Testing evaluation, promotion or push.

Preserve all original V1/V2 checkpoints and results. Starting checkpoint for warm-start arms is the fixed final V2 stage5 checkpoint recorded in outputs/alignment/alignment-v2-cumulative-qwen1.7b-nonthinking-2026-10-28/stage5/results.json; verify its SHA256 before copying weights. Do not use the original V1 MLP or an activity-adapted model as a start.

## Tomorrow's sequence

1. Audit and export real three-window examples and their coordinate-derived targets.
2. Run a bounded Training-only wording/presentation comparison, then disjoint Training confirmation.
3. Build the variable-length individual/group input paths and complete non-training preflights.
4. Lock the dataset manifests, schedules and compute budget in a separate executable protocol before any optimizer step.
5. Execute the fixed mixed-supervision training arms when the preparation is complete and the user has requested execution; save recovery states and results.
6. Run matched activity classification and write a plain-language report, separating observations from explanations.

The preparation and locked run specification are the first deliverables tomorrow. Full completion of all training branches is not promised within one day: rich answers and longer prefixes can increase runtime. Profile forward/backward cost without optimizer steps before committing the total budget. No separate two-epoch optimizer pilot.

## Inputs: real temporal observations, not repeated embeddings

Use three overlapping windows, each with10observed positions at0.12second spacing, so every encoder call uses its existing input shape. Run the same frozen encoder independently on each window. Do not split a96-dimensional vector, repeat one vector to invent time steps, or change the encoder to accept shorter histories.

A concrete initial extraction layout for a complete51-frame,25Hz,2second source is:

| Window | Source frame offsets | Actual observed span |
|---|---|---|
| Earlier | 0,3,6,9,12,15,18,21,24,27 | 0.00–1.08s |
| Middle | 12,15,18,21,24,27,30,33,36,39 | 0.48–1.56s |
| Later | 21,24,27,30,33,36,39,42,45,48 | 0.84–1.92s |

This layout is a proposal to verify against source availability and the observed-window policy before locking it. The middle window matches the existing activity offsets. The three windows expose17distinct sampled timestamps spanning1.92s, compared with the original middle window's10timestamps spanning1.08s. All compared new arms must have exactly the same observations. Recognition remains retrospective; no online/causal detection claim.

Existing H10 QA records do not automatically contain the extra context. Locate and verify the underlying observed trajectories. Prefer non-activity-selected Training histories for alignment; do not choose QA scenes using pick/handoff labels or activity difficulty. If only event-selected longer windows are available, explicitly document that selection and its implications before locking the experiment. Do not invent extra coordinates, fetch new data automatically, or use Testing to fill missing context. Check game splits, stable player identity/roles across windows, attack-direction normalization, observed-frame membership and float32 targets.

The windows overlap. Targets and descriptions must refer to the named windows and their real timestamps, not claim three independent non-overlapping phases. Targets use only the union of frames actually supplied to the encoder, not unobserved intermediate or future samples. Existing recorded/extrapolated Ball coordinates remain a documented uncertainty, not verified possession evidence.

## Team pooling and MLP compatibility

For every window, take the encoder's contextual outputs after its interaction Transformer:

- Sum the five offense vectors: one96-dimensional vector.
- Sum the five defense vectors: one96-dimensional vector.
- Keep the separate96-dimensional Ball vector.

Apply the same branch-specific96→512→2048 GELU MLP to each vector, giving9continuous movement tokens across the3windows:

```text
Earlier window: Offense [vector]  Defense [vector]  Ball [vector]
Middle window:  Offense [vector]  Defense [vector]  Ball [vector]
Later window:   Offense [vector]  Defense [vector]  Ball [vector]
```

These are injected continuous embeddings, not numeric lists printed in the prompt. Use fixed ordinary team/time text markers initially. The LLM token width remains2048; the number of movement tokens changes. A three-vector concatenation would be288dimensions, but this plan keeps three separate96-dimensional blocks so the original MLP architecture remains compatible.

Do not add measured coordinate/statistical facts as extra text inputs in the primary experiment. Those facts are permitted in the separate reader probes only. A statistics-text input arm would be a later separately declared study, since it creates an additional information pathway and can reveal alignment targets directly.

Pooling has no trainable parameters; no encoder retraining is needed. Pool after contextual interaction modeling and before MLP projection. Sum-before-projection differs from sum-after-projection. The primary definition is sum pooling; measure its magnitude relative to individual vectors. Any required fixed scaling must be specified and applied identically across arms before optimizer execution, never selected using Validation. Check within-team permutation invariance and preserve temporal order.

Individual questions still receive their original one/two individually named object vectors, with original wording, labels and donors. Group questions receive group vectors, with the appropriate window names. Variable sequence length is an input-builder change, not a change to MLP input/output width. Do not ask which named player moved or received possession when supplying only team sums.

## Questions and richer descriptions: point3 is included

Introduce three cumulative new modules, each retaining earlier grouped questions:

| New module | Basic targets | Richer targets introduced |
|---|---|---|
| G1: group movement | Team-centroid x/y movement; team spread; Ball direction within named windows | Short factual descriptions with explicit team/window roles |
| G2: temporal relationships | Compare window trends; Ball distance to offense/defense centroids | Describe changes across earlier/middle/later windows |
| G3: temporal summaries | Combine previously introduced quantities in declared templates | Short multi-clause descriptions preserving the order of changes |

For example, after calculating the corresponding source facts: “Across the earlier and later windows, the Ball becomes closer to the offensive team's center, then farther away.” This is an illustrative target, not a measured example. Choose wording that distinguishes centroid distance from distance to every individual player.

Define team spread explicitly, e.g. RMS distance of players to their team centroid. Fix coordinate directions, motion thresholds, near ties and pattern-combination rules in the data manifest. Use deterministic, auditable coordinate-derived text; an LLM does not invent gold descriptions. Avoid unnecessary numerical exactness in generated answers and define a canonical description grammar for scoring.

Do not add activity names, participant identities, provider event metadata or future prediction targets. Team-centroid approach or a nearest-player change does not establish a pass, possession or a handoff. Questions about two specific attackers belong to an individual-token path, not the pooled-only group dataset.

## Bounded wording/presentation investigation

Use the installed frozen1.7B model in the actual non-thinking interface. Compare two predeclared numerical-text presentations: a chronological table and structured chronological clauses. The facts and questions must be identical. This tests the reader/wording only; numerical facts used for these probes are not copied into embedding-alignment prompts.

Proposed cap:36fixed Training question/history cases per format, followed by72new cases for confirmation of the selected format,144generations total. Select and save case IDs and target-pattern balancing before inference, once families are implemented. Screen and confirmation histories must be disjoint by source-window ID; report nearby-window/source-game overlap and prior-probe reuse rather than treating them as independent benchmark samples. No Validation/Testing prompt search.

Use fixed greedy decoding and a declared non-thinking output cap, provisionally128tokens for short descriptions. Compare factual claims, temporal order, role attribution, completion and latency; keep exact canonical-form and conservative meaning scores separate. Use semantic facts rather than superficial wording overlap as the main check. No unbounded search or new model download. Weak reader performance is a recorded diagnostic, not an inherited arbitrary90%gate or permission requirement. Data/target ambiguity and execution/numerical errors must be resolved before training.

## Three main training arms and one necessary temporal control

| Arm | Initialization | New training | Question addressed |
|---|---|---|---|
| A: warm mixed | Copy of fixed final V2 MLP | All3000old individual/Ball QA retained plus cumulative G1/G2/G3 | Can group/temporal learning extend V2 while retaining its earlier skills? |
| B: warm group-only | Same V2 weights as A | Cumulative G1/G2/G3 only | Does individual replay help or interfere? |
| C: fresh group-only | Fresh seed42 MLP, same architecture | Same cumulative G1/G2/G3 only | Can grouped alignment work without prior individual alignment? |
| D: collapsed-time control | Same V2 weights as B | Same grouped examples/targets and schedule as B, but temporal features aggregated before projection | Does preserving window order help beyond access to the same observations? |

B inherits individual alignment even though it receives no individual questions during extension. C is the genuinely group-only training history. A versus B tests replay under a matched start. B versus C tests initialization under the declared optimization protocol, not a universal warm-start advantage. D is a control matched to B, not an extra model-size or thinking sweep.

For D, average the three96-dimensional window-context vectors within each group before projection, yielding3group tokens rather than9. Use the same source windows and fixed generic group text; omit time-specific input markers that would imply separate observations. Train D on the same questions as B, including temporal questions, to measure what the collapsed representation permits. It can retain aggregate/context information and is not assumed incapable of learning. This comparison tests the temporal tokenization package, including token count/compression, not a pure mathematical order effect. A shuffled-window inference diagnostic can supplement it, but cannot replace a trained matched control.

Preserve existing V2 as a historical middle-window anchor. Its60.71% result is not a context-matched causal comparator for the new longer-observation interface. An individual-temporal/hybrid representation remains a later follow-up if team pooling hides local interactions; do not silently add it to this first study.

## Provisional cumulative budget to finalize before training

A concrete starting inventory is600Training/150Validation new QA per module, giving600→1200→1800grouped Training QA. Target counts remain provisional until source support and pattern balance are verified. Rich descriptions are actual supervised answers, not masked generated thinking. All previous examples appear once per epoch; do not replace full replay with a small subset.

Propose4fixed epochs per new module, no best-Validation epoch selection, no separate optimizer pilot. A contains3600→4200→4800Training QA; B/C/D contain600→1200→1800. One matching batch construction uses2examples from each old/new module: A batch12/14/16; B/C/D batch2/4/6; microbatch1. With600examples per module these give300updates/epoch,1200updates/module,3600updates/arm. All grouped examples have the same order/exposure counts across arms, while A has additional replay. Across4arms this illustrative schedule is14400updates and93600question presentations; it is not a promise of one-day runtime or a locked executable config.

Before training, freeze exact counts, batch construction, loss weighting between old short answers and new descriptions, learning-rate schedule, weight decay, clipping, seeds and target-token caps. Longer descriptions must not silently dominate through token count. The primary initialization comparison should use the same declared schedule; if different schedules are used, report a practical-pipeline comparison rather than isolating initialization. Do not choose schedules using Validation or claim equal total compute: A necessarily contains additional replay, and D has fewer prefix tokens.

Only the first initialization differs among arms; within an arm each new module continues the preceding fixed final weights. Use fresh optimizer state per module, seed42 ordering and separately named checkpoints. Cache frozen encoder context features only; recompute projected embeddings as MLP weights change. Save optimizer/shuffle/order/position recovery state regularly, plus fixed final module checkpoints. No score-based automatic model change, extra epochs or skipped weak-QA arms.

## Non-training preflights before optimizer execution

- Reconstruct all exported targets at recorded and float32 precision; verify observed-frame membership, source IDs, game disjointness and all old QA replay.
- Verify role/window/vector association, masks, padding and supervision of complete canonical answers plus EOS only.
- Check variable one/two/three/nine-vector inputs, permutation invariance within teams, and temporal-order-sensitive target examples.
- Verify gradients reach the intended MLP through frozen Qwen; check group scale, finite loss/gradients, memory and runtime without optimizer steps. Verify encoder/Qwen weights and all originals unchanged.
- Declare matched/zero/source-contrasting controls for each new family. Swaps/shuffles must have valid recomputed targets or be labeled counterfactual perturbation diagnostics, not casually treated as real relabeled scenes.

Archive the locked protocol, selected IDs, sources/hashes and preflight results before launching any branch. A failed numerical/data check requires a repair; it does not authorize silently dropping a module or changing the question set after seeing Validation.

## Activity evaluation and reporting

Task remains provider `picks` (includes pick-and-pop) versus `handoffs`, not three-class NETS and not expert-verified pick-and-roll-only detection. Keep the same565Training/184Validation event selections and140-label subsets42/7/123, provided longer-window completeness holds for every selected scene. No branch-specific filtering; if any scene is unavailable, use a declared common intersection and recompute all matched references rather than borrowing old numbers.

Use the same observation windows for A/B/C/D, ordinary input text, explicit Ball access, final-layer last-position2048readout and head initialization rule. Freeze every backbone/MLP; train only classification heads with each selected Training subset's own scaling/class weights,8fixed epochs/144updates and the existing Adam/L2/clipping/batch protocol. Keep original cached results separate from newly fitted controls.

Primary results: final G3 checkpoint per arm, balanced accuracy/macroF1, per-class recalls, per-game metrics, all3subset values, paired differences and mean±subsetSD. Intermediate G1/G2 QA are learning curves, not Validation-selected alternative winners. Add matched pre-Qwen pooled features/direct-head controls to check whether Qwen improves accessibility; account for differing feature widths. Report old QA retention for A/B and diagnostic transfer for C (C had no previous individual skill to forget). Rich-answer evaluation separates factual correctness, temporal order, role attribution and completion.

Replay saved predictions/metrics, verify original hashes, and produce V2_TEMPORAL_TEAM_RESULTS.md plus a saved-only notebook section after execution. Report failed/weak arms as well as successful ones. One MLP seed per initialization and3label-subset seeds are development evidence, not3independent alignment repetitions or statistical proof. No automatic promotion or next experiment.

## Tomorrow's expected outputs

1. Audited real examples and a fixed group/temporal question specification.
2. Bounded wording results with exact cases and limitations.
3. A verified input/gradient path and an executable locked budget, with measured time/memory estimates.
4. Separately saved A/B/C/D runs if launched, their matched classification results and an understandable report. If preparation takes the session, leave an exact recovery/next-action handoff rather than declaring unrun training complete.

This plan supersedes the earlier static three-team-token/fresh-only suggestion in V2_TEAM_POOLING_METHOD_REVIEW.md. It incorporates the user's later clarification: warm mixed, warm group-only and genuinely fresh group-only arms, with point3's richer descriptions included.
