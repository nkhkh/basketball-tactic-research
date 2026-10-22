# Implementation and research plan

Status: revisable plan, updated 22 October 2026. Read PROJECT_CONTEXT.md first. Movement pretraining and Validation follow-ups are complete; the selected epoch-277 encoder is saved and frozen. The frozen-feature diagnostic is complete and does not demonstrate a tactic-classification benefit from pretraining; review EMBEDDING_PROBE.md before further representation/alignment work. Local Qwen3-0.6B setup and GPU embedding/gradient checks are complete; language alignment remains untrained. Dated updates below supersede the original phase proposals.

The user is still shaping the research idea, and methodologies are expected to change. These phases are a revisable roadmap. Architectures, classes, alignment objectives, and evaluation scope can change as we inspect data and run small pilots. The underlying intent is to test whether learning from basic trajectories with language-informed methods helps activity labeling. Provider annotations are suitable reference labels for an initial exploratory comparison, with their provenance disclosed. An independent expert audit is optional additional validation, not a prerequisite for that comparison.

## Phase 1: Audit one game and settle labels

Progress: imported all ten games and upstream documentation, verified source checksums, and saved the source commit in the import manifest. Game 114099 has been streamed successfully, its raw event families counted, and its first pick matched to tracking. A 125-frame example window and inspection report are saved. This completes the import and initial structural check, not the full quality audit or label policy. Read DATASET_GUIDE.md for loading instructions.

Subsequent check: streamed all ten tracking files and reverified all source checksums. All pick/handoff centers match tracking and contain the named participants. Complete 125-frame windows with stable ten-player sets exist for 1,496 picks and 407 handoffs. This supports exploratory modeling, with window selection, class mapping, quality filtering, and language target construction still open. Detailed results are in `outputs/data_inspection/DATASET_AUDIT.md`.

Retrieve one game's metadata, dynamic events, and compressed tracking from the basketball repository. Record the repository revision, license, and file checksums. Confirm actual schemas, frame timing, identity consistency, missing data, and coordinate conventions.

Count picks, handoffs, combined events, and candidate other windows. Animate a few examples on a court to check synchronization and whether the selected windows contain useful movement context. Compare 3-, 5-, and 7-second candidate windows using training examples before settling on a duration. These durations are exploratory suggestions.

Write a label policy covering strict pick-and-roll versus the broader on-ball-screen category, combined events, overlapping events, and how to sample other windows. Excluding ambiguity is a reasonable first experiment, but disclose how much data this removes and how it changes the evaluated population.

**Completion evidence:** a short data-audit report, example trajectory plots, class counts, and a versioned label policy. Proceed once the audit establishes usable synchronized examples for the intended comparison. If expert labeling becomes necessary, document it as a scope change rather than silently treating provider annotations as expert labels.

## Phase 2: Build the dataset and freeze evaluation partitions

Process all available games using the audited schema. Separate live-play stretches and preserve player identity within each window. Exclude windows crossing substitutions or breaks unless the model explicitly handles them. Normalize units and attacking direction using information available independently of the target label.

Suggested input tensor: `[samples, time_steps, 11_objects, features]`, with coordinates, motion features, team/object indicators, and validity masks. Ball height can be retained as a ball-specific feature. Document whether detection flags or error estimates are input features or only filtering criteria. Do not use player IDs as numerical predictors of tactics.

Keep an example manifest with game, period, source frames, chance/possession grouping, event ID where applicable, label, quality flags, and exclusion reason. Event metadata serves sampling and evaluation bookkeeping, not predictive input.

Assign whole games to training, validation, and test before model fitting. A possible starting allocation is 6/2/2, subject to adequate class support. Inspect training/validation availability and freeze the split before examining test performance. If ten games cannot support a credible single split, use a predefined grouped cross-validation protocol instead and keep tuning separate from each evaluation fold.

Fit normalization only on training data. Save exact partitions and label subsets. Deduplicate highly overlapping samples and ensure no source event or possession crosses partitions. Padding and short-gap interpolation require explicit masks and documented limits. Do not interpolate across long missing stretches.

**Completion evidence:** a dataset card, preprocessing configuration, manifests, split files, and eligible sample counts per game/class.

## Phase 3: Establish conventional baselines

Run a majority-class reference and a simple classifier using movement features. Build an LSTM-only model, then the LSTM + relational Transformer model. Use small models first so data and label issues can be diagnosed quickly.

Check tensor dimensions, masks, class mapping, and a tiny-subset overfit check to establish that the training loop can learn. Evaluate on validation games and inspect class-specific errors. Tune without accessing test results.

Use optional self-supervised future-motion prediction on training games for both conventional and language-informed models. Save the shared starting encoder checkpoint. A randomly initialized and a self-supervised baseline help show what pretraining contributes.

**Completion evidence:** reproducible commands/configs, working checkpoints, validation predictions, and an error analysis. Call this NETS-style unless the full original method has been reproduced.

## Phase 4: Build trajectory-language alignment

Write a deterministic description generator using only trajectory-derived facts. Use anonymous within-window object IDs. Describe relationships over time, not only global averages. Keep target words and provider tactic metadata out of the text. If estimating possession, quantify the estimator's limitations and allow uncertainty rather than asserting ownership from proximity alone.

Check examples manually for factual consistency. Train the projector to condition the frozen LLM on trajectory prefixes and predict these descriptions. Start with the shared frozen encoder. Choose pooling and the prefix-token count on validation data. Keep any encoder fine-tuning as an explicit additional condition.

Verify the LLM interface, attention masks, positional handling, gradient flow, and language-loss masking before a large run. Cache text targets and compatible features where that does not change trainability.

Evaluate alignment using held-out validation pairs, description fidelity, and downstream performance. A falling alignment loss alone does not prove tactically useful features.

**Completion evidence:** a versioned description generator, alignment configuration/checkpoint, examples of factual output, and a successful downstream feature extraction path.

## Phase 5: Run the label-efficiency comparison

Use nested stratified training subsets at the chosen budgets, sharing exactly the same examples between methods. Repeat with several subset seeds and training seeds if compute permits. Aim for at least three runs per condition, documenting any reduction. Count unique source events as well as windows so duplicated windows do not inflate the apparent label budget.

| Condition | What it tests |
| --- | --- |
| Conventional encoder + classifier | Main trajectory reference |
| Same self-supervised encoder + classifier | Value of unlabeled movement learning |
| Matched projector + classifier without language training | Whether added architecture alone explains gains |
| Aligned trajectory prefix + frozen LLM features + classifier | Main language-informed approach |
| Shuffled trajectory-description pairing, if feasible | Whether correct movement-language pairing matters |

Where methods use different input information or substantially different training costs, disclose the difference. Keep comparable tuning effort, validation rules, and stopping criteria. Record compute/time as well as predictive performance.

Report macro-F1, per-class precision/recall/F1, accuracy, confusion matrices, and performance versus absolute label counts. Include variability across seeds. With enough evaluation games, uncertainty estimates should account for game grouping rather than treating correlated windows as independent.

**Completion evidence:** per-run results, saved predictions, label-efficiency curves, and an analysis of whether any improvement persists at small budgets. No minimum improvement is assumed.

## Phase 6: Evaluate direct LLM classification

Feed projected trajectory prefixes to the same frozen LLM with a fixed prompt and an explicit permitted class set. Evaluate zero-shot and a small fixed few-shot setting. Use demonstrations only from the permitted training subset and count their labels. Prefer scoring allowed class strings where supported, or parse constrained outputs and report invalid-output rates.

Add trajectory-description text prompting as a separately named comparison if feasible. Identify whether the text is generated deterministically from trajectories or predicted by a model. Do not place event labels or the answer into the description.

Inspect sensitivity to prompt wording on validation data, then freeze prompts for evaluation. Keep classification scores separate from qualitative generated explanations.

**Completion evidence:** saved prompts, demonstration IDs, predictions, invalid-output counts, and the same classification metrics used for the other models.

## Phase 7: Write the research results and reproducibility package

Explain the exact sample construction, annotation provenance, exclusions, model architecture, budget accounting, and deviations from the proposal. Separate measured results from expectations. Report negative findings and limitations alongside positive findings.

Deliver configs, environment/version records, runnable preprocessing/training/evaluation scripts, split manifests, results tables, figures, and a methods/results draft. Verify references and the claimed publication venue separately. A trajectory viewer may help demonstrate the work after the experimental pipeline is reliable.

## Proposed code layout when implementation begins

```text
configs/                  # data, model, alignment, and experiment settings
data/raw/                 # downloaded originals, normally excluded from Git
data/processed/           # tensors, manifests, and split/budget files
notebooks/                # marimo interface: explanations, exploration, experiment controls
src/data/                 # loading, preprocessing, windows, label policy
src/models/               # encoder, classifier, projector, LLM interface
src/language/             # factual descriptions and prompt definitions
src/training/             # self-supervision, alignment, classification
src/evaluation/           # metrics and budget comparisons
outputs/                  # checkpoints, logs, predictions, figures
docs/                     # audit, dataset card, decisions, results
```

Most directories above are a plan. `notebooks/research.py` now exists as the main marimo interface; see MARIMO_GUIDE.md. Reusable processing and model functions can eventually live under `src/` and be called from notebook cells, allowing the user to work through one interface without duplicating implementation.

## Suggested learning order

First understand the dataset and trajectory plots. Then learn tensors, classification loss, and train/validation/test separation. Next study LSTMs, relational attention, and embeddings. After a baseline works, learn frozen models, gradient flow through a projector, and language alignment. Finally study label-efficiency experiments and interpretation of uncertainty.

## Scheduling and decisions

Schedule by milestones rather than dates until the class deadline and available weekly time are known. Data audit and label definitions come first. Baselines come before alignment. Full experimental runs come after a small pilot proves the interfaces work. Direct LLM inference remains a separate research objective, with feasibility and any limitations explicitly reported.

Information needed before sizing the implementation: course deadline, existing Python/ML experience, available RAM/GPU or cloud compute, and supervisor expectations concerning provider labels versus expert validation.

Decision log, 10 October 2026:

- User agreed to all ten players remaining in the offensive half and asked for usable data/split counts. Implemented a streaming two-second inventory, recorded attack-direction evidence and required rotations, and added marimo inventory/recompute/split-preview controls. Results: 9,575 disjoint movement windows; 1,268/388 eligible pick/handoff windows, or 1,185/309 after the disclosed combined/cross-target-center exclusions. See TWO_SECOND_HALFCOURT_AUDIT.md. No final label policy, split, normalized tensors or training pairs have been frozen.

- User requested browsing multiple labeled/arbitrary and overlapping windows for preprocessing decisions. Added searchable event selection, manual start, navigation step and Previous/Next controls, retained overlapping annotations, and exposed incomplete/gapped tracking. Verified window selection and real app navigation/event/manual controls. Changed exploration updates to autorun after manual editor startup; future training remains explicitly gated. No preprocessing label policy or model was implemented.

- User authorized visualizing all ten players and the ball over two seconds. Added notebook section 5 and an embedded HTML viewer asset. Verified 51 samples spanning 2.00 seconds, stable IDs, current coordinates, slider midpoint/end, and playback. This is visualization only; LSTM inputs and window duration remain open.

- Reviewed the user's supplied NETS v1 and SensorLLM v4 PDFs to guide feature selection. NETS starts from x/y histories and uses 10 time steps at 0.12-second spacing; our 125-frame window is an open adaptation. SensorLLM aligns frozen Chronos embeddings with automatically generated numerical-trend QA text; replacing Chronos with a basketball encoder requires a new design. Next learning milestone: agree on an LSTM input specification and its learning objective before implementing tensors or models.

- User requested creating and pushing a GitHub repository, then clarified the owner must be `nkhkh`. Created private `nkhkh/basketball-tactic-research`; prepared the initial project snapshot with data and environment exclusions. This records the existing exploratory workspace, with no model implementation added.

- User chose marimo and explicitly authorized setup. Installed marimo 0.25.1 in a Python 3.11 project-local environment, recorded exact dependencies, and created an explanatory starter notebook. Verified that it executes using the imported dataset. No training or model implementation was added. Next: walk through the notebook together before adding representation or modeling code.

- User clarified that the idea is still evolving and methodologies are expected to change. Recorded all existing design choices as revisable working options and dataset caveats as limits on interpretation, not blockers to exploration.

- Documented the tracking-based scope from the supplied sources.
- Recorded the user-confirmed dataset: https://github.com/SkillCorner/opendata-basketball. All planned trajectory processing uses basketball coordinates.
- Recorded annotation provenance and overlapping-category concerns.
- Recommended Python, PyTorch, and a frozen open-weight LLM with a learned projector.
- Left checkpoint selection, class mapping, windows, budgets, and hardware requirements open pending an audit.
- Subsequently imported the complete public release: 64 verified files, approximately 396.4 MB, source commit `4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66`. Added import/inspection scripts and a dataset guide. Raw event counts are 1,520 picks and 417 handoffs. Saved a one-game report and example window. No package installation, model training, or changes to the supplied PDF/PPTX performed.

## Data preparation update — 11 October 2026

User authorized valid-only visualization and actual preparation. Implemented
`src/data/preparation.py`, marimo sections 7–8, and `DATA_PREPARATION.md`. Exported
normalized x/y windows under `data/processed/two_second_v1/` with shape [51,11,2],
stable sorted offense/defense IDs and ball, canonical attack toward negative x.
All ten players remain in the attacking half; user explicitly reconfirmed ball
coordinates must be complete but ball may cross midcourt. Height/speed/detection
remain separate; no interpolation or fitted scaling. Provider possessions supply
roles/direction, an assumption to disclose. Raw files preserved.

Saved provisional sorted-game 6/2/2 allocation in the prepared manifest and
`configs/data_preparation.json`; compact report in preparation_summary.json.
Verified zero source games/frames/possessions/events shared across partitions.
9,575 disjoint movement windows and 1,268 pick/388 handoff candidates exported
as separate overlapping collections (11,231 records, not independent samples).
Combined/cross-target flags retained; no final labels or other class. No future
prediction pairs, PyTorch models or training. Preparation reruns only through
an explicit notebook button; browsing reads saved exports. All exported records
and full notebook execution verified. Earlier statements that normalized samples
or saved splits do not exist are superseded by this update; the split is still
revisable and not frozen for evaluation.

## NETS-style movement pairs — 11 October 2026

User authorized a separate first-trial notebook for preparing movement-learning
data with NETS sampling and beginner explanations. Added
`notebooks/movement_pretraining.py` (exploration notebook preserved), reusable
`src/data/movement_pairs.py`, and MOVEMENT_PRETRAINING.md. L=10 input positions,
every third 25-fps raw frame (dt=.12s); nominal 1.2s segments have 1.08s
first-to-last position spans, history stride 30 raw frames. H=10 default with
H=20/40 alternatives exported. Future targets are stepwise x/y velocities,
not scalar speed. Full raw history+future interval is complete, stable-ID,
same possession/period and all-ten-player attacking-half; ball can cross midcourt.
Provider possessions with endpoint span under 3 s excluded. All objects rotated
together; no fitted scaling, smoothing or tactic-label-based sampling.
NETS adaptations include provider possession boundaries, ACB data, additional
continuity checks and per-run downsampling anchoring. Not a full reproduction.

Saved pairs under ignored `data/processed/nets_movement_v1/` with manifest
source intervals, audit/split hashes and provisional existing whole-game split.
Counts train/val/test: H10=9324/2879/2881; H20=8106/2486/2499;
H40=5912/1798/1812. Inputs are disjoint within each horizon; futures can overlap
other examples inside a game, never across partitions. Horizon collections reuse
movements and are not additive independent examples. Five meaningful unit tests
and validation of all 37,697 records passed, including velocity integration.
Notebook explains selection, shows arrays and true past/future, calculates
velocity and optionally converts to tensors only if PyTorch is installed.
No PyTorch installation, models or training yet. Rebuild explicitly gated;
ordinary browsing reads cached exports. Earlier claims that future pairs do
not exist are superseded. Methodology and split remain revisable.

## PyTorch setup and trainable movement model — 11 October 2026

User authorized installing PyTorch and preparing the model/training code for a
later training run, with beginner explanations and documentation. Installed and
pinned torch 2.14.1 and numpy 2.4.6 in the existing Python 3.11 environment.
Added src/data/torch_dataset.py (partition-specific tensor Dataset/DataLoader,
manifest provenance checks), src/models/movement.py (shared LSTM, role indicators,
Transformer, three shared role heads and group pooling), configs/movement_model.json
and src/training/movement.py (joint velocity-MSE training and validation, Adam,
gradient clipping, validation-selected checkpoints and run provenance).
This is a small NETS-style CPU trial: LSTM hidden 64, model dimension 96, two
Transformer layers/four heads, batch 32, H10, Adam 5e-5, proposed five epochs.
Role projection and standard PyTorch Transformer are disclosed adaptations.
Notebook sections 7–9 explain tensors/model/training; model preview is explicitly
gated, eval/no_grad only. train_movement requires allow_weight_updates=True;
no notebook cell calls it. Training and Validation only; Testing stays separate.
Read PYTORCH_GUIDE.md. Nine unit tests passed including synthetic gradient flow,
role-permutation behavior, no validation updates and explicit training opt-in.
Real H10 Training loads 9,324 examples and completes a forward/MSE calculation;
marimo static check and full notebook export passed. No real-data optimizer
updates, research training, learned checkpoints, language alignment or tactic
classification have run. Synthetic optimizer checks only test the code. Earlier
statements that PyTorch/models/training code are unimplemented are superseded.
Methodology, data split and model sizes remain revisable; continue learning-first.

## First movement training completed — 22 October 2026

User explicitly authorized a real-batch training check followed by the full first
training run. Completed first-training-2026-10-22: five epochs, H10, all 9,324
Training examples / 2,879 Validation examples, existing small CPU model/config.
A disposable model first received one real Adam update (eval MSE 25.0696 to
24.9901), verifying LSTM/Transformer/head changes. Full training started fresh.
Best epoch 5; validation velocity MSE 19.8479 untrained to 15.1610 trained;
constant-velocity baseline 15.3443. Trained ADE/FDE 2.5067/4.4386 feet; baseline
1.6660/3.7949 feet, so position forecasting still favors the baseline. Lower
velocity MSE alone does not establish superior forecasting or tactic recognition.
Losses still falling; five epochs do not establish convergence. No Testing
evaluation, language alignment or classifier training. Provisional game split
unchanged; no reimport or preparation. CPU epoch loop/final evaluation 21.5 s.

Read FIRST_TRAINING.md and outputs/training/first_training_2026_10_22.json.
Weights/provenance/history saved under ignored outputs/checkpoints/movement/
first-training-2026-10-22/. Saved best checkpoint reloaded and evaluated.
Training function now saves diagnostic step, initial/final validation metrics,
constant last-observed-velocity baseline, integrated ADE/FDE and timings.
Explicit CLI: python -m src.training.movement --run-name NEW_NAME --train.
Existing run names cannot be overwritten; new runs start fresh, not resume.
Notebook section 9 explains training and new section 10 reads saved results;
opening/browsing/preview never restarts training. Full notebook export and static
check passed. Ten unit tests passed including known-answer displacement metrics.
Earlier no-real-training/no-learned-checkpoint statements are superseded.
Methodology remains evolving; explain results before further experiments.

## Full movement run and beginner notebook — 22 October 2026

User requested moving beyond the short trial to complete training/testing even
if slow, with all technical terms explained inside the notebook for a non-AI
student. Completed full-training-2026-10-22 from fresh seed-42 weights with the
same architecture/H10/game split: 9,324 Training, 2,879 Validation, 2,881 Testing.
New configs/movement_full.json: max 200 epochs, early-stopping patience 15,
absolute min_delta .001, LR halving with plateau patience 5 (after six bad epochs),
minimum LR 1e-6. No smoke step repeated. All LSTM/Transformer/heads trained jointly.
Completed 200 epochs / 58,400 updates; reached predefined cap, not early stopping.
Best Validation epoch 198; plateau/global convergence not established. Initial
LR 5e-5 became 2.5e-5 at epoch 152. Epoch loop/final Validation took 778.4 s.
After all selection/stopping, reloaded best checkpoint and evaluated Testing
once with explicit opt-in. No test-driven tuning in this run. Testing is now
an exposed benchmark; disclose this in future experiments and do not claim it
is unseen when making later choices. run_epoch still rejects Testing data.

Validation model MSE/ADE/FDE: 7.3206/1.1666/2.5633; baseline
15.3443/1.6660/3.7949. Testing model: 7.1258/1.1387/2.4890; baseline
15.0471/1.6278/3.7016. MSE units (ft/s)^2, distances feet. Testing improvements
52.6% velocity MSE, 30.0% ADE, 32.8% FDE versus constant last observed velocity.
One seed, two Testing games; correlated windows, provider-derived roles and
aggregate ball/player metrics remain limits. No tactic classifier/language alignment.

Read FULL_TRAINING.md and outputs/training/full_training_2026_10_22.json; weights
and logs under ignored outputs/checkpoints/movement/full-training-2026-10-22/.
Original pilot preserved. CLI supports --config configs/movement_full.json and
separate --evaluate-test; no repeats needed to inspect saved results. Code hashes
recorded with config/data provenance. Eleven code checks passed including a
controlled stopping/scheduler/checkpoint-order test; full notebook export/static
check passed. Notebook section 11 embeds TRAINING_WALKTHROUGH.md in full, covering
all key technical terms, tensor shapes, architecture, code operations, batches,
epochs, gradients, loss, optimizers, stopping and metrics. Section 12 displays
saved full-run learning curve, scores and epoch history with read-only refresh.
No notebook cell automatically trains or reevaluates Testing. Earlier statements
that Testing was untouched or only five epochs exist are superseded.

## Validation follow-up in progress — 22 October 2026

User authorized three follow-ups: rolewise Validation diagnostics/paths, two
matched seed repeats, and conditional longer training, plus worked LSTM and
Transformer examples inside marimo. Seed 7 then seed 123 are running sequentially
with the original 200-epoch config (only seeds changed), eight CPU threads, no
Testing evaluation. Runs validation-seed-7-2026-10-22 and validation-seed-123-2026-10-22.
Original seed-42 Validation improved 3.7% over its last 50 epochs relative to the
previous 50 and best epoch198 was recent, satisfying declared >=1% extension gate
with new best in final15. Saved outputs/training/extension_decision.json.
Validation-only extension is running from original best198 to max total400,
same optimizer/scheduler/stopping settings. Legacy source lacks RNG/scheduler
snapshot; src/training/continuation.py explicitly requires legacy opt-in, restores
weights/Adam, reconstructs scheduler from saved Validation history, restarts RNG/
shuffling and discloses warm restart. New best.pt/last.pt retain full scheduler,
Torch/loader RNG, early-stop state/history for exact CPU epoch-boundary resume.
A split-versus-uninterrupted synthetic test passed bit-for-bit; 13 code checks pass.
Do not mistake the legacy extension for exact uninterrupted training.

Original-checkpoint Validation diagnostics saved under outputs/training/
validation_diagnostics/: role/per-game metrics, nine Matplotlib trajectory plots,
actual embeddings and artificial input demonstrations. Attackers ADE/FDE
.9736/2.2557 ft; defenders .9431/2.1480; ball 3.2496/6.1783. All improve versus
constant velocity; individual forecasts can be worse. Plots selected at10/50/90th
percentile window ADE, fixed slots0/5/10; disclose selection. Matplotlib3.11.2
installed/pinned for standard figures. New notebook13 role diagnostics/plots,
14 worked LSTM/Transformer lesson with saved outputs,15 follow-up summary loader.
No Testing replay, no data reimport, no labels/classifier/language alignment.
Final seed/extension results still pending; update this log when they finish.

## Validation follow-up completed — 22 October 2026

All three authorized follow-ups finished. Matched 200-epoch runs for seeds42/7/123
use identical data/split/config except seed, core source hashes, Torch version and
eight-thread settings. Selected epochs198/197/196 respectively. Validation
MSE7.3206/7.3803/7.4200; ADE1.1666/1.1627/1.1754 ft; FDE2.5633/2.5565/2.5743 ft.
Mean +/- sample SD across seeds: MSE7.3736 +/- .0500, ADE1.1683 +/- .0065 ft,
FDE2.5647 +/- .0090 ft. Scores are stable on this split; no game-level significance
or embedding/classification quality is established. This is not an ensemble.

Conditional seed42 warm restart from original selected198 added80 epochs/23,360
updates and stopped at278 using15-epoch meaningful-improvement patience. Numeric
best epoch277; MSE7.1815, ADE1.1309 ft, FDE2.5098 ft. Tiny numeric improvements
after263 did not reset .001 patience. Compared with original: MSE improves1.90%,
ADE3.06%, FDE2.09%; modest gains support ending this extension. Old199–200 are
not part of the branch. Optimizer restored, scheduler reconstructed from old
Validation history, RNG/shuffling explicitly restarted because legacy state absent.
Native continuation snapshots now support exact CPU epoch-boundary resumption
with compatible code/data/runtime. Original checkpoints preserved.

Lowest Validation-MSE candidate: outputs/checkpoints/movement/
validation-extension-seed-42-2026-10-22/best.pt (epoch277). No new Testing score
exists for this candidate or seed repeats; Testing was not reevaluated. Historical
original seed42 Testing scores must not be attributed to new models. No language
alignment/classifier work started. Later movement-only/language comparisons should
use the same chosen movement encoder; architecture/methodology remain revisable.

Read VALIDATION_FOLLOWUP.md and outputs/training/validation_followup.json.
Notebook13: original checkpoint role diagnostics/nine selectable paths;14: real
LSTM/context outputs plus disclosed artificial examples;15: matched-seed stats,
learning curves and separately labeled continuation. All are read-only saved
outputs, with refresh gated and no auto-training. Thirteen code checks passed
(role aggregation, exact split/uninterrupted resume, original model/data checks);
static/full notebook execution verified. Matplotlib3.11.2 pinned for figures.
Final report assembler verifies matching data/config/core hashes and does not
load models or Testing data. Earlier in-progress status is superseded.


## Frozen encoder selection — 22 October 2026

User authorized saving the selected encoder for later language alignment.
Exported epoch 277 from the seed-42 Validation extension to
`outputs/checkpoints/encoders/movement-epoch-277-v1/encoder.pt` (local, ignored).
173,504 parameters: shared LSTM, role projection, Transformer; forecast heads
and optimizer/resume state excluded. All source checkpoints preserved.
Selection: lowest observed Validation velocity MSE, 7.181462, with ADE 1.130925 ft
and FDE 2.509789 ft. This is movement selection, not proven best tactic/language
features. No additional Testing evaluation; original Testing scores do not apply.
Read FROZEN_ENCODER.md and outputs/training/frozen_encoder_manifest.json.
`src/models/frozen_encoder.py` loads with requires_grad=False, eval mode maintained
when a parent trains, and no-gradient feature extraction; future connector gradients
remain enabled outside the encoder. Outputs individual/context/pooled preserved.
Round-trip equality and connector-only gradient test passed, plus exact feature
match to source on one real Training sample. Notebook section 16 explains the
selection, code, freezing and later use; it reads saved documentation only.
Language alignment, choice of pooled versus object features, and classifiers
remain unimplemented and require a subsequent explicit experiment design.


## Frozen-embedding inspection and probe — 22 October 2026

User explicitly authorized building/running inspection and a diagnostic probe.
Read EMBEDDING_PROBE.md, configs/embedding_probe.json and
outputs/training/embedding_probe_v2/report.json. New reusable code is
src/evaluation/embedding_probe.py; no new dependencies. Only Training and
Validation source exports read. Encoder epoch277 remains frozen and unchanged;
no new Testing evaluation or language alignment. This supersedes statements
that no diagnostic classifier has been trained, but no final tactic model exists.

Closed provider-family picks-versus-handoffs probe; picks includes pick-and-pop,
not strict P&R. Exclude saved combined/opposite-center flags, choose earliest
clean event per possession regardless of class: Training565 (450/115),
Validation184 (135/49), six/two whole games. Uses all565 Training labels and184
Validation labels; all supervised IDs recorded. These are now consumed supervision,
not a low-label result. Ten input offsets12..39 step3 from existing complete51-frame
windows, event approximately centered, first-to-last1.08s. Retrospective diagnostic,
no future prediction targets or event metadata as features. Eligibility follows
existing2s exports, not additional H10 future/3s-possession pretraining constraints.

Fixed Training-only standardization, class-weighted linear logistic probe with
L2=.01, LBFGS max500; no Validation tuning/stopping/threshold selection. V1 Adam
objective oscillated; V2 optimizer chosen for Training convergence supersedes V1,
even though trained-feature Validation score is lower. Both versions preserved.
Final fits61–77 objective evaluations, maxabsgradient<3e-5. Encoder-only artifact
hash unchanged. Four focused tests pass (selection, scaling/metrics, permutation
invariance, Training-only fit/convergence).

Final Validation balanced accuracy: trained pooled70.33%; random encoders
seeds42/7/12370.61/70.24/73.30%; simple113-dimensional coordinate features78.78%;
shuffled-label controls45.77/48.45/47.44%; majority50%. Trained macroF169.66%,
confusion rows actual picks/handoffs [[110,25],[20,29]]. Trained Training balanced
accuracy94.69%; per-game Validation79.15%/61.04%, versus geometry79.66%/76.30%.
Conclusion: selected data have label-associated signal, but this probe does NOT
show tactic-classification benefit from movement pretraining. No claim of expert
label accuracy, semantic understanding, significance or generalization to new tactics.

Nearest-neighbor retrieval uses Training-standardized Euclidean features, Validation
queries against Training references. Four saved2x4 scene figures, one temporal-median
query per Validation game/class selected without scores. Class-balanced same-label
fraction among3 neighbors: trained58.8%, random42 54.8%, geometry61.2%; descriptive,
not independent evidence of tactic understanding. Notebook17 explains final probe,
metrics/confusion/per-game results and detailed code flow;18 selects saved figures.
Opening/browsing never fits probes. Local weights/features under ignored
outputs/checkpoints/probes/embedding-probe-v2/. Explicit run opt-in; no overwrite.

Discuss pooling/object representations and temporal coverage before a large
alignment run. Pooling loss, window duration, objective and game differences are
hypotheses for the limits, not established causes. Further experiments are not
authorized merely by this diagnostic; retain honest baselines and learning-first pace.


## Interpretation and progress log clarified — 22 October 2026

User requested recording completed work and our discussion in the notebook.
Added read-only section19: chronology, measured forecasting results, frozen probe,
supported claims, NETS comparison and proposed language-alignment stage. Opening
it does not train or evaluate anything. EMBEDDING_PROBE.md interpretation updated.

Key clarification: forecasting context features support better-than-constant-velocity
prediction; this does not establish preservation of all input details, equivalent
information in pooled vectors, or classification benefit. Our frozen linear probe
is not NETS's downstream encoder fine-tuning. NETS sections6–7/Figure6 show that
classification fine-tuning follows pretraining and describe indistinct clusters
from prediction-only features. Do not frame our probe as a failed replication.
No pretrained-versus-random encoder fine-tuning comparison has been performed.

We do not need to reproduce NETS or prove classification transfer before trying
language alignment. Existing forecasting evidence justifies that exploratory
next stage; do not present further probes/fine-tuning as prerequisites. Keep
current negative probe result and baselines for later matched-label comparisons.
Pooled/object feature choice, factual description rules, model/hardware and the
alignment experiment remain open. No new implementation, training, audit,
Testing evaluation or language alignment was authorized by this documentation
request. Continue at the user's learning-first pace.


## One real trajectory–text example — 22 October 2026

User authorized generating a representation example inside the running experiment
notebook. Added read-only section20 in notebooks/movement_pretraining.py. It
selects the first Training H10 history (114086:614:h10), frames614–641, ten
samples every.12s, first-to-last1.08s; independent of browsing controls and tactic
labels. Loads the saved epoch277 encoder with hash/source-manifest verification
and inference only. Uses input_xy exclusively, not future_xy or target_velocity.

Displays source/frame traceability, A1 positions and distances, eleven actual
96-value Transformer-context vectors (six-value previews; full vectors/xy in an
expandable record), three proposed QA targets and their numerical evidence,
formulas/code explanation, and a schematic identified-object-prefix interface.
A1..A5/D1..D5 are window-local slot names. Object-level11x96 features are a proposed
starting point for alignment, not a finalized choice or demonstrated improvement.
No projector, LLM, optimizer, loss or alignment collection implemented; no training
or Testing evaluation. Ordinary example display computes one frozen inference
and elementary observed-coordinate facts; it performs no writes/rebuild/audit.

Actual example: A1 dx=-6.98ft,dy=1.72ft,path7.20ft,average6.66ft/s; A1–A2
separation32.53/31.76/31.49ft at0/.48/1.08s; ball–A1 sampled distance.86–2.09ft.
Targets use fixed wording and rounded measurements, not unreviewed near/stationary
thresholds. Bounds apply to sampled planar distances only, not intermediate times
or possession inference. Three questions reuse one observed movement; not three
independent samples. Audit facts are not intended as language-model input hints.
Full notebook execution/static check and actual sample shapes/answers verified.
Future text generation rules, model/hardware and training remain to discuss.


## Complete eleven-object alignment example — 22 October 2026

User requested expanding notebook section20 beyond A1 to cover A1–A5, D1–D5
and Ball. Same fixed Training source114086:614:h10 and frozen epoch277; same
observed inputs only. Replaced the three-question preview with full-scene coverage:
11 movement QA records,55 unique unordered-pair relationship QA records
(10 offense–offense,10 defense–defense,25 offense–defense,10 player–ball), and
one whole-scene summary explicitly naming all eleven objects:67 QA records
about ONE history, not67 independent movements.

Displays all11 movement summaries/QA,110 observed positions,11 actual96-value
context vectors with explicit slot/name bindings, all55 relationship measurements
and expandable QA, full-scene target and complete auditable record. The proposed
prefix lists every identified object vector explicitly; every focused/scene
question uses the same full11-vector scene. Text markers are extra language
tokens, not additional measured movement vectors. Projector/LLM remain schematic,
not instantiated. All-text targets derive from coordinate formulas, never from
LLM output, target labels or future positions. No training, Testing, raw audit,
new packages or full alignment-collection generation.

Verified67 unique questions,all11 object bindings and finite96-value vectors,
all pair-family counts,all path lengths/speeds and550 pair distances independently
with math.dist. Full notebook execution and static check passed. Guide updated.
This exhaustive demonstration does not fix training expansion at67 questions:
future sampling should balance object/question families. Anonymous names are
local to each window. Sampled distances/paths are planar; nearest player is not
possession or a defensive assignment. Prior A1-only example description is
superseded by this full-scene example.


## Apple GPU compatibility confirmed — 22 October 2026

User asked how to confirm GPU compatibility. Hardware screenshot confirms Apple
M4 Pro MacBook Pro14-inch(Nov2024),24GB memory,macOS27.0.1; do not retain serial.
Project Python3.11.15/torch2.14.1 on arm64 reports MPS built=True. Availability
is False inside the restricted execution sandbox but True outside it. Escalated
compatibility check allocated a float32 matrix on mps:0, performed matrix
multiplication and a scalar loss, backpropagated and synchronized successfully.
Loss223.0; finite gradients exactly matched the expected [[38,54],[86,122]].
Basic GPU computation/autograd is confirmed; this does not establish that every
LLM operation, dtype or memory/batch configuration is supported or fits. A real
selected-LLM forward/backward check remains necessary before alignment training.
No installs, model downloads, optimizer updates or research training occurred.
Future GPU commands may require the same host access; do not interpret a
sandbox-only mps_available=False as incompatible hardware.


## Local LLM setup completed — 22 October 2026

User explicitly authorized setting up the LLM. Installed/pinned Transformers4.57.6,
huggingface_hub0.36.2,safetensors0.8.0 plus locked dependencies; existing torch2.14.1
unchanged. Downloaded public Qwen/Qwen3-0.6B at exact revision
c1899de289a04d12100db370d81485cdf75e47ca under ignored outputs/checkpoints/llm/.
Apache-2.0 model card; token=False download and trust_remote_code=False loading.
configs/language_model.json records revision/cache/settings. Loader is local-only;
explicit CLI download restoration is available, never automatic on notebook open.
Read LLM_GUIDE.md and outputs/llm/setup_verification.json.

Added src/models/language.py: frozen local backbone/tokenizer loading, greedy
text-only generation through inputs_embeds, proposed shared96→512→1024 projector,
and explicit11-object prefix/answer-mask assembly. Only marker text identifies
A1–A5,D1–D5,Ball; no team pooling. src/evaluation/language_setup.py verifies the
interfaces with no optimizer. Disposable random projector was NOT trained/saved.
This is setup scaffolding, not an implemented alignment training procedure or
an automatically generated QA collection. No new Testing evaluation occurred.

Actual M4 Pro MPS check used float32/eager attention. 596,049,920 frozen LLM
parameters; input vectors1024. Ordinary IDs versus embedding-table input logits
matched exactly(maxdelta0). Real Training history114086:614:h10 context[1,11,96]
was projected to[1,11,1024]; all4 projector parameter tensors and all11 object
vectors received finite nonzero gradients through the frozen LLM. Answer tokens
only supervised; prefix masked-100. Projector values unchanged, LLM parameter
versions unchanged/no parameter grads, epoch277 artifact checksum unchanged.
Optimizer updates0. No learned alignment checkpoint exists. The movement encoder
ran on CPU for this check; projector/LLM forward/backward ran on MPS.

Observed text generation correctly defined trajectory; worded arithmetic,
France-capital and repeat-ready responses worked. Numeric 'What is 2 + 2? Answer
with only the number.' returned '2'; retain this failure. CPU/MPS and ID/embedding
diagnostics agreed, while 'What is two plus two?' returned four. These are simple
sanity checks, not a model benchmark. Treat0.6B as an integration candidate,
not a proven final research backbone. Explicit use_model_defaults=False and
do_sample=False prevent Transformers from substituting model sampling defaults.

Final warm-cache timing: load1.70s, five text previews together1.11s, one full
forward/backward.277s, whole check3.80s including file hashes. End-of-check MPS
allocated2.24GiB/driver4.02GiB, not peak or a full-training/batch capacity guarantee.
19 unit checks, pip dependency check, marimo static/full notebook execution passed.
Notebook21 reads saved checks/guide; a run-button-gated text-only preview loads
cached weights and frees model references after generation. Preview receives no
movement data and is not an aligned basketball interpreter. Opening/browsing
never loads the LLM automatically or starts training. No additional packages
or model downloads are needed merely to read saved results.


## Prompt wording and preview lifecycle clarified — 22 October 2026

User requested documentation updates and a GitHub push of current changes.
Recorded the completed paired inference check in outputs/llm/prompt_wording_check.json
without rerunning inference: same pinned Qwen3-0.6B, MPS, greedy settings.
'What is 2 + 2? Answer with only the number.' returned '2'; user-suggested
'What is 2 + 2? Answer only with the sum of the numbers.' returned
'The sum of 2 + 2 is 4.' New wording fixes this arithmetic instance but not
answer-only formatting. Original prompt remains valid; do not claim wording
fully explains/remedies model reliability. Preserve original setup report.

LLM_GUIDE.md/notebook21 now explain this result and lifecycle: preview is one
standalone question, no retained conversation or movement input; explicit button
loads cached weights, then deletes model reference, collects Python garbage and
clears unused MPS cache. Framework/driver allocations may remain visible; do not
promise every byte is immediately released. Marimo server/kernel can remain
running independently; closing a browser tab does not necessarily stop them.
No persistent LLM service or login/boot service was configured. Model files stay
on disk. No new downloads, training or optimizer updates for this documentation.
