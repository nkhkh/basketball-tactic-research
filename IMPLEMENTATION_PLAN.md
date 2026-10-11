# Implementation and research plan

Status: revisable plan, 10 October 2026. Read PROJECT_CONTEXT.md first. Dataset import and an initial structural inspection are complete. Model implementation has not begun.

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
