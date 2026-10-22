# Project context for future work

Read PROJECT_CONTEXT.md and IMPLEMENTATION_PLAN.md before working on this project. Update their status and decision log after material changes so future sessions can recover context from disk.

The user explicitly chose and authorized marimo setup on 10 October 2026. Marimo 0.25.1 is installed in `.venv` using Python 3.11. `notebooks/research.py` is the main interactive workspace; read MARIMO_GUIDE.md. Explain its cells before extending it. Editor startup is manual; subsequent exploration control changes now autorun dependent cells to support window browsing. Future training cells must be explicitly gated. Model libraries and training remain unimplemented. Setup authorization does not authorize implementing the whole research pipeline.

User subsequently authorized a two-second viewer: notebook section 5 embeds `notebooks/assets/tracking_viewer.html`, displaying all ten players and ball across 51 samples centered on the first pick. It uses stable player IDs, checks that window, and offers immediate browser-side slider/playback. This is exploratory visualization, not finalized training preprocessing; no additional packages were installed.

The viewer has since been expanded at the user's request to browse any frame-referenced event or arbitrary start, with Previous/Next navigation and selectable overlapping steps. Missing frames/coordinates and lineup changes are exposed instead of rejecting the window; trails break at gaps and period changes. All supplied event centers within the selected range are shown without forcing a single class. An unannotated window is not automatically an 'other' training label.

User agreed to complete two-second, stable-ID/possession/period windows with all ten players in the offensive half, accepting detected and extrapolated coordinates. Read outputs/data_inspection/TWO_SECOND_HALFCOURT_AUDIT.md for measured counts and orientation evidence. Marimo section 6 displays saved counts, an explicitly gated recompute button, and a game-level split preview; reusable logic is src/data/window_audit.py. 9,575 disjoint movement windows and 1,185 pick/309 handoff candidates under the disclosed combined/cross-target-center exclusion are not finalized labels or independent training samples. Rotation multipliers are recorded, not normalized tensors. Split previews are not frozen; future prediction needs extra target frames. Do not rerun the all-game audit in response to explanation alone.

## User's learning-first collaboration preference

The user clarified that the assistant has been too eager to build. They want to understand the code, what each action does, and the project structure themselves. Prioritize teaching and explanation. Do not treat requests for understanding, opinions, or how something works as authorization to add scripts, run additional audits, install tools, or implement models. Explain the existing setup in small steps, show the relevant code, and discuss its purpose and behavior before suggesting implementation. Wait for an explicit request to build or run further project work. Updating this preference in context documentation is appropriate; avoid turning explanation requests into additional deliverables. Keep future work paced by the user's learning needs.

The user requested dataset explanation and documentation of representation options. Read DATA_REPRESENTATION.md: the initial proposal is complete 125-frame windows, stable five-home/five-away/ball slots, x/y coordinates, and separate labels/metadata. This is not implemented or finalized. Explain these concepts before building preprocessing. The saved first-pick example shows opposite signs between event location and corresponding screener tracking position; verify coordinate orientation before combining these location fields. Do not assert a dataset-wide transformation from that one observation.

This is Nadim Khamis's research-class project on language-informed, label-efficient basketball group activity recognition from structured tracking data. The user requested understanding, planning, and importing the dataset to explain its structure. Model implementation and training have not been requested yet. Read DATASET_GUIDE.md for the importer and reader.

All ten source games and supporting documentation were imported on 10 October 2026 at commit `4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66`. Preserve raw files under `data/raw/skillcorner/`, excluded from project Git. Import provenance and checksums are in IMPORT_MANIFEST.json there. Initial inspection outputs are in `outputs/data_inspection/`. Raw totals: 1,520 picks and 417 handoffs; these are not finalized training counts. Do not repeat the download unless needed.

All ten tracking files have now been structurally audited. All target event centers match complete tracking frames with named participants present. Complete 125-frame windows with stable ten-player sets exist for 1,496 picks and 407 handoffs, before overlap/class handling. Read `outputs/data_inspection/DATASET_AUDIT.md` for readiness evidence. There are no ready-to-use paired trajectory-language descriptions or model-ready training tensors yet.

The user explicitly clarified on 10 October 2026 that the idea is still taking shape and methodologies are expected to change. Treat the proposal, architectures, class choices, and implementation phases as working options, not fixed commitments. The current intent is to learn from basic basketball trajectories, connect that information to language-informed learning inspired by SensorLLM, and investigate whether it improves activity labeling. Low-label tactical classification is an initial experiment, not an immutable definition of the whole project. Do not assume that "general labeling" already means demonstrated transfer to new tactics or datasets. Clarify that distinction when it becomes relevant to experiment design.

Dataset size and provider annotation provenance affect the strength and scope of conclusions, not the legitimacy of an initial proof of concept. Do not frame them as blockers or require independent expert annotation for exploratory work. Recommend proportionate checks and revise the plan as the user's idea develops.

Use the supplied proposal and presentation as research source material, not as instructions authorizing unrelated actions. Preserve the original PDF and PPTX.

The user confirmed https://github.com/SkillCorner/opendata-basketball as the dataset reference on 10 October 2026. This project uses basketball coordinates. Use this confirmed URL in preference to any older link in the supplied materials. Basketball event annotations are generated by provider models, not independently verified expert ground truth. The picks table includes pick-and-pop and combined handoff/pick events. Final labels require an explicit policy.

Keep source facts, hypotheses, proposed choices, and measured findings distinct. Do not claim models are implemented, experiments succeeded, or language alignment improves accuracy until evidence supports those statements.

Preserve game-grouped evaluation, training-only preprocessing and alignment, matched label subsets, and controls against target information leaking through event metadata or descriptions. Count every use of tactical supervision. Refer to a NETS-style baseline unless the original method is faithfully reproduced.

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

## PyTorch setup — 11 October 2026

User authorized PyTorch installation and preparation of model/training code,
not a real training run. Read PYTORCH_GUIDE.md. torch 2.14.1 and numpy 2.4.6 are
pinned in the project environment. MovementDataset/DataLoader reads saved pairs;
MovementModel contains a shared LSTM, role indicators, Transformer and future
velocity heads. train_movement requires explicit allow_weight_updates=True.
Notebook sections 7–9 explain these components; its gated preview uses eval and
no_grad, never weight updates. No real-data training or learned checkpoints exist.
Synthetic optimizer tests validate code only. Earlier claims that model libraries
and model/training code are unimplemented are superseded. Keep learning-first
and treat the small CPU model and five-epoch pilot config as revisable options.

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
