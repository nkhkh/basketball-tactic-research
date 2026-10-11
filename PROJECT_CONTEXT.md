# Project understanding and proposed technology

Last reviewed: 10 October 2026. Owner: Nadim Khamis.

## Working status: the idea is still being shaped

Collaboration preference: the user wants to understand the code, actions, and project structure before further building. Explain existing work in small steps. Requests for explanation do not authorize new implementation or additional audits. Wait for an explicit implementation request, and prioritize the user's ability to understand and own the research workflow.

The user explicitly clarified that the research idea is evolving and methodologies are expected to change. This document records our current understanding and possible experiments. It does not lock the project into the proposal's exact architecture, label set, alignment method, or sequence of experiments.

The current underlying idea is to learn from basic basketball player and ball trajectories, connect movement information with language-informed representations inspired by SensorLLM, and test whether this helps activity labeling. Reduced-label tactical classification is a useful initial test of that idea. Broader labeling objectives may develop as the project takes shape. Improvement on selected classes and transfer to unseen activities are different questions; neither outcome is assumed.

The available basketball dataset can support an exploratory proof of concept subject to checking usable examples. Its size and provider-generated annotations determine what results would establish, rather than invalidating the idea. Independent expert labeling is not a prerequisite for the initial exploration. The detailed controls below are recommendations for credible experiments as the method matures.

## 1. Research question

Can language-informed representations improve basketball group activity recognition when only a limited number of labeled examples are available? Can a pretrained language model also classify these activities directly from an aligned representation?

The proposal calls this **Language-Informed Representation Learning for Label-Efficient Basketball Group Activity Recognition from Tracking Data**. The slides express the hypothesis that alignment with a pretrained LLM will require fewer labels than a conventional trajectory model. This is a hypothesis to test, not an established advantage.

The primary contribution is a controlled experiment and reproducible pipeline. A neutral or negative result is still useful evidence about the evaluated method.

## 2. What the system receives and predicts

Input: a short synchronized sequence of player and ball positions. In an eligible live-play window, this represents five offensive players, five defenders, and the ball over time.

Output: a tactical category, initially intended to cover pick-and-roll, handoff, and other. Final names and mapping must follow the dataset audit.

For example, one sample might show two teammates approaching, a nearby defender reacting, and the ball remaining with one player or transferring to another. The model learns which sequence of relationships distinguishes the available categories.

Terminology:

| Term | Meaning in this project |
| --- | --- |
| Trajectory | An object's positions across successive frames |
| Temporal modeling | Learning how movement changes over time |
| Relational modeling | Learning how players and the ball interact |
| Embedding | A learned numerical summary of a trajectory or play |
| Alignment | Training a bridge that connects trajectory information to a language representation |
| Frozen model | Model weights are kept fixed during training |
| Label budget | Number of labeled training examples available to a method |
| Macro-F1 | Average of the class-specific F1 scores, giving each class equal weight |
| Zero-shot / few-shot | No task demonstrations / a small number of task demonstrations at inference |

The research begins after tracking has already been extracted. Player detection, jersey recognition, camera calibration, and YOLO are background literature or future extensions. They are outside the initial implementation. A coaching dashboard and real-time deployment are also outside the current research scope.

## 3. What the supplied documents establish

The proposal defines two experiments: downstream classification using language-informed features, and direct LLM classification. It proposes matched comparisons using the same windows, splits, labels, and reduced training-label budgets. It prioritizes macro-F1, per-class metrics, accuracy, and repeated runs.

The slides give a more specific architectural sketch: LSTM trajectory encoding, Transformer interaction modeling, a lightweight MLP alignment component, a frozen language model, and automatically generated movement descriptions. Treat this as a proposed implementation, with details still to resolve.

Local sources:

- Proposal: `/Users/nadimkhamis/Documents/Basketball Tactic Recognition Research proposal.pdf`, especially pages 11-17.
- Presentation: `/Users/nadimkhamis/Downloads/AI in Basketball - Redesigned v2.pptx`, especially slides 4-6. Slide 3 contains a literature map as an image.

## 4. Confirmed basketball dataset

The user confirmed [SkillCorner/opendata-basketball](https://github.com/SkillCorner/opendata-basketball) as the project dataset on 10 October 2026. All trajectory inputs discussed here are basketball player and ball coordinates. This confirmed URL supersedes the older link in the slides. Its README documents tracking and dynamic events for ten Spanish ACB games in 2025-2026. Season aggregates cover more games, but do not provide additional raw trajectory samples for this experiment.

The [tracking dictionary](https://github.com/SkillCorner/opendata-basketball/blob/main/docs/data_dictionary/tracking_data.md) documents 25 fps, coordinates in feet, and a court-centered origin. Tracking comes as compressed JSON Lines. Frames can have empty player arrays and an empty ball object during dead time. Player identifiers, detection flags, and estimated coordinate errors are available. Therefore the loader must check completeness and quality rather than assume every frame contains all eleven objects.

The [provider primer](https://github.com/SkillCorner/opendata-basketball/blob/main/docs/PRIMER.md) explains that Game Intelligence models derive tactical events from tracking. These are provider-generated reference annotations. They are not independently validated human labels. Without a separate expert-labeled evaluation set, conclusions should concern agreement with those annotations and efficiency under reduced annotation budgets. Claims about reducing expert annotation costs remain indirect.

The [picks dictionary](https://github.com/SkillCorner/opendata-basketball/blob/main/docs/data_dictionary/picks.md) groups pick-and-roll and pick-and-pop and includes `handoffPick`. The [handoffs dictionary](https://github.com/SkillCorner/opendata-basketball/blob/main/docs/data_dictionary/handoffs.md) describes handoff events and their participants. We cannot automatically equate every pick with a strict pick-and-roll, or assume the two positive categories never overlap.

Recommended initial policy: use mutually exclusive, unambiguous on-ball-screen and handoff examples; exclude combined or ambiguous cases and report their counts. If the dataset cannot support a strict pick-and-roll distinction, use an accurate broader class name and discuss that change with the supervisor. Other means no supplied target annotation in the selected window, not proof that no tactic occurred.

The release has now been imported at commit `4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66`: 64 verified source files, approximately 396.4 MB. Raw event files across the ten games contain 1,520 picks and 417 handoffs. These are unfiltered record counts, not mutually exclusive training samples. One game (`114099`) has been structurally inspected and its first pick matched to a tracking frame. A 125-frame example window was saved. Usable training-class balance, full data quality, and learned alignment quality remain unmeasured. See DATASET_GUIDE.md and `outputs/data_inspection/dataset_summary.json`.

## 5. Proposed architecture

### Conventional model

`Trajectory window -> shared LSTM per object -> Transformer across objects -> team-wise pooling -> classifier`

The LSTM summarizes each object's movement over time. The Transformer lets that summary incorporate other players and the ball. Pooling combines the offensive team, defensive team, and ball into a play representation. The classifier predicts the class.

This is a NETS-style baseline inspired by [Hauri and Vucetic](https://arxiv.org/abs/2209.00451). A full reproduction would require matching their original training procedure and data conditions. Our smaller study should identify deviations explicitly.

### Language-informed model

Recommended main route:

1. Train the trajectory encoder on a training-only self-supervised movement task, such as predicting short future displacements. Give the conventional comparison the same pretraining opportunity.
2. Generate factual movement descriptions from the same training trajectories without consulting tactical event labels. Describe approach, separation, relative motion, and ball proximity or estimated possession changes.
3. Use an MLP projector to turn trajectory features into a small sequence of continuous vectors matching the chosen language model's input dimension.
4. Train the projector, initially with the trajectory encoder and LLM frozen, so the LLM can predict the paired movement description. Mask prompt positions in the language loss. If frozen trajectory features prove inadequate, test updating the encoder as a separate, reported condition.
5. Extract pooled LLM hidden states conditioned on projected trajectory vectors and train a small tactical classifier using each label budget.
6. Test the same trajectory-prefix interface with a constrained classification prompt for direct LLM inference.

This route follows the general sensor-to-language motivation of [SensorLLM](https://aclanthology.org/2025.emnlp-main.19/), but adapting it to basketball is experimental work. No compatible pretrained basketball encoder has been selected.

The projector is a learned translator. Matching vector dimensions alone does not make numerical features meaningful to an LLM. Alignment training must establish that connection.

Direct continuous-vector injection requires a compatible model interface. [Hugging Face's Llama documentation](https://huggingface.co/docs/transformers/model_doc/llama) describes `inputs_embeds`; confirm forward and generation behavior for the exact selected checkpoint. Freezing LLM weights still requires gradients through its computations while training the projector and can consume substantial memory.

A simpler alternative aligns trajectory vectors with pooled text representations using a contrastive loss. That tests language-informed features, but does not by itself establish that a generative LLM can read those vectors as a prefix. Likewise, passing text descriptions to an LLM is a useful separate comparison, not evidence that continuous embedding alignment works.

## 6. Proposed language and tools

These are recommendations, not installed or user-confirmed dependencies.

| Technology | Purpose |
| --- | --- |
| Python | Main language for data processing, models, and experiments |
| PyTorch | LSTM, Transformer, projector, losses, and training. See official [LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.rnn.LSTM.html) and [TransformerEncoder](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoder.html) APIs |
| Hugging Face Transformers | Load a frozen language model and access embeddings/hidden states |
| NumPy and pandas | Numerical features, event tables, and data inspection |
| scikit-learn | Simple baselines and classification metrics |
| Matplotlib | Court trajectories, confusion matrices, and label-efficiency curves |
| Marimo | Main interactive Python workspace for exploration, explanations, and eventual experiments/presentation |
| Python scripts and YAML/JSON configs | Repeatable preprocessing, training, and evaluation |
| Git and Markdown | Version history and persistent research documentation |

Keep the initial dependency set small. Use local JSON/CSV results before adding an experiment-tracking service. A web framework, database, or JavaScript frontend is unnecessary for the research pipeline.

Select an open-weight language checkpoint after measuring hardware capacity, checking its license, testing the embedding interface, and validating performance on factual movement descriptions. The precise model, package versions, batch sizes, and precision remain open. CPU work can cover inspection and small baselines. Frozen-LLM alignment may require a suitable GPU environment. We have not measured this computer's capacity.

## 7. Experimental interpretation

The main outcome is macro-F1 as a function of available training annotations. Compare 100%, 50%, 25%, and 10% where each class still has enough samples. Hold validation and test data fixed and publish absolute class counts.

All training-stage supervision counts toward the budget, including tactical labels used to pretrain an encoder, construct descriptions, or choose few-shot demonstrations. Pretraining a representation using the full tactical label set and then claiming a 10% label experiment would be misleading.

Game-level splits reduce leakage from neighboring or overlapping windows. Fit normalization and pretraining on training games. Do not use held-out games for alignment. Event names, coverage annotations, participant roles derived from target events, and tactical labels must not become model inputs or description content. Roles and possession must be inferred using input information available at inference, or separately evaluated and disclosed.

Direct zero-shot inference means zero downstream tactic demonstrations, not an entirely untrained adapter. Few-shot examples must come from the allowed training budget. Explanations generated by an LLM do not independently validate its reasoning.

Positive results support only the tested classes, annotations, dataset, and configuration. The method may show no improvement. Tracking errors, label errors, a small number of games, and missing events all limit interpretation.

## 8. Open decisions and status

Agreed half-court inventory, 10 October 2026: user accepted NETS's all-ten-players-in-offensive-half criterion and requested usable counts for splitting/training. Added reusable `src/data/window_audit.py` behind marimo section 6, saved `outputs/data_inspection/two_second_halfcourt_audit.json` and `TWO_SECOND_HALFCOURT_AUDIT.md`. Rules: complete finite 51-snapshot two-second windows, detected/extrapolated accepted, consecutive frames, same ten IDs/period/unique possession, all ten strictly in offensive half at each snapshot. Possession `leftHoop` supplies orientation; shooter x at shot starts agrees in 1,448/1,455 checkable shots, with both sides supported in every game. Rotation multiplier toward negative x is recorded per usable run; normalized tensors are not built. Measured 2,021 usable runs, 357.6 minutes, 9,575 disjoint-snapshot movement windows, 18,480 stride-25 windows; 1,268 eligible pick and 388 handoff event windows. Excluding combined flags/opposite target centers within the two-second input leaves 1,185 pick and 309 handoff candidates, not finalized labels/independent sample counts. All qualifying ball positions have false detection flags and are retained. Whole-game split controls preview a revisable sorted-ID 6/2/2 allocation; no split is frozen. Self-supervised future prediction still needs additional target frames, so movement-window counts are not yet pretraining-pair counts. No model training, smoothing, interpolation or other-class sampling was performed.

Current viewer update, 10 October 2026: user requested multiple labeled/arbitrary windows, including overlaps, to inform preprocessing choices. Section 5 now has searchable event selection across frame-referenced families, arbitrary starting frame, and Previous/Next stepping (1/12/25/50 frames). Each window retains 51 frame slots spanning two seconds. Missing-source slots have empty placeholders, never invented coordinates. All annotation centers in the window are listed, and the HTML viewer reports completeness, lineup changes among complete snapshots, and period boundaries; trails split at missing coordinates/period changes. No single training label or quality policy is imposed. Editor startup remains manual but exploration updates now autorun; restart existing servers to load the configuration. Verified default pick, another handoff, 25-frame navigation with 26 shared snapshots, arbitrary frame zero with empty player arrays, and absent-source slots. The earlier first-pick-only/reject-incomplete viewer description below records its initial version, superseded by this update.

Two-second visualization implemented with user authorization on 10 October 2026. Notebook section 5 reads 51 consecutive snapshots (25 before, event frame, 25 after) spanning exactly two seconds around the selected game's first pick. It checks completeness, period consistency, and stable five-player identity sets per team. The embedded `notebooks/assets/tracking_viewer.html` follows IDs and offers slider/playback, x/y trails for all players and ball, current xyz/speed/detection table, and ball height. Raw orientation is preserved; the diagram is a coordinate plane, not a calibrated video overlay. Verified notebook execution and browser midpoint/end/animation using game 114099, frames 1817-1867. No new packages, training tensors, or models were added. This exploratory duration does not finalize the LSTM window.

Paper review, 10 October 2026: user supplied local `2209.00451v1.pdf` (NETS) and `2410.10624v4.pdf` (SensorLLM). NETS sections 3-4 use two-dimensional player/ball position histories, LSTM trajectory embeddings, ball/offense/defense role encodings, relational attention, and team-wise sum pooling. Its pretraining predicts future velocity vectors from position histories. Its inputs are 10 time steps at 0.12-second spacing after factor-three downsampling (described as 1.2-second sequences), not our proposed five-second windows. SensorLLM sections 3.1-3.3 use frozen Chronos time-series embeddings, an MLP alignment module, frozen LLaMA3-8B, automatically generated trend QA targets, and a downstream classifier. It does not use a basketball LSTM encoder, and prompt-based/zero-shot activity classification is future work in its limitations section. Our combination remains a proposed adaptation, not a reproduction. Initial recommended movement inputs remain x/y; speed and ball height are variants. Decide input duration, sampling, coordinate scaling, independently available role information, and the encoder-to-language representation before implementation. Do not copy per-channel instance normalization without considering loss of shared court geometry.

GitHub repository established on 10 October 2026: `https://github.com/nkhkh/basketball-tactic-research` (private). The user explicitly selected the `nkhkh` account. Version control includes documentation, scripts, the marimo notebook, dependency records, and small inspection outputs. Raw/processed data, virtual environments, marimo caches, and model checkpoints are excluded. The original empty repository mistakenly created under Nadim-Khamis received no project files and is not this project's remote.

Dataset learning and representation options are documented in DATA_REPRESENTATION.md. Proposed first representation: complete 125-frame windows, stable home/away player slots plus ball, horizontal coordinates, and separate labels/metadata. No new representation code has been implemented. Keep ball height, derived features, attack-direction normalization, and language target construction as open choices. The existing first-pick example has opposite coordinate signs in event location versus tracking; investigate that convention before fusing locations.

Latest readiness check: all 64 file checksums were reverified and all ten compressed tracking files read successfully. Every supplied pick/handoff event center matches a complete tracking frame with the named participants present. Exploratory 125-frame windows have complete coordinates and a stable ten-player set for 1,496 picks and 407 handoffs. Relevant data exists for a pilot. These checks do not establish label accuracy, finalized sample counts, or model performance. Paired movement-language descriptions still need to be constructed if required. See `outputs/data_inspection/DATASET_AUDIT.md`.

Open: class definitions, combined-event policy, usable counts, window length, input features, split assignment, pretraining objective, exact LLM, compute environment, course deadline, and whether an expert audit is feasible.

The proposal's publication venue and deadline have not been independently verified and should not be used as the working project deadline yet. The literature map and proposal also use different years for some references, so bibliographic cleanup is needed before submission.

Completed: document review, dataset documentation checks, proposed architecture, saved planning files, complete source dataset import with checksums, and initial one-game structural inspection. Source provenance is recorded in `data/raw/skillcorner/IMPORT_MANIFEST.json`. Raw files are excluded from project Git history.

Marimo setup completed with explicit user authorization on 10 October 2026: Python 3.11 project-local `.venv`, marimo 0.25.1, pinned dependencies, and `notebooks/research.py`. The starter notebook explains loading metadata/events and reading one tracking frame; it successfully executed against the existing dataset. It does not invoke import or audit utilities. Read MARIMO_GUIDE.md for launch instructions and manual execution settings. Use this notebook as the primary interface and expand it gradually after explaining each step.

Not started: model-library installation, training-dataset preprocessing, model code, training, evaluation, or manuscript revisions. The import and inspection scripts use Python's standard library. Marimo and its dependencies are installed; PyTorch and additional data/plotting libraries are not yet installed.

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
