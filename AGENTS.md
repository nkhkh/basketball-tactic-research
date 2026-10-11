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
