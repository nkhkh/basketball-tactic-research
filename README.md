# Basketball tactic recognition research

Owner: Nadim Khamis. Context reviewed: 10 October 2026.

Project repository: [nkhkh/basketball-tactic-research](https://github.com/nkhkh/basketball-tactic-research) (private). Raw data and the local Python environment are excluded from Git; use the dataset import instructions and MARIMO_GUIDE.md when setting up another machine.

User-confirmed dataset: [SkillCorner basketball open data](https://github.com/SkillCorner/opendata-basketball). This project uses basketball player and ball coordinates.

This research investigates whether language-informed representations help recognize coordinated basketball activities from player and ball tracking data when training labels are scarce.

Start with [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for the research question, terminology, source corrections, and proposed technology. Read [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for the sequence of work and experimental controls.

Current state: all ten games and supporting source documentation imported (64 verified files, approximately 396.4 MB). Marimo 0.25.1 is installed in a project-local Python 3.11 environment. The explanatory [research notebook](notebooks/research.py) is the main interactive entry point. The first small movement model completed five epochs on 22 October 2026; see [FIRST_TRAINING.md](FIRST_TRAINING.md). Architecture and schedule recommendations are provisional. Read [DATASET_GUIDE.md](DATASET_GUIDE.md) for the dataset and [MARIMO_GUIDE.md](MARIMO_GUIDE.md) for the workspace.

Start the editor from this project directory:

```sh
.venv/bin/marimo edit notebooks/research.py
```

The user is still shaping the idea. Methodologies are expected to change; these documents are a living record of the current direction, not a fixed specification.

Read [DATA_REPRESENTATION.md](DATA_REPRESENTATION.md) for a learning-first explanation of frames, trajectories, event labels, Python structures, and a proposed numerical representation. This is a plan, not implemented preprocessing.

All ten games have been structurally audited, and a five-second example window is saved. The next milestone is understanding the starter notebook, exploring trajectories, and refining the research idea and sample/label policy.

Marimo includes multi-window trajectory browsing and a saved [two-second half-court inventory](outputs/data_inspection/TWO_SECOND_HALFCOURT_AUDIT.md). The separate movement notebook reads saved history/future pairs and displays trained-model results. The full 200-epoch movement run and final Testing evaluation are complete: [FULL_TRAINING.md](FULL_TRAINING.md). Section 11 explains the code and AI terms for beginners; section 12 displays the learning curve and final scores. Methodology and tactic-label policy remain open; Testing has now been inspected and this exposure must be disclosed in future experiments.

The [Validation follow-up](VALIDATION_FOLLOWUP.md) is complete: role/per-game
diagnostics and nine predicted-path plots, matched seeds 42/7/123, and a
conditional warm restart with early stopping. No Testing evaluation was repeated.
Notebook sections 13–15 show the findings and worked LSTM/Transformer examples.
The epoch-277 continuation checkpoint is the lowest-Validation-MSE candidate;
language alignment and tactic classification remain unimplemented.


Frozen-feature inspection and the first pick/handoff diagnostic are documented in
[EMBEDDING_PROBE.md](EMBEDDING_PROBE.md), with saved results/figures in movement
notebook sections17–18. This is a fully labeled Validation diagnostic, not a
low-label result or a demonstrated advantage from movement pretraining.


Local LLM setup: [LLM_GUIDE.md](LLM_GUIDE.md) describes pinned Qwen3-0.6B, Apple
GPU generation and direct-embedding/gradient checks. Notebook section21 shows
saved results and a gated text-only preview. No language alignment is trained.
