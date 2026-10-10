# Basketball tactic recognition research

Owner: Nadim Khamis. Context reviewed: 10 October 2026.

Project repository: [nkhkh/basketball-tactic-research](https://github.com/nkhkh/basketball-tactic-research) (private). Raw data and the local Python environment are excluded from Git; use the dataset import instructions and MARIMO_GUIDE.md when setting up another machine.

User-confirmed dataset: [SkillCorner basketball open data](https://github.com/SkillCorner/opendata-basketball). This project uses basketball player and ball coordinates.

This research investigates whether language-informed representations help recognize coordinated basketball activities from player and ball tracking data when training labels are scarce.

Start with [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for the research question, terminology, source corrections, and proposed technology. Read [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for the sequence of work and experimental controls.

Current state: all ten games and supporting source documentation imported (64 verified files, approximately 396.4 MB). Marimo 0.25.1 is installed in a project-local Python 3.11 environment. The explanatory [research notebook](notebooks/research.py) is the main interactive entry point. No model has been trained. Architecture and schedule recommendations are provisional. Read [DATASET_GUIDE.md](DATASET_GUIDE.md) for the dataset and [MARIMO_GUIDE.md](MARIMO_GUIDE.md) for the workspace.

Start the editor from this project directory:

```sh
.venv/bin/marimo edit notebooks/research.py
```

The user is still shaping the idea. Methodologies are expected to change; these documents are a living record of the current direction, not a fixed specification.

Read [DATA_REPRESENTATION.md](DATA_REPRESENTATION.md) for a learning-first explanation of frames, trajectories, event labels, Python structures, and a proposed numerical representation. This is a plan, not implemented preprocessing.

All ten games have been structurally audited, and a five-second example window is saved. The next milestone is understanding the starter notebook, exploring trajectories, and refining the research idea and sample/label policy.

Marimo now includes multi-window trajectory browsing and a saved [two-second half-court inventory](outputs/data_inspection/TWO_SECOND_HALFCOURT_AUDIT.md). Section 6 shows usable counts per game and lets you explore a whole-game training/validation/test split. No split, class policy, or training tensors have been finalized.
