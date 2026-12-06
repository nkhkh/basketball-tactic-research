# Basketball tactic recognition research

Owner: Nadim Khamis.

Project repository: [nkhkh/basketball-tactic-research](https://github.com/nkhkh/basketball-tactic-research). The pinned SkillCorner data used in the paper are included under `data/raw/skillcorner/`, with the upstream MIT license and checksum manifest. Local environments, regenerable processed arrays, and model checkpoints are excluded from Git.

User-confirmed dataset: [SkillCorner basketball open data](https://github.com/SkillCorner/opendata-basketball). This project uses basketball player and ball coordinates.

This research investigates whether language-informed representations help recognize coordinated basketball activities from player and ball tracking data when training labels are scarce.

## Reproduce the paper

From the repository root, create a Python 3.11 environment and use the read-only results notebook. This path does not download Qwen, load checkpoints, or run training.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install 'marimo==0.25.1' 'matplotlib==3.11.2'
.venv/bin/marimo run notebooks/paper_results.py
```

The notebook reads the audited result artifacts, rebuilds the main results tables, and provides the results figure for download. For a scripted export and the experiment-by-experiment walkthrough, see [Reproducing the Paper](REPRODUCIBILITY.md). The walkthrough distinguishes regenerating reported results from rerunning training or replaying predictions with the original locked checkpoints.

