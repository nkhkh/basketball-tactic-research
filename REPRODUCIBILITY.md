# Reproducing the paper

## 1. Data and environment

Clone `nkhkh/basketball-tactic-research` and run commands from the root. The repository includes the SkillCorner tracking data, game metadata and provider event annotations from upstream revision `4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66`. See [the upstream license](data/raw/skillcorner/LICENSE) and [import manifest](data/raw/skillcorner/IMPORT_MANIFEST.json). Tracking files are stored as original compressed bytes, not Git LFS pointers. If the bundle is missing, run `python3 scripts/import_dataset.py --commit 4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66` to retrieve the pinned source files. Run `python3 scripts/audit_dataset.py` to inspect the local dataset. The source event annotations are provider-generated labels, not independent manual annotations.

Follow the environment setup in [README](README.md#reproduce-the-paper). The original Qwen runs used Apple Silicon with PyTorch MPS; the results notebook itself doesn't need MPS. For training, install `requirements.lock.txt` on the recorded platform and download the exact [Qwen snapshot](QWEN3_1_7B_SETUP.md) to the path specified by `configs/language_model_v2_qwen3_1_7b.json`. For example, in a separate reproduction checkout:

```sh
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-1.7B", revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", cache_dir="outputs/checkpoints/llm/hub")'
```

## 2. Regenerate the reported results without training

```sh
.venv/bin/marimo run notebooks/paper_results.py
.venv/bin/marimo export html notebooks/paper_results.py -o /tmp/basketball-paper-results.html
```

Use **Download Figure 2** in the notebook. Figure 1 can be regenerated with `.venv/bin/python outputs/paper/full-draft-2026-11-21/build_framework_training_figure.py`. That script writes PNG and PDF beside itself.

The expanded test panel, locked fit registry, per-seed and per-game results, paired differences and audit receipts are in `outputs/experiments/expanded-final-evaluation-2026-11-17/`. `protocol.json` lists the exact event windows. The historical studies below each retain their subset or QA-selection manifests, outputs and audit receipts. The expanded panel is the per-seed union of the two component panels, not an average of their scores. Historical analyses stay on the original panel.

## 3. Walk through the experiments

Use a **separate checkout** for regeneration or retraining. Do not overwrite the archived reports. The following are the historical entry points and their prerequisites, not a single fresh-clone training script: several runners deliberately refuse existing output directories or require exact hashes for upstream checkpoints, feature caches and saved predictions. The checkpoints under `outputs/checkpoints/` are not bundled. Rebuilding them from training is not guaranteed to reproduce the archived checkpoint bytes or satisfy historical locks. Do not disable the locks or substitute newly trained checkpoints and call that an exact replay.

| Order | Experiment | How to follow or reproduce it |
| --- | --- | --- |
| 1 | Window preparation and forecasting encoder | Run `prepare_dataset(Path.cwd())` from `src.data.preparation`, then `prepare_movement_pairs(Path.cwd())` from `src.data.movement_pairs` (import `Path` from `pathlib`). Follow [Full Training](FULL_TRAINING.md) for the `src.training.movement` command and [Validation Follow-up](VALIDATION_FOLLOWUP.md) for the warm restart with `src.training.continuation.continue_movement`. Export the retained checkpoint with `src.models.frozen_encoder.export_frozen_encoder` and compare provenance with `outputs/training/frozen_encoder_manifest.json`. |
| 2 | Correct individual and group QA (CQ) | Run `src.training.alignment_v2_cumulative --train` using the pinned encoder/Qwen artifacts. This runner builds the individual QA records through `src.data.alignment_v2_cumulative.all_v2_records`. Follow [Temporal/Team Preparation](V2_TEMPORAL_TEAM_PREPARATION.md) and [Temporal/Team Training](V2_TEMPORAL_TEAM_TRAINING_RESULTS.md) to build the group QA and run `src.training.alignment_temporal_team --train`. CQ uses the completed correctly paired temporal arm B of that earlier study, not the paper's later group-shuffled control also named B. See [Individual QA Results](V2_INCREMENTAL_RESULTS.md) and the saved group-arm outputs for the QA checks. |
| 3 | Five-budget NETS-style and joint Qwen curves | Prepare the paired label subsets with `src.data.activity_label_budget_preparation` after restoring its locked encoder, alignment and source selections. Run `src.training.activity_label_efficiency --train` and then `src.training.activity_three_ball_joint --train` for the three-Ball readout. See [NETS Comparison](NETS_VS_LANGUAGE_LABEL_BUDGET_RESULTS.md) and [Three-Ball Joint Comparison](THREE_BALL_JOINT_COMPARISON.md). Keep the same training subsets, whole-game validation split, and checkpoint policy across methods. |
| 4 | Historical Qwen/projector factorial | With the benchmark and CQ references available, use `src.training.component_study` as described in [Component Study Status](COMPONENT_ABLATION_RUN_STATUS.md). Use `src.evaluation.activity_component_ablation_report --audit` for the saved-only audit with its required artifacts. The historical averaging bypass is not the final ordered A condition. |
| 5 | Historical QA scaling | Build the expanded QA inventory with `src.data.temporal_team_budget5400` after restoring the base inventory and reserved IDs, then follow [Expanded QA Status](EXPANDED5400_EXPERIMENT_STATUS.md) for `src.training.expanded_study`. It runs alignment, alignment audit, the matched joint classifier fits and the classifier audit. Compare with `outputs/classification/activity-three-ball-expanded5400-2026-11-02/`. |
| 6 | Final ordered bypass A, group-shuffled B, and sensitivity controls | Follow [Final A/B/C Runbook](FINAL_ABC_EXPERIMENT_RUNBOOK.md). `src.training.final_abc` describes the run without training; `--run` is the historical execution path after preflight and reference checks. The paper reports timing shifts and fixed position offsets from `outputs/classification/activity-final-abc-2026-11-14/reports/`; those checks do not use the expanded panel. |
| 7 | All-stage mismatched QA (B2) | Follow [B2 Runbook](B2_FULL_PAIRING_RUNBOOK_2026_11_16.md): `src.training.b2_study` describes the study, `--prepare` builds the donor maps, `--preflight` checks the setup, and `--run` executes the locked study with its required reference artifacts. Preserve the correctly paired validation targets and correct downstream activity labels. The original run is complete and should not be rerun in the archive. |
| 8 | Expanded final test and CPU verification | Follow [Expanded Evaluation Protocol](EXPANDED_FINAL_EVALUATION_2026_11_17.md). `src.evaluation.expanded_final_evaluation --run` requires the original locked models, scalers and saved predictions and performs only missing inference. `--audit` requires the saved feature and prediction artifacts; it replays saved heads, not the encoder or Qwen. Without those checkpoint-side artifacts, use the notebook to reproduce the presentation from the audited CSV/JSON data. |

Run entries as `.venv/bin/python -m MODULE [OPTIONS]` unless the table names a Python function. Refer to the linked runbooks and each saved protocol for source paths, prerequisite artifacts, and exact settings. The current released-data path supports reproducing the reported tables and plot; an end-to-end fresh-clone training replay has not been verified.
