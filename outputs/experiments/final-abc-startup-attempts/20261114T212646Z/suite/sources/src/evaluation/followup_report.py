"""Assemble completed Validation-only studies; no inference or training."""
import json
import statistics
from inspect import cleandoc
from pathlib import Path


def write_followup_report(root):
    root = Path(root)
    checkpoint_root = root / "outputs/checkpoints/movement"
    names = ["full-training-2026-10-22", "validation-seed-7-2026-10-22", "validation-seed-123-2026-10-22"]
    records = []
    for name in names:
        path = checkpoint_root / name
        run = json.loads((path / "run.json").read_text())
        results = json.loads((path / "results.json").read_text())
        if records:
            reference = records[0]["run"]
            if run["pair_manifest_sha256"] != reference["pair_manifest_sha256"] or run["assignments"] != reference["assignments"]:
                raise ValueError("Seed runs use different data/splits")
            if {k:v for k,v in run["config"].items() if k != "seed"} != {k:v for k,v in reference["config"].items() if k != "seed"}:
                raise ValueError("More than the seed changed between matched repeats")
            if any(run[k] != reference[k] for k in ("torch_threads", "torch_version", "source_sha256")):
                raise ValueError("Runtime/thread settings or core code changed between matched repeats")
            if results["testing_evaluated"]:
                raise ValueError("Seed repeat unexpectedly evaluated Testing")
        # Deliberately omit the historical original run's Testing scores.
        record = {"run_name": name, "run": run,
                  "results": {k:results[k] for k in ("completed_epochs", "best_epoch", "stopping_reason", "best_validation", "training_seconds")}}
        records.append(record)
    metrics = [r["results"]["best_validation"]["model"] for r in records]
    summary = {key: {"mean": statistics.mean(m[key] for m in metrics),
                     "sample_standard_deviation": statistics.stdev(m[key] for m in metrics),
                     "min": min(m[key] for m in metrics), "max": max(m[key] for m in metrics)}
               for key in ("velocity_mse", "ade_feet", "fde_feet")}
    rows = [{"Seed": r["run"]["config"]["seed"], "MSE": round(r["results"]["best_validation"]["model"]["velocity_mse"], 4),
             "ADE (ft)": round(r["results"]["best_validation"]["model"]["ade_feet"], 4),
             "FDE (ft)": round(r["results"]["best_validation"]["model"]["fde_feet"], 4)} for r in records]
    extension_path = checkpoint_root / "validation-extension-seed-42-2026-10-22"
    extended = json.loads((extension_path / "results.json").read_text())
    extended_run = json.loads((extension_path / "run.json").read_text())
    if extended["testing_evaluated"] or extended_run["pair_manifest_sha256"] != records[0]["run"]["pair_manifest_sha256"]:
        raise ValueError("Extension used Testing or different data")
    before, after = metrics[0], extended["best_validation"]["model"]
    extension_rows = [{"Metric": label, "Original": round(before[k], 4), "Longer run": round(after[k], 4)}
                      for k,label in (("velocity_mse", "Velocity MSE"), ("ade_feet", "ADE (feet)"), ("fde_feet", "FDE (feet)"))]
    candidates = [(r["run_name"], r["results"]["best_epoch"], r["results"]["best_validation"]["model"]["velocity_mse"]) for r in records]
    candidates.append((extension_path.name, extended["best_epoch"], after["velocity_mse"]))
    selected = min(candidates, key=lambda row: row[2])
    status = "; ".join(f"seed {r['run']['config']['seed']}: {r['results']['completed_epochs']} epochs, selected {r['results']['best_epoch']}" for r in records)
    explanation = f"""**Matched repeats completed.** {status}.

    All three runs used the same six Training/two Validation games, H10, architecture,
    optimizer, stopping rules, 200-epoch cap and eight CPU threads; only the seed changed.
    A seed controls starting weights, batch shuffling and dropout. Each score is
    from that run's lowest-Validation-MSE checkpoint, not necessarily its final epoch.

    Across three seeds: Validation MSE **{summary['velocity_mse']['mean']:.4f} ± {summary['velocity_mse']['sample_standard_deviation']:.4f}**;
    ADE **{summary['ade_feet']['mean']:.4f} ± {summary['ade_feet']['sample_standard_deviation']:.4f} feet**;
    FDE **{summary['fde_feet']['mean']:.4f} ± {summary['fde_feet']['sample_standard_deviation']:.4f} feet**.
    ± is sample standard deviation across seeds: how much these three runs vary.
    It is not a confidence interval across games or proof of statistical significance.
    We keep three separate models; the mean summarizes their scores, not an ensemble
    prediction or averaged model weights.
    No Testing evaluation was repeated; the original seed-42 Testing result remains historical.
    """
    reason = "Validation early stopping" if extended["stopping_reason"] == "validation_early_stopping" else "the maximum total epoch cap"
    extension_explanation = f"""### Conditional longer run — separate from the three-seed average

    The original run improved its best Validation MSE by 3.7% in its last 50 epochs
    relative to the preceding 50, with a new best at epoch 198. This passed the
    declared continuation gate (at least 1% and a new best in the final 15 epochs).

    We restored the original **epoch-198** weights and Adam state and reconstructed
    the learning-rate scheduler from saved Validation history. Its old checkpoint
    lacked random/shuffling state, so this is a **disclosed warm restart**, not an
    exact uninterrupted continuation. The original epochs 199–200 are not part of
    this branch. New continuation checkpoints preserve full state for exact CPU
    epoch-boundary resumption; a split-versus-uninterrupted code check passed.

    Added **{extended['additional_epochs']} epochs** and stopped at total epoch
    **{extended['completed_total_epoch']}** due to **{reason}**. Best checkpoint:
    **epoch {extended['best_epoch']}**. Velocity MSE changed by
    **{100*(1-after['velocity_mse']/before['velocity_mse']):.2f}%** relative to the original model (positive means improvement).
    This extra-budget result is excluded from the matched-seed mean/std above.
    No Testing data were loaded. Original checkpoint and prior scores are preserved.

    Lowest Validation-MSE encoder candidate among these completed runs:
    **`{selected[0]}/best.pt`**, epoch **{selected[1]}**. This is a Validation-based
    candidate for later language alignment, not a claim of best tactic recognition.
    No new Testing score has been measured for the new candidates. The movement-only
    and language-informed downstream comparisons should start from the same chosen
    encoder. We have not started language alignment or implemented a tactic classifier.
    """
    explanation, extension_explanation = cleandoc(explanation), cleandoc(extension_explanation)
    report = {"partition": "Validation", "new_testing_evaluations": 0, "matched_seed_records": records,
              "seed_statistics": summary, "seed_rows": rows,
              "extension": {"run": extended_run, "results": extended},
              "extension_rows": extension_rows, "recommended_encoder_run": selected[0],
              "recommended_encoder_epoch": selected[1], "selection_metric": "Validation velocity MSE",
              "notebook_explanation": explanation, "extension_explanation": extension_explanation}
    import os
    import tempfile
    cache = tempfile.mkdtemp(prefix="basketball-report-mpl-")
    os.environ.setdefault("MPLCONFIGDIR", cache)
    os.environ.setdefault("XDG_CACHE_HOME", cache)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 1, figsize=(7, 8), layout="constrained")
    for record in records:
        history = json.loads((checkpoint_root / record["run_name"] / "history.json").read_text())
        for axis in axes:
            axis.plot([r["epoch"] for r in history], [r["validation_velocity_mse"] for r in history],
                      label=f"Seed {record['run']['config']['seed']}", linewidth=1.5)
    axes[0].set_title("Matched-seed Validation learning curves")
    axes[1].set_title("Closer view of epochs 140–200")
    axes[1].set_xlim(140, 200)
    tail = [r["validation_velocity_mse"] for record in records for r in
            json.loads((checkpoint_root / record["run_name"] / "history.json").read_text()) if r["epoch"] >= 140]
    axes[1].set_ylim(min(tail)*.98, max(tail)*1.02)
    for axis in axes:
        axis.set(xlabel="Epoch", ylabel="Validation velocity MSE (ft/s)²")
        axis.grid(alpha=.25)
        axis.legend()
    figure.savefig(root / "outputs/training/validation_seed_curves.png", dpi=150)
    plt.close(figure)
    history = json.loads((extension_path / "history.json").read_text())
    branch = [r for r in history if r["epoch"] >= extended["start_epoch"]]
    figure, axis = plt.subplots(figsize=(7, 4.5), layout="constrained")
    axis.plot([r["epoch"] for r in branch], [r["validation_velocity_mse"] for r in branch], color="#7c3aed", label="Warm-restart branch")
    axis.axhline(before["velocity_mse"], linestyle="--", color="#6b7280", label="Original selected checkpoint")
    axis.scatter([extended["best_epoch"]], [after["velocity_mse"]], color="#15803d", zorder=3, label="Selected continuation checkpoint")
    axis.set(title="Validation-only continuation from epoch 198", xlabel="Epoch label (original 199–200 are not in this branch)",
             ylabel="Validation velocity MSE (ft/s)²")
    axis.grid(alpha=.25)
    axis.legend()
    figure.savefig(root / "outputs/training/validation_extension_curve.png", dpi=150)
    plt.close(figure)
    report["seed_curve"] = "outputs/training/validation_seed_curves.png"
    report["extension_curve"] = "outputs/training/validation_extension_curve.png"
    (root / "outputs/training/validation_followup.json").write_text(json.dumps(report, indent=2) + "\n")
    diagnostics = json.loads((root / "outputs/training/validation_diagnostics/report.json").read_text())
    role_rows = "\n".join(f"| {role} | {diagnostics['model'][role]['velocity_mse']:.4f} | {diagnostics['model'][role]['ade_feet']:.4f} | {diagnostics['model'][role]['fde_feet']:.4f} | {diagnostics['constant_velocity'][role]['ade_feet']:.4f} |"
                          for role in ("attackers", "defenders", "ball", "all"))
    seed_md = "\n".join(f"| {r['Seed']} | {r['MSE']:.4f} | {r['ADE (ft)']:.4f} | {r['FDE (ft)']:.4f} |" for r in rows)
    extension_md = "\n".join(f"| {r['Metric']} | {r['Original']:.4f} | {r['Longer run']:.4f} |" for r in extension_rows)
    document = f"""# Validation follow-up — 22 October 2026

Completed the three user-authorized checks before language representation work.
All new analysis and model selection used Validation. **No new Testing evaluation
was performed.** Historical original seed-42 Testing scores remain separate;
new model candidates have no new Testing scores. No language model, alignment
module or tactic classifier was trained.

## 1. Original model: role/per-game errors and predicted paths

The diagnostics use the original seed-42 epoch-198 checkpoint on all 2,879
Validation windows. All three error metrics improve over constant velocity for
attackers, defenders and ball, and all-object metrics improve on each of the two
Validation games separately. Metrics below average observations, not independent
games. Units: velocity MSE in (ft/s)², ADE/FDE in feet. Lower is better.

| Role | Model MSE | Model ADE | Model FDE | Baseline ADE |
|---|---:|---:|---:|---:|
{role_rows}

Ball errors are larger than player errors. This separates a limitation hidden
by the all-object score; it does not by itself diagnose the cause or prove data
are bad. Offensive-only metrics are closer to NETS's published evaluation
definition, but different datasets/splits prevent a direct benchmark claim.

Nine plots show the 10th/50th/90th-percentile all-object window errors, with
fixed slots 0/5/10 (attacker/defender/ball) within each. This selection rule is
disclosed; these are not nine random plays or cherry-picked successes. Some
individual forecasts overshoot or lose to constant velocity. Notebook section13
lets the user select each plot. PNGs and full per-game/role metrics are under
`outputs/training/validation_diagnostics/`.

## 2. Matched-seed repeats

{explanation}

| Seed | Validation velocity MSE | ADE (feet) | FDE (feet) |
|---|---:|---:|---:|
{seed_md}

![Matched seed learning curves](outputs/training/validation_seed_curves.png)

These repetitions measure variability from initialization/shuffling/dropout,
holding dataset/split/protocol fixed. Three seeds are not three independent
datasets or a game-level uncertainty estimate. The selected epoch may differ
because the stopping rules and Validation-based checkpoint selection are the
same, not because every run must execute the same number of epochs.

## 3. Conditional longer run

{extension_explanation}

| Metric | Original seed42 | Longer seed42 |
|---|---:|---:|
{extension_md}

![Warm-restart learning curve](outputs/training/validation_extension_curve.png)

Decision evidence: `outputs/training/extension_decision.json`.
Continuation code: `src/training/continuation.py`. Native continuation files
retain model/Adam/scheduler state, Torch and DataLoader generator states,
history and stopping counters. The old checkpoint requires explicit
`allow_legacy_restart=True`; a native `last.pt` can resume without that flag.
Exact CPU resumption assumes unchanged data, code/configuration and compatible
runtime; it is not a promise of bitwise equality across hardware or Torch versions.
Original files are preserved and new run names cannot overwrite them.

## Worked encoder examples in the notebook

Section14 uses actual trained embeddings from Validation sample
`{diagnostics['encoder_lesson']['sample_id']}`. The LSTM receives ten past x/y
pairs per object and yields 64 features. Replacing one attacker's history with a
stationary history at the same endpoint changes its embedding, demonstrating
dependence on the past. Moving a defender by an artificial +3 feet in y leaves
that attacker's LSTM embedding unchanged but changes its 96-feature Transformer
embedding and velocity forecast. This illustrates cross-object computation,
not causal basketball understanding or a learned named tactic. Feature values
are anonymous learned numbers, not predefined speed/strategy dimensions.

We currently have learned per-object histories `[1,11,64]`, contextual object
features `[1,11,96]`, a pooled scene vector `[1,288]` and a movement-prediction
head `[1,10,11,2]`. Choosing object tokens versus pooled features for language
alignment remains open. Section15 displays this follow-up's final numbers.
Opening the notebook/refreshing saved reports never starts training.

## Artifacts, reproducibility and scope

Seed configs: `configs/movement_seed_7.json`, `configs/movement_seed_123.json`.
Weights/logs: separate ignored folders under `outputs/checkpoints/movement/`
with the run names above. The continuation preserves `best.pt` and `last.pt`.
Compact summary: `outputs/training/validation_followup.json`; original complete
per-epoch logs remain with checkpoints. Diagnostics code:
`src/evaluation/movement_diagnostics.py`; report assembly:
`src/evaluation/followup_report.py`. Matplotlib 3.11.2 was installed/pinned for
standard standalone figures. Raw data, prepared pairs and game assignments were
not rebuilt or changed. No GitHub push was requested.

Thirteen code checks passed, including role-slot aggregation and a split-versus-
uninterrupted resume comparison with dropout, shuffling and Adam. Source
provenance, data manifest hashes and selected checkpoints are retained. These
checks validate implementation; Validation scores do not establish tactic
recognition quality or language-alignment benefit. The research remains evolving.
"""
    (root / "VALIDATION_FOLLOWUP.md").write_text(document)
    return report
