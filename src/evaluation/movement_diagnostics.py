"""Validation role errors, representative trajectories and encoder demonstrations."""
import json
import tempfile
from pathlib import Path

import torch

from src.data.movement_pairs import file_hash
from src.data.torch_dataset import MovementDataset, make_loader
from src.models.movement import MovementModel


def metrics_by_role(prediction, target):
    if prediction.shape != target.shape or target.ndim != 4 or target.shape[2:] != (11, 2):
        raise ValueError("Expected matching [batch,horizon,11,2] velocities")
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("Nonfinite predictions or targets")
    result = {}
    for name, slots in {"all": slice(None), "attackers": slice(0, 5),
                        "defenders": slice(5, 10), "ball": slice(10, 11)}.items():
        error = (prediction - target)[:, :, slots]
        distance = (.12 * error.cumsum(1)).norm(dim=-1)
        result[name] = {"velocity_mse": error.double().square().mean().item(),
                        "ade_feet": distance.double().mean().item(),
                        "fde_feet": distance[:, -1].double().mean().item()}
    return result


def analyze_validation(root, checkpoint_path):
    """Read only Validation; save diagnostics without weight updates."""
    root, checkpoint_path = Path(root), Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["pair_manifest_sha256"] != file_hash(root / "data/processed/nets_movement_v1/manifest.json"):
        raise ValueError("Source data changed")
    config = checkpoint["config"]
    data = MovementDataset(root, "Validation", config["horizon"])
    model = MovementModel(horizon=config["horizon"], **config["model"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    predictions = []
    with torch.no_grad():
        for batch in make_loader(data, config["batch_size"], config["seed"]):
            predictions.append(model(batch["input"]))
    prediction = torch.cat(predictions)
    baseline = ((data.inputs[:, -1] - data.inputs[:, -2]) / .12).unsqueeze(1).expand_as(data.targets)
    report = {"partition": "Validation", "testing_evaluated": False,
              "source_checkpoint": str(checkpoint_path), "checkpoint_sha256": file_hash(checkpoint_path),
              "samples": len(data), "best_epoch": checkpoint["epoch"],
              "model": metrics_by_role(prediction, data.targets),
              "constant_velocity": metrics_by_role(baseline, data.targets), "by_game": {}}
    for game in sorted({data.indices[s]["game_id"] for s in data.sample_ids}):
        selected = torch.tensor([data.indices[s]["game_id"] == game for s in data.sample_ids])
        report["by_game"][game] = {"samples": int(selected.sum()),
                                   "model": metrics_by_role(prediction[selected], data.targets[selected]),
                                   "constant_velocity": metrics_by_role(baseline[selected], data.targets[selected])}
    distances = (.12 * (prediction - data.targets).cumsum(1)).norm(dim=-1)
    window_errors = distances.mean((1, 2))
    order = sorted(range(len(data)), key=lambda i: (window_errors[i].item(), data.sample_ids[i]))
    report["window_ade_quantiles_feet"] = {str(q): torch.quantile(window_errors, q).item() for q in (.1, .5, .9, .95)}
    selected_indices = [order[round(q * (len(order) - 1))] for q in (.1, .5, .9)]
    # Standard plotting, headless; cache stays outside the project/environment.
    import os
    os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="basketball-mpl-"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = root / "outputs/training/validation_diagnostics"
    output.mkdir(parents=True, exist_ok=True)
    report["plot_selection"] = "10th, 50th, 90th percentile of model all-object window ADE; slots 0/5/10 within each window"
    report["examples"] = []
    for q, i in zip((.1, .5, .9), selected_indices):
        sample_id = data.sample_ids[i]
        x, target = data.inputs[i], data.targets[i]
        true_xy = x[-1].unsqueeze(0) + .12 * target.cumsum(0)
        predicted_xy = x[-1].unsqueeze(0) + .12 * prediction[i].cumsum(0)
        baseline_xy = x[-1].unsqueeze(0) + .12 * baseline[i].cumsum(0)
        entry = {"quantile": q, "sample_id": sample_id, "metadata": data.indices[sample_id],
                 "window_ade_feet": window_errors[i].item(), "plots": {}}
        for role, slot in (("attacker", 0), ("defender", 5), ("ball", 10)):
            fig, ax = plt.subplots(figsize=(6.4, 5.2), layout="constrained")
            ax.plot(x[:, slot, 0], x[:, slot, 1], "o-", color="#2563eb", label="Observed past")
            for xy, color, label, style in ((true_xy, "#111827", "Actual future", "-"),
                                          (predicted_xy, "#16a34a", "Model prediction", "--"),
                                          (baseline_xy, "#ea580c", "Constant velocity", ":")):
                path = torch.cat([x[-1:, slot], xy[:, slot]])
                ax.plot(path[:, 0], path[:, 1], style, color=color, label=label, linewidth=2)
                ax.scatter(path[-1, 0], path[-1, 1], marker="x", color=color)
            ax.scatter(x[-1, slot, 0], x[-1, slot, 1], s=120, facecolors="none", edgecolors="#2563eb", label="Last observed position")
            ax.set(xlabel="Normalized x (feet)", ylabel="Normalized y (feet)",
                   title=f"Validation {int(q*100)}th-percentile window — {role}\n{sample_id} · future = 1.2 s")
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
            fig.savefig(output / f"q{int(q*100)}_{role}.png", dpi=150)
            plt.close(fig)
            entry["plots"][role] = f"outputs/training/validation_diagnostics/q{int(q*100)}_{role}.png"
        report["examples"].append(entry)

    # Real median-error example plus two clearly artificial teaching changes.
    i = selected_indices[1]
    x = data.inputs[i:i+1].clone()
    stationary = x.clone()
    stationary[:, :, 0] = x[:, -1:, 0]
    defender = 5 + int((x[0, -1, 5:10] - x[0, -1, 0]).norm(dim=-1).argmin())
    shifted = x.clone()
    shifted[:, :, defender, 1] += 3.
    with torch.no_grad():
        real, stopped, changed = model.encode(x), model.encode(stationary), model.encode(shifted)
        original_forecast, changed_forecast = model(x), model(shifted)
    report["encoder_lesson"] = {
        "sample_id": data.sample_ids[i], "focal_slot": 0, "shifted_defender_slot": defender,
        "input_history_xy": x[0, :, 0].tolist(),
        "individual_embedding_first_eight": real["individual"][0, 0, :8].tolist(),
        "context_embedding_first_eight": real["context"][0, 0, :8].tolist(),
        "individual_shape": list(real["individual"].shape), "context_shape": list(real["context"].shape),
        "pooled_shape": list(real["pooled"].shape),
        "stationary_history_individual_change_norm": (real["individual"][0, 0] - stopped["individual"][0, 0]).norm().item(),
        "other_player_shift_individual_change_norm": (real["individual"][0, 0] - changed["individual"][0, 0]).norm().item(),
        "other_player_shift_context_change_norm": (real["context"][0, 0] - changed["context"][0, 0]).norm().item(),
        "other_player_shift_forecast_change_norm": (original_forecast[0, :, 0] - changed_forecast[0, :, 0]).norm().item(),
        "perturbations_are_artificial": True,
        "explanation": "Focal history held fixed when one defender is translated 3 feet in y; an architecture demonstration, not causal validation of basketball understanding."}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
