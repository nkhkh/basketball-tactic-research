"""Explicit movement training entry point; notebook browsing never calls it."""
import json
import copy
import time
from pathlib import Path

import torch
from torch import nn

from src.data.movement_pairs import file_hash
from src.data.torch_dataset import MovementDataset, make_loader
from src.models.movement import MovementModel


def evaluate_movement(model, loader, device="cpu", *, allow_testing=False):
    """Validation by default; final Testing requires explicit opt-in."""
    if loader.dataset.partition != "Validation" and not (allow_testing and loader.dataset.partition == "Testing"):
        raise ValueError("Development evaluation requires Validation data")
    model.eval()
    totals = {name: {"sse": 0., "elements": 0, "distance": 0., "points": 0,
                     "final_distance": 0., "objects": 0} for name in ("model", "constant_velocity")}
    with torch.no_grad():
        for batch in loader:
            x, target = batch["input"].to(device), batch["target"].to(device)
            baseline = ((x[:, -1] - x[:, -2]) / .12).unsqueeze(1).expand_as(target)
            for name, prediction in (("model", model(x)), ("constant_velocity", baseline)):
                error = prediction - target
                distances = (.12 * error.cumsum(dim=1)).norm(dim=-1)
                row = totals[name]
                row["sse"] += error.square().sum().item()
                row["elements"] += error.numel()
                row["distance"] += distances.sum().item()
                row["points"] += distances.numel()
                row["final_distance"] += distances[:, -1].sum().item()
                row["objects"] += distances[:, -1].numel()
    if not all(row["elements"] for row in totals.values()):
        raise ValueError("Empty validation loader")
    return {name: {"velocity_mse": row["sse"] / row["elements"],
                   "ade_feet": row["distance"] / row["points"],
                   "fde_feet": row["final_distance"] / row["objects"]}
            for name, row in totals.items()}


def run_epoch(model, loader, optimizer=None, device="cpu"):
    training = optimizer is not None
    expected = "Training" if training else "Validation"
    if loader.dataset.partition != expected:
        raise ValueError(f"This operation requires {expected} data; test evaluation is separate")
    model.train(training)
    squared_error, elements = 0., 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            x, target = batch["input"].to(device), batch["target"].to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            if prediction.shape != target.shape:
                raise ValueError("Output and target shapes differ")
            loss = nn.functional.mse_loss(prediction, target)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            squared_error += loss.item() * target.numel()
            elements += target.numel()
    if not elements:
        raise ValueError("Empty data loader")
    return squared_error / elements


def train_movement(root, run_name, *, allow_weight_updates=False, progress=None,
                   config_path="configs/movement_model.json", evaluate_test=False):
    """Must explicitly opt in. Saves config, validation-selected checkpoint/log."""
    if not allow_weight_updates:
        raise ValueError("Training disabled: explicitly set allow_weight_updates=True")
    if not run_name or Path(run_name).name != run_name or run_name in (".", ".."):
        raise ValueError("Use a simple run directory name")
    root = Path(root)
    config = json.loads((root / config_path).read_text())
    if config["epochs"] < 1 or config.get("early_stopping_patience", 1) < 1:
        raise ValueError("Epochs and stopping patience must be positive")
    torch.manual_seed(config["seed"])
    horizon = config["horizon"]
    training = MovementDataset(root, "Training", horizon)
    validation = MovementDataset(root, "Validation", horizon)
    train_loader = make_loader(training, config["batch_size"], config["seed"])
    val_loader = make_loader(validation, config["batch_size"], config["seed"])
    model = MovementModel(horizon=horizon, **config["model"]).to(config["device"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=.5, patience=config["lr_scheduler_patience"],
        threshold=config.get("min_delta", 0.), threshold_mode="abs", min_lr=1e-6
    ) if "lr_scheduler_patience" in config else None
    output = root / "outputs/checkpoints/movement" / run_name
    output.mkdir(parents=True, exist_ok=False)
    provenance = {"config": config, "torch_version": str(torch.__version__),
                  "torch_threads": torch.get_num_threads(),
                  "source_sha256": {name: file_hash(root / name) for name in
                                    ("src/models/movement.py", "src/data/torch_dataset.py", "src/training/movement.py")},
                  "pair_manifest_sha256": file_hash(root / "data/processed/nets_movement_v1/manifest.json"),
                  "assignments": training.manifest["assignments"],
                  "training_samples": len(training), "validation_samples": len(validation)}
    (output / "run.json").write_text(json.dumps(provenance, indent=2) + "\n")
    # A separate model verifies one real update for the original pilot only.
    if config.get("run_smoke_step", True):
        smoke_model = copy.deepcopy(model)
        smoke_batch = next(iter(make_loader(training, config["batch_size"], config["seed"])))
        smoke_x, smoke_y = smoke_batch["input"].to(config["device"]), smoke_batch["target"].to(config["device"])
        smoke_model.eval()
        with torch.no_grad():
            before_loss = nn.functional.mse_loss(smoke_model(smoke_x), smoke_y).item()
        before_weights = {name: value.detach().clone() for name, value in smoke_model.named_parameters()}
        smoke_optimizer = torch.optim.Adam(smoke_model.parameters(), lr=config["learning_rate"])
        smoke_model.train()
        smoke_optimizer.zero_grad(set_to_none=True)
        smoke_loss = nn.functional.mse_loss(smoke_model(smoke_x), smoke_y)
        if not torch.isfinite(smoke_loss):
            raise ValueError("Nonfinite smoke loss")
        smoke_loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(smoke_model.parameters(), 1., error_if_nonfinite=True).item()
        smoke_optimizer.step()
        smoke_model.eval()
        with torch.no_grad():
            after_loss = nn.functional.mse_loss(smoke_model(smoke_x), smoke_y).item()
        changes = {component: sum((value.detach() - before_weights[name]).abs().sum().item()
                                 for name, value in smoke_model.named_parameters() if name.startswith(component))
                   for component in ("lstm", "transformer", "heads")}
        if not all(value > 0 for value in changes.values()):
            raise ValueError("Smoke step did not update all major components")
        smoke = {"before_eval_mse": before_loss, "after_eval_mse": after_loss,
                 "gradient_norm_before_clipping": gradient_norm, "weight_absolute_changes": changes,
                 "sample_ids": smoke_batch["sample_id"], "full_run_starts_from_fresh_weights": True}
        (output / "smoke_step.json").write_text(json.dumps(smoke, indent=2) + "\n")
        if progress:
            progress({"stage": "smoke_step", **smoke})
        del smoke_model, smoke_optimizer, before_weights
    torch.manual_seed(config["seed"])
    initial = evaluate_movement(model, val_loader, config["device"])
    (output / "initial_validation.json").write_text(json.dumps(initial, indent=2) + "\n")
    if progress:
        progress({"stage": "initial_validation", **initial})
    started = time.perf_counter()
    history, best = [], float("inf")
    stopping_reference, stale_epochs = float("inf"), 0
    stopping_reason = "maximum_epochs_reached"
    for epoch in range(1, config["epochs"] + 1):
        epoch_started = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loss = run_epoch(model, train_loader, optimizer, config["device"])
        val_loss = run_epoch(model, val_loader, device=config["device"])
        row = {"epoch": epoch, "training_velocity_mse": train_loss, "validation_velocity_mse": val_loss,
               "seconds": time.perf_counter() - epoch_started, "learning_rate": learning_rate}
        history.append(row)
        if val_loss < best:
            best = val_loss
            torch.save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                        "epoch": epoch, "validation_velocity_mse": val_loss, **provenance}, output / "best.pt")
        if scheduler is not None:
            scheduler.step(val_loss)
        if val_loss < stopping_reference - config.get("min_delta", 0.):
            stopping_reference, stale_epochs = val_loss, 0
        else:
            stale_epochs += 1
        row["epochs_without_meaningful_improvement"] = stale_epochs
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        if progress:
            progress(row)
        if "early_stopping_patience" in config and stale_epochs >= config["early_stopping_patience"]:
            stopping_reason = "validation_early_stopping"
            break
    checkpoint = torch.load(output / "best.pt", map_location=config["device"], weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    final = evaluate_movement(model, val_loader, config["device"])
    result = {"best_epoch": checkpoint["epoch"], "completed_epochs": len(history),
              "training_seconds": time.perf_counter() - started,
              "initial_validation": initial, "best_validation": final,
              "stopping_reason": stopping_reason, "optimizer_updates": len(history) * len(train_loader),
              "testing_evaluated": False}
    # Only after training/stopping/selection is finished do Testing files open.
    if evaluate_test:
        testing = MovementDataset(root, "Testing", horizon)
        result["final_testing"] = evaluate_movement(model, make_loader(testing, config["batch_size"], config["seed"]),
                                                    config["device"], allow_testing=True)
        result["testing_samples"] = len(testing)
        result["testing_evaluated"] = True
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    if progress:
        progress({"stage": "complete", **result})
    return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train the movement model; explicit opt-in required")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--train", action="store_true", help="Explicitly allow weight updates")
    parser.add_argument("--config", default="configs/movement_model.json")
    parser.add_argument("--evaluate-test", action="store_true", help="Evaluate selected checkpoint once on Testing")
    arguments = parser.parse_args()
    if not arguments.train:
        parser.error("Supply --train to explicitly allow weight updates")
    print(train_movement(Path(__file__).resolve().parents[2], arguments.run_name,
                         allow_weight_updates=True,
                         config_path=arguments.config, evaluate_test=arguments.evaluate_test,
                         progress=lambda row: print(json.dumps(row), flush=True)))
