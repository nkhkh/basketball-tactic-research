"""Validation-only continuation; legacy checkpoints require disclosed warm restart."""
import json
import time
from pathlib import Path

import torch

from src.data.movement_pairs import file_hash
from src.data.torch_dataset import MovementDataset, make_loader
from src.models.movement import MovementModel
from src.training.movement import evaluate_movement, run_epoch


def stopping_state(history, min_delta):
    reference, stale = float("inf"), 0
    for row in history:
        if row["validation_velocity_mse"] < reference - min_delta:
            reference, stale = row["validation_velocity_mse"], 0
        else:
            stale += 1
    return reference, stale


def continue_movement(root, source_checkpoint, run_name, *, max_epoch=400,
                      allow_weight_updates=False, allow_legacy_restart=False, progress=None):
    if not allow_weight_updates:
        raise ValueError("Continuation requires explicit weight-update opt-in")
    if not run_name or Path(run_name).name != run_name or run_name in (".", ".."):
        raise ValueError("Use a simple new run name")
    root, source_path = Path(root), Path(source_checkpoint)
    source = torch.load(source_path, map_location="cpu", weights_only=True)
    config, start = source["config"], source["epoch"]
    if config["device"] != "cpu" or max_epoch <= start:
        raise ValueError("CPU continuation requires a later maximum epoch")
    manifest_path = root / "data/processed/nets_movement_v1/manifest.json"
    if source["pair_manifest_sha256"] != file_hash(manifest_path):
        raise ValueError("Prepared data changed since the source checkpoint")
    native = "resume_state" in source
    if not native and not allow_legacy_restart:
        raise ValueError("Legacy checkpoint lacks RNG/scheduler state; explicitly opt into a warm restart")
    torch.set_num_threads(source.get("torch_threads", 8))
    torch.manual_seed(config["seed"])
    train = MovementDataset(root, "Training", config["horizon"])
    validation = MovementDataset(root, "Validation", config["horizon"])
    if train.manifest["assignments"] != source["assignments"]:
        raise ValueError("Split differs from source checkpoint")
    loader = make_loader(train, config["batch_size"], config["seed"])
    val_loader = make_loader(validation, config["batch_size"], config["seed"])
    model = MovementModel(horizon=config["horizon"], **config["model"])
    model.load_state_dict(source["model_state"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    optimizer.load_state_dict(source["optimizer_state"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=.5, patience=config["lr_scheduler_patience"],
        threshold=config["min_delta"], threshold_mode="abs", min_lr=1e-6)
    if native:
        state = source["resume_state"]
        history = state["history"]
        scheduler.load_state_dict(state["scheduler"])
        reference, stale = state["reference"], state["stale"]
        best = state["best_validation_mse"]
    else:
        history = [r for r in json.loads((source_path.parent / "history.json").read_text()) if r["epoch"] <= start]
        if not history or history[-1]["epoch"] != start:
            raise ValueError("Source epoch history is missing")
        # Scheduler decisions depend only on validation history, so reconstruct them.
        dummy_optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=config["learning_rate"])
        dummy_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            dummy_optimizer, mode="min", factor=.5, patience=config["lr_scheduler_patience"],
            threshold=config["min_delta"], threshold_mode="abs", min_lr=1e-6)
        for row in history:
            dummy_scheduler.step(row["validation_velocity_mse"])
        scheduler.load_state_dict(dummy_scheduler.state_dict())
        if abs(dummy_optimizer.param_groups[0]["lr"] - optimizer.param_groups[0]["lr"]) > 1e-12:
            raise ValueError("Reconstructed scheduler disagrees with saved optimizer learning rate")
        reference, stale = stopping_state(history, config["min_delta"])
        best = source["validation_velocity_mse"]
    output = root / "outputs/checkpoints/movement" / run_name
    output.mkdir(parents=True, exist_ok=False)
    provenance = {"config": config, "torch_version": str(torch.__version__),
                  "torch_threads": torch.get_num_threads(), "assignments": train.manifest["assignments"],
                  "pair_manifest_sha256": file_hash(manifest_path), "training_samples": len(train),
                  "validation_samples": len(validation), "source_checkpoint": str(source_path),
                  "source_checkpoint_sha256": file_hash(source_path), "start_epoch": start,
                  "maximum_total_epoch": max_epoch,
                  "resume_mode": "exact_epoch_boundary" if native else "legacy_warm_restart",
                  "source_sha256": {name: file_hash(root / name) for name in
                                    ("src/training/continuation.py", "src/training/movement.py", "src/models/movement.py")}}
    (output / "run.json").write_text(json.dumps(provenance, indent=2) + "\n")
    initial = evaluate_movement(model, val_loader)
    if native:
        torch.set_rng_state(state["torch_rng"])
        loader.generator.set_state(state["training_loader_rng"])
        val_loader.generator.set_state(state["validation_loader_rng"])
    else:
        # Missing RNG state cannot be recovered: restart dropout/shuffling explicitly.
        torch.manual_seed(config["seed"])

    def snapshot(epoch):
        return {"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "epoch": epoch, "validation_velocity_mse": history[-1]["validation_velocity_mse"],
                **provenance, "resume_state": {
                    "torch_rng": torch.get_rng_state(), "training_loader_rng": loader.generator.get_state(),
                    "validation_loader_rng": val_loader.generator.get_state(), "scheduler": scheduler.state_dict(),
                    "reference": reference, "stale": stale, "best_validation_mse": best, "history": history}}

    # A last-epoch resume may start later than its historical best checkpoint.
    if source["validation_velocity_mse"] > best:
        fallback = torch.load(source_path.parent / "best.pt", map_location="cpu", weights_only=True)
        if abs(fallback["validation_velocity_mse"] - best) > 1e-8:
            raise ValueError("Historical best checkpoint is missing or inconsistent")
        torch.save(fallback, output / "best.pt")
    else:
        torch.save(snapshot(start), output / "best.pt")
    began, added, reason = time.perf_counter(), 0, "maximum_epochs_reached"
    for epoch in range(start + 1, max_epoch + 1):
        began_epoch = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        training_loss = run_epoch(model, loader, optimizer)
        val_loss = run_epoch(model, val_loader)
        improved = val_loss < best
        if improved:
            best = val_loss
        scheduler.step(val_loss)
        if val_loss < reference - config["min_delta"]:
            reference, stale = val_loss, 0
        else:
            stale += 1
        row = {"epoch": epoch, "training_velocity_mse": training_loss, "validation_velocity_mse": val_loss,
               "learning_rate": lr, "seconds": time.perf_counter() - began_epoch,
               "epochs_without_meaningful_improvement": stale}
        history.append(row)
        checkpoint = snapshot(epoch)
        torch.save(checkpoint, output / "last.pt")
        if improved:
            torch.save(checkpoint, output / "best.pt")
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        added += 1
        if progress:
            progress(row)
        if stale >= config["early_stopping_patience"]:
            reason = "validation_early_stopping"
            break
    checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    result = {"best_epoch": checkpoint["epoch"], "start_epoch": start,
              "completed_total_epoch": history[-1]["epoch"], "additional_epochs": added,
              "additional_optimizer_updates": added * len(loader), "stopping_reason": reason,
              "initial_validation": initial, "best_validation": evaluate_movement(model, val_loader),
              "training_seconds": time.perf_counter() - began, "testing_evaluated": False,
              "resume_mode": provenance["resume_mode"]}
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    if progress:
        progress({"stage": "complete", **result})
    return output
