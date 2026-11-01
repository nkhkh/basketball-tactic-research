"""Explicitly run a closed two-class representation diagnostic, not language alignment."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import torch
from torch import nn

from src.data.movement_pairs import file_hash
from src.models.frozen_encoder import FrozenMovementEncoder, load_frozen_encoder
from src.models.movement import MovementModel


def select_events(manifest, partition):
    if partition not in ("Training", "Validation"):
        raise ValueError("Probe does not access Testing")
    candidates = [w for w in manifest["windows"] if w["partition"] == partition
                  and w["kind"] in ("picks", "handoffs")]
    clean = [w for w in candidates if not w["combined"] and not w["other_target_center_in_window"]]
    selected = {}
    for w in sorted(clean, key=lambda w: (w["game_id"], w["start_frame"], w["event_id"])):
        selected.setdefault((w["game_id"], w["possession_id"]), w)
    rows = list(selected.values())
    return rows, {"candidates": len(candidates), "after_ambiguity_exclusions": len(clean),
                  "after_one_per_possession": len(rows), "classes": dict(Counter(w["kind"] for w in rows)),
                  "by_game": {g: dict(Counter(w["kind"] for w in rows if w["game_id"] == g))
                              for g in sorted({w["game_id"] for w in rows})}}


def standardize(train, validation):
    # Fit only on Training. Constant features are centered without dividing by zero.
    mean, std = train.mean(0), train.std(0, unbiased=False)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    return (train - mean) / std, (validation - mean) / std, mean, std


def score(labels, predictions):
    matrix = torch.zeros(2, 2, dtype=torch.int64)
    for y, p in zip(labels.tolist(), predictions.tolist()):
        matrix[y, p] += 1
    tp = matrix.diag().double()
    recall = tp / matrix.sum(1).clamp_min(1)
    precision = tp / matrix.sum(0).clamp_min(1)
    f1 = 2 * tp / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    return {"samples": len(labels), "accuracy": float(tp.sum() / len(labels)),
            "balanced_accuracy": float(recall.mean()), "macro_f1": float(f1.mean()),
            "recall": recall.tolist(), "precision": precision.tolist(), "f1": f1.tolist(),
            "confusion_matrix": matrix.tolist()}


def geometry_features(x):
    """113 simple features invariant to order within each team; no event metadata."""
    offense, defense, ball = x[:, :, :5], x[:, :, 5:10], x[:, :, 10]
    oc, dc = offense.mean(2), defense.mean(2)
    oradius = (offense - oc.unsqueeze(2)).square().sum(-1).mean(2).sqrt()
    dradius = (defense - dc.unsqueeze(2)).square().sum(-1).mean(2).sqrt()
    oball = (offense - ball.unsqueeze(2)).norm(dim=-1).min(2).values
    dball = (defense - ball.unsqueeze(2)).norm(dim=-1).min(2).values
    opposing = (offense.unsqueeze(3) - defense.unsqueeze(2)).norm(dim=-1).flatten(2).min(2).values
    time_features = torch.cat([oc, dc, ball, oradius.unsqueeze(-1), dradius.unsqueeze(-1),
                               oball.unsqueeze(-1), dball.unsqueeze(-1), opposing.unsqueeze(-1)], dim=-1)
    speed = (x[:, 1:] - x[:, :-1]).norm(dim=-1) / .12
    speeds = torch.stack([speed[:, :, :5].mean((1, 2)), speed[:, :, 5:10].mean((1, 2)),
                          speed[:, :, 10].mean(1)], dim=1)
    return torch.cat([time_features.flatten(1), speeds], dim=1)


def fit_probe(train, y, validation, config):
    train, validation, mean, std = standardize(train, validation)
    layer = nn.Linear(train.shape[1], 2)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    weights = len(y) / (2 * torch.bincount(y, minlength=2).float())
    optimizer = torch.optim.LBFGS(layer.parameters(), lr=config["learning_rate"],
                                max_iter=config["max_iterations"],
                                tolerance_grad=config["tolerance_grad"],
                                tolerance_change=config["tolerance_change"],
                                line_search_fn=config["line_search"])
    history = []

    def closure():
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(layer(train), y, weight=weights)
        loss = loss + config["l2"] * layer.weight.square().sum() / 2
        loss.backward()
        history.append({"objective_evaluation": len(history) + 1, "training_objective": loss.item(),
                        "max_abs_gradient": max(p.grad.abs().max().item() for p in layer.parameters())})
        return loss

    optimizer.step(closure)
    closure()  # Record the objective and gradient at the actual final weights.
    with torch.no_grad():
        train_prediction = layer(train).argmax(1)
        validation_prediction = layer(validation).argmax(1)
    state = {"weight": layer.weight.detach(), "bias": layer.bias.detach(), "mean": mean, "std": std}
    return train_prediction, validation_prediction, state, history


def embed(encoder, x):
    return torch.cat([encoder(batch)["pooled"] for batch in x.split(64)])


def run_probe(root, allow_probe_training=False):
    if not allow_probe_training:
        raise ValueError("Probe training requires explicit opt-in")
    root = Path(root)
    config_path = root / "configs/embedding_probe.json"
    config = json.loads(config_path.read_text())
    if config["partitions"] != ["Training", "Validation"]:
        raise ValueError("Only Training and Validation are permitted")
    torch.set_num_threads(config["torch_threads"])
    output = root / f"outputs/training/embedding_probe_v{config['version']}"
    saved = root / f"outputs/checkpoints/probes/embedding-probe-v{config['version']}"
    if output.exists() or saved.exists():
        raise FileExistsError("Keep existing results; choose a new version for a new experiment")
    manifest_path = root / "data/processed/two_second_v1/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    pair_manifest_path = root / "data/processed/nets_movement_v1/manifest.json"
    pairs = json.loads(pair_manifest_path.read_text())
    if manifest["assignments"] != pairs["assignments"]:
        raise ValueError("Event and pretraining partitions differ")
    if pairs["audit_sha256"] != file_hash(root / "outputs/data_inspection/two_second_halfcourt_audit.json") or pairs["split_config_sha256"] != file_hash(root / "configs/data_preparation.json"):
        raise ValueError("Source audit or split changed")
    encoder_path = root / config["encoder"]
    receipt = json.loads((root / "outputs/training/frozen_encoder_manifest.json").read_text())
    if receipt["artifact_sha256"] != file_hash(encoder_path) or receipt["pair_manifest_sha256"] != file_hash(pair_manifest_path):
        raise ValueError("Encoder provenance mismatch")
    selections, counts, inputs, quality, prepared_hashes = {}, {}, {}, {}, {}
    for partition in config["partitions"]:
        rows, counts[partition] = select_events(manifest, partition)
        selections[partition] = rows
        selected_ids = {w["window_id"] for w in rows}
        records = {}
        for game in sorted({w["game_id"] for w in rows}):
            path = manifest_path.parent / f"{game}.jsonl.gz"
            prepared_hashes[str(path.relative_to(root))] = file_hash(path)
            with gzip.open(path, "rt") as stream:
                for line in stream:
                    record = json.loads(line)
                    if record["window_id"] in selected_ids:
                        if record["window_id"] in records:
                            raise ValueError("Duplicate event record")
                        records[record["window_id"]] = record
        if set(records) != selected_ids:
            raise ValueError("Missing selected event records")
        arrays, detections = [], []
        for w in rows:
            r = records[w["window_id"]]
            full = torch.tensor(r["xy"], dtype=torch.float32)
            if full.shape != (51, 11, 2) or not torch.isfinite(full).all() or not (full[:, :10, 0] < 0).all():
                raise ValueError("Prepared window violates completeness/halfcourt")
            if len(set(r["player_ids"])) != 10:
                raise ValueError("Expected ten stable player IDs")
            arrays.append(full[config["input_offsets"]])
            detections.append(torch.tensor(r["detected"], dtype=torch.bool)[config["input_offsets"]])
        inputs[partition] = torch.stack(arrays)
        flags = torch.stack(detections)
        quality[partition] = {"finite_complete_inputs": True,
                              "player_detected_fraction": flags[:, :, :10].float().mean().item(),
                              "ball_detected_fraction": flags[:, :, 10].float().mean().item()}
    train_games = {w["game_id"] for w in selections["Training"]}
    val_games = {w["game_id"] for w in selections["Validation"]}
    if train_games & val_games:
        raise ValueError("Shared games")
    output.mkdir(parents=True)
    saved.mkdir(parents=True)
    labels = {p: torch.tensor([config["classes"].index(w["kind"]) for w in rows])
              for p, rows in selections.items()}
    encoder = load_frozen_encoder(encoder_path)
    features = {"trained": {p: embed(encoder, x) for p, x in inputs.items()},
                "geometry": {p: geometry_features(x) for p, x in inputs.items()}}
    for seed in config["random_encoder_seeds"]:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            random_encoder = FrozenMovementEncoder(MovementModel(horizon=10, **receipt["config"]["model"]))
        features[f"random_{seed}"] = {p: embed(random_encoder, x) for p, x in inputs.items()}
    results, states = {}, {}
    variants = [(name, name, None) for name in features]
    variants += [(f"shuffled_{seed}", "trained", seed) for seed in config["shuffled_label_seeds"]]
    for name, feature_name, shuffle_seed in variants:
        y = labels["Training"]
        if shuffle_seed is not None:
            y = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(shuffle_seed))]
        train_pred, val_pred, state, history = fit_probe(features[feature_name]["Training"], y,
                                                       features[feature_name]["Validation"], config["linear_probe"])
        states[name] = state
        results[name] = {"feature_dimension": state["mean"].numel(),
                         "training_against_fit_labels": score(y, train_pred),
                         "validation": score(labels["Validation"], val_pred),
                         "by_game": {}, "training_history": history}
        for game in sorted(val_games):
            mask = torch.tensor([w["game_id"] == game for w in selections["Validation"]])
            results[name]["by_game"][game] = score(labels["Validation"][mask], val_pred[mask])
        print(name, json.dumps(results[name]["validation"]), flush=True)
    majority = labels["Training"].bincount().argmax()
    results["majority"] = {"validation": score(labels["Validation"], torch.full_like(labels["Validation"], majority))}
    # Standardized feature distances; all reference windows come from Training.
    nearest = {}
    for name in ["trained", "random_42", "geometry"]:
        tr, va, _, _ = standardize(features[name]["Training"], features[name]["Validation"])
        distance = torch.cdist(va, tr)
        top = distance.topk(config["nearest_neighbors"], largest=False)
        neighbor_labels = labels["Training"][top.indices]
        match = (neighbor_labels == labels["Validation"][:, None]).float().mean(1)
        nearest[name] = {"distance": "Euclidean distance after per-feature Training-only standardization",
                         "same_label_fraction_at_3": match.mean().item(),
                         "class_balanced_same_label_fraction_at_3": torch.stack([match[labels["Validation"] == c].mean() for c in (0, 1)]).mean().item(),
                         "neighbors": top.indices.tolist(), "distances": top.values.tolist()}
    report = {"config": config, "classes": config["classes"], "counts": counts, "quality": quality,
              "testing_evaluated": False, "encoder_weights_updated": False,
              "source_encoder_sha256": file_hash(encoder_path), "selected_encoder_epoch": receipt["selected_epoch"],
              "config_sha256": file_hash(config_path), "code_sha256": file_hash(Path(__file__)),
              "prepared_manifest_sha256": file_hash(manifest_path), "prepared_files_sha256": prepared_hashes,
              "all_supervised_event_ids": {p: [w["event_id"] for w in rows] for p, rows in selections.items()},
              "selections": selections, "results": results, "nearest_neighbors": nearest,
              "shared_partition_games": 0, "torch_version": str(torch.__version__)}
    torch.save({"config": config, "probes": states, "features": features,
                "labels": labels, "inputs": inputs, "selections": selections}, saved / "probe_bundle.pt")
    (saved / "implementation.py").write_text(Path(__file__).read_text())
    report["probe_bundle_sha256"] = file_hash(saved / "probe_bundle.pt")
    plot_inspection(output, inputs, selections, nearest, labels)
    report["inspection_examples"] = json.loads((output / "inspection_examples.json").read_text())
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def plot_inspection(output, inputs, selections, nearest, labels):
    import os
    import tempfile
    os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="basketball-probe-mpl-"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    examples = []
    # One median-in-time query per available Validation game/class, selected without scores.
    for game in sorted({w["game_id"] for w in selections["Validation"]}):
        for c, kind in enumerate(("picks", "handoffs")):
            candidates = [i for i, w in enumerate(selections["Validation"]) if w["game_id"] == game and labels["Validation"][i] == c]
            i = candidates[len(candidates) // 2]
            fig, axes = plt.subplots(2, 4, figsize=(17, 8), layout="constrained")
            entry = {"query": selections["Validation"][i], "methods": {}, "plot": f"{game}_{kind}.png"}
            for row, name in enumerate(("trained", "random_42")):
                neighbor_ids = nearest[name]["neighbors"][i]
                entry["methods"][name] = [selections["Training"][j] for j in neighbor_ids]
                samples = [(inputs["Validation"][i], selections["Validation"][i], "Validation query")]
                samples += [(inputs["Training"][j], selections["Training"][j], f"Training neighbor {k+1}") for k, j in enumerate(neighbor_ids)]
                for col, (x, w, title) in enumerate(samples):
                    ax = axes[row, col]
                    for o in range(11):
                        color = "#2563eb" if o < 5 else "#dc2626" if o < 10 else "#111827"
                        ax.plot(x[:, o, 0], x[:, o, 1], "-", color=color, alpha=.65 if o < 10 else 1, linewidth=1.4 if o < 10 else 2.3)
                        ax.scatter(x[0, o, 0], x[0, o, 1], facecolors="none", edgecolors=color, s=22)
                        ax.scatter(x[-1, o, 0], x[-1, o, 1], color=color, marker="x", s=26)
                    ax.set(xlim=(-48, 2), ylim=(-27, 27), xlabel="x (feet)", ylabel="y (feet)",
                           title=f"{name}: {title}\n{w['kind']} · game {w['game_id']} · frame {w['start_frame']+25}")
                    ax.axvline(0, color="gray", linestyle=":")
                    ax.set_aspect("equal")
                    ax.grid(alpha=.15)
            fig.suptitle("Embedding inspection: blue attackers · red defenders · black ball · circle start · × end\nAll paths show 10 observed positions (1.08 s); label similarity is not proof of the same tactic execution.")
            fig.savefig(output / entry["plot"], dpi=130)
            plt.close(fig)
            examples.append(entry)
    (output / "inspection_examples.json").write_text(json.dumps(examples, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-probe-training", action="store_true")
    args = parser.parse_args()
    run_probe(Path(__file__).resolve().parents[2], args.allow_probe_training)
