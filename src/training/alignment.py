"""Explicit projector-only pilot with fixed epochs and no Testing access."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import time

import torch
from transformers import GenerationConfig

from src.data.alignment_text import pilot_questions
from src.data.movement_pairs import file_hash
from src.models.frozen_encoder import load_frozen_encoder
from src.models.language import MovementProjector, assemble_movement_prompt, load_frozen_language


def selected_windows(manifest, partition, per_game):
    if partition not in ("Training", "Validation"):
        raise ValueError("Pilot never reads Testing")
    selected = []
    for game in sorted(g for g, p in manifest["assignments"].items() if p == partition):
        rows = sorted([s for s in manifest["samples"] if s["game_id"] == game and s["horizon"] == 10], key=lambda s: s["start_frame"])
        indices = [round((k+1) * (len(rows)-1) / (per_game+1)) for k in range(per_game)]
        if len(set(indices)) != per_game:
            raise ValueError("Insufficient distinct windows")
        selected.extend(rows[i] for i in indices)
    return selected


def run_alignment_pilot(root, allow_weight_updates=False):
    if not allow_weight_updates:
        raise ValueError("Training requires explicit allow_weight_updates=True")
    root = Path(root)
    config_path = root / "configs/alignment_pilot.json"
    config = json.loads(config_path.read_text())
    saved = root / "outputs/checkpoints/alignment" / config["run_name"]
    output = root / "outputs/alignment" / config["run_name"]
    if saved.exists() or output.exists():
        raise FileExistsError("Keep prior runs; select a new run name")
    if config["device"] != "mps" or not torch.backends.mps.is_available():
        raise RuntimeError("This pilot requires host Apple GPU access")
    torch.manual_seed(config["seed"])
    started = time.perf_counter()
    manifest_path = root / "data/processed/nets_movement_v1/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    receipt = json.loads((root / "outputs/training/frozen_encoder_manifest.json").read_text())
    encoder_path = root / receipt["artifact_path"]
    if file_hash(manifest_path) != receipt["pair_manifest_sha256"] or file_hash(encoder_path) != receipt["artifact_sha256"]:
        raise ValueError("Movement encoder/data provenance changed")
    encoder = load_frozen_encoder(encoder_path)
    scenes, records = {}, {}
    for partition, per_game in [("Training", config["training_windows_per_game"]), ("Validation", config["validation_windows_per_game"])]:
        selected = selected_windows(manifest, partition, per_game)
        ids = {s["sample_id"] for s in selected}
        loaded = {}
        for game in sorted({s["game_id"] for s in selected}):
            with gzip.open(manifest_path.parent / f"{game}.h10.jsonl.gz", "rt") as stream:
                for line in stream:
                    r = json.loads(line)
                    if r["sample_id"] in ids:
                        loaded[r["sample_id"]] = r["input_xy"]
        if set(loaded) != ids:
            raise ValueError("Missing source histories")
        xy = torch.tensor([loaded[s["sample_id"]] for s in selected], dtype=torch.float32)
        features = encoder(xy)["context"].to(config["device"])
        scenes[partition] = {"indices": selected, "features": features, "xy": xy}
        records[partition] = []
        for i, s in enumerate(selected):
            for qa in pilot_questions(loaded[s["sample_id"]], i, config["endpoint_tolerance_feet"], config["axis_dominance_ratio"]):
                records[partition].append({**qa, "scene_index": i, "sample_id": s["sample_id"], "game_id": s["game_id"]})
    if {s["game_id"] for s in scenes["Training"]["indices"]} & {s["game_id"] for s in scenes["Validation"]["indices"]}:
        raise ValueError("Partition games overlap")
    print("Loading frozen Qwen; Training/Validation QA counts:", {p: len(r) for p,r in records.items()}, flush=True)
    tokenizer, llm, llm_config = load_frozen_language(root, config["device"])
    llm_versions = [p._version for p in llm.parameters()]
    projector = MovementProjector(llm.config.hidden_size, **llm_config["projector"]).to(config["device"])
    initial = {k: v.detach().cpu().clone() for k,v in projector.state_dict().items()}
    saved.mkdir(parents=True)
    output.mkdir(parents=True)
    torch.save({"projector_state": initial, "config": config}, saved / "initial.pt")

    def feature_for(partition, row, control):
        i = row["scene_index"]
        f = scenes[partition]["features"]
        if control == "swapped":
            i = (i+1) % len(f)  # fixed derangement of distinct histories, questions unchanged
        result = f[i:i+1]
        return torch.zeros_like(result) if control == "zero" else result

    def batch_for(partition, row, control="matched"):
        projected = projector(feature_for(partition, row, control))
        return assemble_movement_prompt(tokenizer, llm, projected, row["question"], row["target"])

    def forward_loss(batch):
        return llm(inputs_embeds=batch["inputs_embeds"], attention_mask=batch["attention_mask"],
                   labels=batch["labels"], use_cache=False).loss

    @torch.no_grad()
    def evaluate(partition, control="matched"):
        projector.eval()
        nll, count = 0., 0
        for row in records[partition]:
            batch = batch_for(partition, row, control)
            loss = forward_loss(batch)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite evaluation loss")
            nll += loss.item() * batch["answer_tokens"]
            count += batch["answer_tokens"]
        return {"answer_token_nll": nll/count, "answer_tokens": count, "qa_records": len(records[partition])}

    @torch.no_grad()
    def generations():
        projector.eval()
        examples = []
        for partition in ("Training", "Validation"):
            for row in records[partition][:3]:
                batch = batch_for(partition, row)
                prefix = batch["inputs_embeds"][:, :batch["prefix_length"]]
                generated = llm.generate(inputs_embeds=prefix, attention_mask=torch.ones(prefix.shape[:2], dtype=torch.long, device=prefix.device),
                    do_sample=False, use_model_defaults=False,
                    generation_config=GenerationConfig(max_new_tokens=config["generation_max_new_tokens"], do_sample=False,
                        eos_token_id=llm.generation_config.eos_token_id, pad_token_id=tokenizer.pad_token_id, use_cache=True))
                text = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
                examples.append({**row, "partition": partition, "generated": text,
                                 "strict_text_match": text.lower().strip().rstrip(".") == row["target"].lower().strip().rstrip(".")})
        return examples

    print("Measuring random projector baseline...", flush=True)
    baseline = {"Training": evaluate("Training"), "Validation": evaluate("Validation"),
                "Validation_swapped": evaluate("Validation", "swapped"), "Validation_zero": evaluate("Validation", "zero")}
    before_examples = generations()
    optimizer = torch.optim.AdamW(projector.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"], foreach=False)
    shuffle = torch.Generator().manual_seed(config["seed"])
    history, updates, first_gradient = [], 0, None
    for epoch in range(1, config["epochs"]+1):
        projector.train()
        for i in torch.randperm(len(records["Training"]), generator=shuffle).tolist():
            optimizer.zero_grad(set_to_none=True)
            loss = forward_loss(batch_for("Training", records["Training"][i]))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite Training loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(projector.parameters(), config["gradient_clip"], foreach=False)
            if not torch.isfinite(norm) or norm <= 0:
                raise RuntimeError("Invalid projector gradients")
            if first_gradient is None:
                first_gradient = norm.item()
            optimizer.step()
            updates += 1
        row = {"epoch": epoch, "optimizer_updates": updates,
               "Training": evaluate("Training"), "Validation": evaluate("Validation")}
        history.append(row)
        (output / "progress.json").write_text(json.dumps(row, indent=2)+"\n")
        print(json.dumps(row), flush=True)
    final = {"Training": evaluate("Training"), "Validation": evaluate("Validation"),
             "Validation_swapped": evaluate("Validation", "swapped"), "Validation_zero": evaluate("Validation", "zero")}
    after_examples = generations()
    changes = {k: (v.detach().cpu()-initial[k]).norm().item() for k,v in projector.state_dict().items()}
    if not all(d > 0 for d in changes.values()):
        raise AssertionError("All projector tensors should have changed")
    if llm_versions != [p._version for p in llm.parameters()] or any(p.grad is not None or p.requires_grad for p in llm.parameters()):
        raise AssertionError("Frozen LLM changed")
    if file_hash(encoder_path) != receipt["artifact_sha256"] or any(p.grad is not None or p.requires_grad for p in encoder.parameters()):
        raise AssertionError("Frozen movement encoder changed")
    torch.save({"projector_state": projector.state_dict(), "optimizer_state": optimizer.state_dict(),
                "config": config, "epoch": config["epochs"], "optimizer_updates": updates,
                "llm_revision": llm_config["revision"], "encoder_sha256": receipt["artifact_sha256"]}, saved / "last.pt")
    torch.save(scenes, saved / "scenes.pt")
    report = {"config": config, "llm_config": llm_config, "device": str(llm.device),
        "baseline": baseline, "final": final, "history": history,
        "before_examples": before_examples, "after_examples": after_examples,
        "qa_records": records, "windows": {p:s["indices"] for p,s in scenes.items()},
        "counts": {p: {"windows": len(scenes[p]["indices"]), "qa_records": len(r),
            "facts": dict(Counter(f"{x['kind']}: {x['fact']}" for x in r))} for p,r in records.items()},
        "optimizer_updates": updates, "first_projector_gradient_norm": first_gradient,
        "projector_parameter_change_l2": changes, "backbones_frozen_and_unchanged": True,
        "testing_evaluated": False, "tactic_labels_used": 0,
        "duration_seconds": time.perf_counter()-started,
        "checkpoint": str((saved/"last.pt").relative_to(root)), "checkpoint_sha256": file_hash(saved/"last.pt"),
        "manifest_sha256": file_hash(manifest_path), "encoder_sha256": receipt["artifact_sha256"],
        "source_sha256": {p:file_hash(root/p) for p in ["src/training/alignment.py","src/data/alignment_text.py","src/models/language.py","configs/alignment_pilot.json"]},
        "limits": "Tiny fixed-epoch optimization pilot using draft wording, not final alignment or tactic recognition. Loss is teacher-forced answer-token NLL including EOS. Zero/swapped controls test scene dependence; low loss alone can reflect answer templates. Six generation examples are fixed first-scene illustrations, not representative accuracy. No Testing or tactic labels used."}
    (output/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Pilot complete:", json.dumps({"baseline":baseline,"final":final,"updates":updates,"seconds":report["duration_seconds"]}),flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    run_alignment_pilot(Path(__file__).resolve().parents[2], allow_weight_updates=args.train)
