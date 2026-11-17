"""Verify local generation, embedding equivalence and connector gradients; no training."""
import argparse
import importlib.metadata
import hashlib
import json
from pathlib import Path
import platform
import time

import torch

from src.data.movement_pairs import file_hash, load_pair
from src.models.frozen_encoder import load_frozen_encoder
from src.models.language import (MovementProjector, assemble_movement_prompt, chat_ids,
                                 download_language, generate_preview, load_frozen_language)


def verify_language_setup(root, device="mps"):
    root = Path(root)
    started = time.perf_counter()
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("GPU access is required for this check; run on the host outside the sandbox")
    print("Loading the pinned local model, no network access...", flush=True)
    tokenizer, model, config = load_frozen_language(root, device)
    load_seconds = time.perf_counter() - started
    versions_before = [p._version for p in model.parameters()]
    print("Checking generation through inputs_embeds...", flush=True)
    generation_started = time.perf_counter()
    preview = generate_preview(tokenizer, model, "Explain in one short sentence what a trajectory is.", 32)
    text_checks = []
    for question, expected in [
        ("What is 2 + 2? Answer with only the number.", "4"),
        ("What is two plus two?", "four"),
        ("What is the capital of France?", "paris"),
        ("Reply with exactly the word ready.", "ready")]:
        result = generate_preview(tokenizer, model, question, 24)
        result["simple_expected_substring"] = expected
        result["simple_text_check_passed"] = expected in result["answer"].lower()
        text_checks.append(result)
    generation_seconds = time.perf_counter() - generation_started
    if not preview["answer"] or any(not r["answer"] for r in text_checks):
        raise AssertionError("Empty text generation")
    ids = chat_ids(tokenizer, "Reply briefly: what does a basketball player track record?", model.device)
    with torch.no_grad():
        embeddings = model.get_input_embeddings()(ids)
        mask = torch.ones_like(ids)
        from_ids = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        from_embeddings = model(inputs_embeds=embeddings, attention_mask=mask, use_cache=False).logits
        delta = (from_ids - from_embeddings).abs().max().item()
        torch.testing.assert_close(from_ids, from_embeddings, atol=1e-4, rtol=1e-4)
    del embeddings, from_ids, from_embeddings
    print("Checking eleven-object projector gradients on one Training history...", flush=True)
    receipt = json.loads((root / "outputs/training/frozen_encoder_manifest.json").read_text())
    encoder_path = root / receipt["artifact_path"]
    if file_hash(encoder_path) != receipt["artifact_sha256"]:
        raise ValueError("Movement encoder checksum changed")
    manifest_path = root / "data/processed/nets_movement_v1/manifest.json"
    if file_hash(manifest_path) != receipt["pair_manifest_sha256"]:
        raise ValueError("Movement manifest differs from the encoder's source")
    manifest = json.loads(manifest_path.read_text())
    index = next(s for s in manifest["samples"] if s["partition"] == "Training" and s["horizon"] == 10)
    record = load_pair(root, index)
    # Use CPU for the already-validated movement feature calculation; bridge to MPS.
    encoder = load_frozen_encoder(encoder_path)
    x = torch.tensor(record["input_xy"], dtype=torch.float32).unsqueeze(0)
    features = encoder(x)["context"].to(device)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        projector = MovementProjector(model.config.hidden_size, **config["projector"])
    projector.to(device)
    projector_before = {k: v.detach().clone() for k, v in projector.state_dict().items()}
    projected = projector(features)
    projected.retain_grad()
    ball_distance = (x[0, :, 0] - x[0, :, 10]).norm(dim=-1)
    change = "increased" if ball_distance[-1] > ball_distance[0] else "decreased" if ball_distance[-1] < ball_distance[0] else "stayed unchanged"
    target_answer = f"The distance {change} from {ball_distance[0].item():.2f} feet to {ball_distance[-1].item():.2f} feet."
    batch = assemble_movement_prompt(
        tokenizer, model, projected,
        "How did the planar distance between A1 and the ball change from the first to last observation?",
        target_answer)
    prefix_length, answer_tokens = batch.pop("prefix_length"), batch.pop("answer_tokens")
    object_positions = batch.pop("object_vector_positions")
    if not (batch["labels"][:, :prefix_length] == -100).all():
        raise AssertionError("Prefix positions must not contribute target loss")
    if not (batch["labels"][:, prefix_length:] >= 0).all():
        raise AssertionError("Answer tokens must be supervised")
    gradient_started = time.perf_counter()
    # The LLM is frozen, but this forward MUST NOT be inside no_grad/inference_mode.
    loss = model(**batch, use_cache=False).loss
    if not torch.isfinite(loss):
        raise AssertionError("Nonfinite language loss")
    loss.backward()
    if device == "mps":
        torch.mps.synchronize()
    gradient_seconds = time.perf_counter() - gradient_started
    gradients = {name: {"finite": bool(torch.isfinite(p.grad).all().item()),
                        "norm": p.grad.norm().item()} for name, p in projector.named_parameters()
                 if p.grad is not None}
    if len(gradients) != len(list(projector.parameters())) or not all(v["finite"] and v["norm"] > 0 for v in gradients.values()):
        raise AssertionError("Every projector parameter must receive finite, nonzero gradients")
    slot_norms = projected.grad.norm(dim=-1)[0].tolist()
    if not all(n > 0 for n in slot_norms):
        raise AssertionError("All eleven movement vectors must participate in the gradient path")
    if any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise AssertionError("LLM parameters must stay frozen and gradient-free")
    if any(p.requires_grad or p.grad is not None for p in encoder.parameters()):
        raise AssertionError("Movement encoder must stay frozen")
    if versions_before != [p._version for p in model.parameters()]:
        raise AssertionError("LLM parameter versions changed")
    for key, value in projector.state_dict().items():
        torch.testing.assert_close(value, projector_before[key], rtol=0, atol=0)
    if file_hash(encoder_path) != receipt["artifact_sha256"]:
        raise AssertionError("Movement artifact changed")
    # Local file hashes preserve provenance without committing any model weights.
    snapshot = root / config["local_snapshot"]
    def streamed_hash(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    model_files = {str(p.relative_to(snapshot)): {"bytes": p.stat().st_size, "sha256": streamed_hash(p)}
                   for p in snapshot.iterdir() if p.is_file()}
    report = {
        "model_id": config["model_id"], "revision": config["revision"],
        "local_snapshot": config["local_snapshot"], "license": "Apache-2.0 (official model card)",
        "device": str(model.device), "dtype": str(next(model.parameters()).dtype),
        "attention_implementation": config["attention_implementation"], "thinking_enabled": False,
        "python": platform.python_version(), "macos": platform.mac_ver()[0],
        "packages": {n: importlib.metadata.version(n) for n in
                     ["torch", "transformers", "huggingface_hub", "tokenizers", "safetensors"]},
        "llm_parameters": sum(p.numel() for p in model.parameters()), "llm_input_dimension": model.config.hidden_size,
        "generation": preview, "basic_text_checks": text_checks,
        "text_check_note": "Simple substring sanity checks, not a language-quality benchmark. The digit-form arithmetic prompt failed in setup; retain the actual result. Separate CPU/MPS and ID/embedding diagnostics agreed on that failure, while spelled-out arithmetic and other prompts worked.",
        "input_ids_vs_embeddings_max_logit_difference": delta,
        "source_training_sample": index["sample_id"], "movement_feature_shape": list(features.shape),
        "projected_shape": list(projected.shape), "projector_parameters": sum(p.numel() for p in projector.parameters()),
        "prefix_positions_masked": prefix_length, "supervised_answer_tokens": answer_tokens,
        "object_vector_positions": object_positions, "interface_target_answer": target_answer,
        "interface_check_loss": loss.item(), "projector_gradients": gradients,
        "projected_slot_gradient_norms": dict(zip([f"A{i+1}" for i in range(5)] + [f"D{i+1}" for i in range(5)] + ["Ball"], slot_norms)),
        "llm_all_parameters_frozen": True, "llm_parameter_versions_unchanged": True,
        "movement_encoder_frozen": True, "movement_encoder_sha256_unchanged": receipt["artifact_sha256"],
        "projector_weights_unchanged": True, "optimizer_updates": 0, "testing_evaluated": False,
        "alignment_trained": False, "core_interface_checks_passed": True,
        "projector_status": "Random disposable interface-check weights; discarded, not a learned connector",
        "timing_seconds": {"load": load_seconds, "text_generation": generation_seconds,
                           "one_forward_backward": gradient_seconds, "whole_check": time.perf_counter() - started},
        "mps_memory_gib_at_check_end": ({"allocated": torch.mps.current_allocated_memory() / 2**30,
                                        "driver": torch.mps.driver_allocated_memory() / 2**30} if device == "mps" else None),
        "model_files": model_files, "config_sha256": file_hash(root / "configs/language_model.json"),
        "source_sha256": {p: file_hash(root / p) for p in ["src/models/language.py", "src/evaluation/language_setup.py"]},
        "interpretation": "Confirms local embedding and gradient interfaces. This loss is from an untrained projector; it is not alignment accuracy or a learning result. Memory figures are an end-of-check snapshot, not peak or a training-batch capacity guarantee."
    }
    destination = root / "outputs/llm/setup_verification.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(destination)
    print(json.dumps({"generation": preview, "projected_shape": report["projected_shape"],
                      "projector_gradients_valid": True, "optimizer_updates": 0,
                      "timing_seconds": report["timing_seconds"], "report": str(destination)}, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--download", action="store_true", help="Explicitly download before checking")
    parser.add_argument("--download-only", action="store_true", help="Explicitly download without loading/checking")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.download or args.download_only:
        download_language(root, allow_download=True)
    if not args.download_only:
        verify_language_setup(root, args.device)
