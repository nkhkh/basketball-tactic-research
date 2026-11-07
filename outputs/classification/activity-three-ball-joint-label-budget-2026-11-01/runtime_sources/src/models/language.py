"""Local frozen language backbone and disposable embedding-interface checks.

Loading never downloads. No function here creates an optimizer or updates weights.
"""
import json
import os
from pathlib import Path

import torch
from torch import nn


class MovementProjector(nn.Module):
    """Apply the same proposed mapping separately to all eleven context vectors."""

    def __init__(self, output_dim, input_dim=96, hidden_dim=512):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(),
                                    nn.Linear(hidden_dim, output_dim))

    def forward(self, features):
        if features.ndim != 3 or features.shape[1:] != (11, self.layers[0].in_features):
            raise ValueError("Expected [batch,11,96] context features")
        return self.layers(features)


def download_language(root, allow_download=False):
    """Explicitly fetch the pinned public snapshot into an ignored local cache."""
    if not allow_download:
        raise ValueError("Model download requires explicit opt-in")
    root = Path(root)
    base = root / "outputs/checkpoints/llm"
    os.environ["HF_HOME"] = str(base / "home")
    os.environ["HF_XET_CACHE"] = str(base / "xet")
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import HfApi, snapshot_download

    path = root / "configs/language_model.json"
    config = json.loads(path.read_text())
    revision = config["revision"] or HfApi().model_info(config["model_id"], token=False).sha
    snapshot = Path(snapshot_download(
        config["model_id"], revision=revision, cache_dir=base / "hub", token=False, max_workers=2,
        allow_patterns=["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                        "vocab.json", "merges.txt", "*.safetensors", "*.safetensors.index.json", "README.md", "LICENSE"]))
    config.update(revision=revision, local_snapshot=str(snapshot.relative_to(root)))
    path.write_text(json.dumps(config, indent=2) + "\n")
    return config


def load_frozen_language(root, device="mps"):
    """Load the pinned, already-downloaded snapshot with gradient-free parameters."""
    root = Path(root)
    os.environ.setdefault("HF_HOME", str(root / "outputs/checkpoints/llm/home"))
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = json.loads((root / "configs/language_model.json").read_text())
    if not config.get("local_snapshot") or not config.get("revision"):
        raise FileNotFoundError("Download the pinned model first; this loader never downloads")
    snapshot = root / config["local_snapshot"]
    if snapshot.name != config["revision"] or not snapshot.is_dir():
        raise ValueError("Local snapshot does not match the pinned revision")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in this process. Run on the host with GPU access, or explicitly choose CPU.")
    if device not in ("mps", "cpu"):
        raise ValueError("This setup has been designed for mps or cpu")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False,
        dtype=getattr(torch, config["dtype"]),
        attn_implementation=config["attention_implementation"])
    model.requires_grad_(False)
    model.eval()
    model.to(device)
    return tokenizer, model, config


def chat_ids(tokenizer, question, device):
    """Keep the official chat format; do not ask for hidden reasoning traces."""
    ids = tokenizer.apply_chat_template(
        [{"role": "system", "content": "Answer the user's question briefly and factually."},
         {"role": "user", "content": question}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_tensors="pt").to(device)
    if ids.shape[1] > 512:
        raise ValueError("Keep this setup preview under 512 prompt tokens")
    return ids


@torch.no_grad()
def generate_preview(tokenizer, model, question, max_new_tokens=32):
    """Text-only preview using the actual inputs_embeds interface, not an API."""
    from transformers import GenerationConfig

    ids = chat_ids(tokenizer, question, model.device)
    embeddings = model.get_input_embeddings()(ids)
    mask = torch.ones_like(ids)
    generated = model.generate(
        inputs_embeds=embeddings, attention_mask=mask,
        use_model_defaults=False, do_sample=False,
        generation_config=GenerationConfig(
            max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
            eos_token_id=model.generation_config.eos_token_id,
            pad_token_id=tokenizer.pad_token_id))
    return {"question": question, "answer": tokenizer.decode(generated[0], skip_special_tokens=True).strip(),
            "input_tokens": ids.shape[1], "input_embedding_shape": list(embeddings.shape),
            "generated_tokens": generated.shape[1], "device": str(model.device),
            "do_sample": False, "use_model_defaults": False}


def assemble_movement_prompt(tokenizer, model, projected, question, answer):
    """Construct one real chat sequence with object vectors; mask all non-answer labels.

    This checks the proposed interface only. Targets here are supplied explicitly;
    this does not generate a training dataset or fit the projector.
    """
    if projected.shape != (1, 11, model.config.hidden_size):
        raise ValueError("Expected one complete eleven-object projected scene")
    names = [f"A{i+1}" for i in range(5)] + [f"D{i+1}" for i in range(5)] + ["Ball"]
    # Unique placeholders are removed, never interpreted as special trained tokens.
    markers = [f"[[MOVEMENT_SLOT_{i}]]" for i in range(11)]
    scene = "\n".join(f"{name}: {marker}" for name, marker in zip(names, markers))
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": "Describe only the observed movement facts requested. A1 through A5 are attackers; D1 through D5 are defenders; Ball denotes the ball. Names identify objects within this window."},
         {"role": "user", "content": scene + "\nQuestion: " + question}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pieces, object_positions, length = [], [], 0
    remainder = prompt
    for i, marker in enumerate(markers):
        before, remainder = remainder.split(marker, 1)
        ids = tokenizer(before, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
        object_positions.append(length + ids.shape[1])
        pieces.extend([model.get_input_embeddings()(ids), projected[:, i:i+1]])
        length += ids.shape[1] + 1
    tail = tokenizer(remainder, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
    pieces.append(model.get_input_embeddings()(tail))
    prefix = torch.cat(pieces, dim=1)
    answer_ids = tokenizer(answer, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
    eos = torch.tensor([[tokenizer.eos_token_id]], device=model.device)
    answer_ids = torch.cat([answer_ids, eos], dim=1)
    combined = torch.cat([prefix, model.get_input_embeddings()(answer_ids)], dim=1)
    labels = torch.full(combined.shape[:2], -100, dtype=torch.long, device=model.device)
    labels[:, prefix.shape[1]:] = answer_ids
    return {"inputs_embeds": combined, "attention_mask": torch.ones_like(labels),
            "labels": labels, "prefix_length": prefix.shape[1], "answer_tokens": answer_ids.shape[1],
            "object_vector_positions": object_positions}
