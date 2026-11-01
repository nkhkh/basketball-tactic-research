"""Save and load movement features without the forecasting training machinery."""
import json
from pathlib import Path

import torch
from torch import nn

from src.data.movement_pairs import file_hash
from src.models.movement import MovementModel


class FrozenMovementEncoder(nn.Module):
    """Same encode computation as MovementModel, with fixed weights and dropout off."""

    def __init__(self, model):
        super().__init__()
        self.lstm = model.lstm
        self.role_projection = model.role_projection
        self.transformer = model.transformer
        self.register_buffer("role_one_hot", model.role_one_hot)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        # A later connector's .train() must not turn encoder dropout back on.
        return super().train(False)

    @torch.no_grad()
    def forward(self, positions):
        return MovementModel.encode(self, positions)


def load_frozen_encoder(path, device="cpu"):
    """Reapply freezing at load time; a .pt file alone does not freeze parameters."""
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle["format"] != "frozen_movement_encoder_v1":
        raise ValueError("Unsupported encoder format")
    config = bundle["metadata"]["config"]
    # Construction initializes unused heads temporarily; preserve caller RNG state.
    with torch.random.fork_rng(devices=[]):
        encoder = FrozenMovementEncoder(MovementModel(horizon=config["horizon"], **config["model"]))
    encoder.load_state_dict(bundle["encoder_state"], strict=True)
    return encoder.to(device)


def export_frozen_encoder(source, destination, metadata):
    """Create a new, encoder-only bundle; never overwrite a previous artifact."""
    source, destination = Path(source), Path(destination)
    if destination.exists() or destination.with_suffix(".json").exists():
        raise FileExistsError(destination)
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != metadata["selected_epoch"]:
        raise ValueError("Selected epoch does not match source checkpoint")
    with torch.random.fork_rng(devices=[]):
        model = MovementModel(horizon=checkpoint["config"]["horizon"], **checkpoint["config"]["model"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    encoder = FrozenMovementEncoder(model)
    details = {**metadata, "config": checkpoint["config"],
               "source_checkpoint_sha256": file_hash(source),
               "pair_manifest_sha256": checkpoint["pair_manifest_sha256"],
               "encoder_code_sha256": file_hash(Path(__file__)),
               "movement_code_sha256": file_hash(Path(__file__).with_name("movement.py")),
               "torch_version": str(torch.__version__),
               "parameter_count": sum(p.numel() for p in encoder.parameters()),
               "output_shapes": {"individual": ["batch", 11, 64],
                                 "context": ["batch", 11, 96], "pooled": ["batch", 288]}}
    # Shape descriptions follow the configured dimensions, rather than assuming defaults.
    details["output_shapes"]["individual"][-1] = checkpoint["config"]["model"]["lstm_hidden"]
    details["output_shapes"]["context"][-1] = checkpoint["config"]["model"]["model_dim"]
    details["output_shapes"]["pooled"][-1] = 3 * checkpoint["config"]["model"]["model_dim"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "frozen_movement_encoder_v1", "metadata": details,
                "encoder_state": encoder.state_dict()}, destination)
    receipt = {**details, "artifact_sha256": file_hash(destination)}
    destination.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
