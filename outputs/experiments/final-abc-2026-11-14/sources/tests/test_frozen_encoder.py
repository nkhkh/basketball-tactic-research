"""Check saved features and that only a future connector can learn."""
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from src.models.movement import MovementModel
from src.models.frozen_encoder import export_frozen_encoder, load_frozen_encoder


class FrozenEncoderTests(unittest.TestCase):
    def test_export_roundtrip_and_connector_training(self):
        torch.set_num_threads(2)
        model = MovementModel().eval()
        positions = torch.randn(2, 10, 11, 2)
        with torch.no_grad():
            expected = model.encode(positions)
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "best.pt", Path(folder) / "encoder.pt"
            torch.save({"epoch": 277, "model_state": model.state_dict(),
                        "pair_manifest_sha256": "synthetic-test",
                        "config": {"horizon": 10, "model": {"lstm_hidden": 64, "model_dim": 96,
                        "attention_heads": 4, "transformer_layers": 2, "dropout": .1}}}, source)
            export_frozen_encoder(source, target, {"selected_epoch": 277})
            bundle = torch.load(target, weights_only=True)
            self.assertNotIn("optimizer_state", bundle)
            self.assertFalse(any(k.startswith("heads.") for k in bundle["encoder_state"]))
            encoder = load_frozen_encoder(target)
            connector = nn.Linear(288, 8)
            parent = nn.ModuleDict({"encoder": encoder, "connector": connector}).train()
            self.assertFalse(encoder.training)
            self.assertTrue(all(not layer.training for layer in encoder.modules()))
            self.assertTrue(all(not p.requires_grad for p in encoder.parameters()))
            actual = parent["encoder"](positions)
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
            before = {k: v.clone() for k, v in encoder.state_dict().items()}
            optimizer = torch.optim.Adam(connector.parameters())
            parent["connector"](actual["pooled"]).square().mean().backward()
            self.assertTrue(all(p.grad is None for p in encoder.parameters()))
            self.assertTrue(all(p.grad is not None for p in connector.parameters()))
            optimizer.step()
            for key, value in encoder.state_dict().items():
                torch.testing.assert_close(value, before[key], rtol=0, atol=0)
            with self.assertRaises(FileExistsError):
                export_frozen_encoder(source, target, {"selected_epoch": 277})


if __name__ == "__main__":
    unittest.main()
