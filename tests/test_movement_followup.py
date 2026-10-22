import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.data.torch_dataset import make_loader
from src.evaluation.movement_diagnostics import metrics_by_role
from src.models.movement import MovementModel
from src.training.continuation import continue_movement
from src.training.movement import run_epoch
from test_movement_model import SyntheticPairs


class FollowupTests(unittest.TestCase):
    def test_role_metrics_use_correct_slots_and_weights(self):
        target = torch.zeros(2, 10, 11, 2)
        prediction = target.clone()
        prediction[:, :, :5, 0] = 1
        prediction[:, :, 5:10, 0] = 2
        prediction[:, :, 10, 0] = 3
        result = metrics_by_role(prediction, target)
        self.assertAlmostEqual(result["attackers"]["velocity_mse"], .5)
        self.assertAlmostEqual(result["defenders"]["velocity_mse"], 2.)
        self.assertAlmostEqual(result["ball"]["velocity_mse"], 4.5)
        self.assertAlmostEqual(result["all"]["velocity_mse"], (5*.5+5*2+4.5)/11)
        self.assertAlmostEqual(result["ball"]["fde_feet"], 3.6, places=5)

    def test_native_resume_preserves_dropout_shuffle_adam_and_scheduler(self):
        config = {"horizon": 10, "seed": 42, "device": "cpu", "batch_size": 2,
                  "learning_rate": 5e-5, "lr_scheduler_patience": 5, "min_delta": .001,
                  "early_stopping_patience": 15, "model": {"lstm_hidden": 8, "model_dim": 12,
                  "attention_heads": 2, "transformer_layers": 1, "dropout": .1}}

        def dataset(root, partition, horizon):
            result = SyntheticPairs(partition)
            result.manifest = {"assignments": {}}
            return result

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_dir = root / "source"
            source_dir.mkdir()
            torch.manual_seed(42)
            model = MovementModel(horizon=10, **config["model"])
            optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
            loss = run_epoch(model, make_loader(dataset(None, "Validation", 10), 2))
            (source_dir / "history.json").write_text(json.dumps([{"epoch": 1, "validation_velocity_mse": loss}]))
            torch.save({"config": config, "epoch": 1, "torch_threads": 1,
                        "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                        "pair_manifest_sha256": "fixture", "assignments": {},
                        "validation_velocity_mse": loss}, source_dir / "best.pt")
            with patch("src.training.continuation.file_hash", return_value="fixture"), \
                 patch("src.training.continuation.MovementDataset", side_effect=dataset):
                with self.assertRaisesRegex(ValueError, "Legacy"):
                    continue_movement(root, source_dir / "best.pt", "refused", max_epoch=2,
                                      allow_weight_updates=True)
                whole = continue_movement(root, source_dir / "best.pt", "whole", max_epoch=3,
                                          allow_weight_updates=True, allow_legacy_restart=True)
                part = continue_movement(root, source_dir / "best.pt", "part", max_epoch=2,
                                         allow_weight_updates=True, allow_legacy_restart=True)
                resumed = continue_movement(root, part / "last.pt", "resumed", max_epoch=3,
                                            allow_weight_updates=True)
            expected = torch.load(whole / "last.pt", weights_only=True)
            actual = torch.load(resumed / "last.pt", weights_only=True)
            for name in expected["model_state"]:
                torch.testing.assert_close(actual["model_state"][name], expected["model_state"][name], rtol=0, atol=0)
            for name in ("torch_rng", "training_loader_rng", "validation_loader_rng"):
                self.assertTrue(torch.equal(actual["resume_state"][name], expected["resume_state"][name]))
            self.assertEqual(actual["resume_state"]["scheduler"], expected["resume_state"]["scheduler"])
            result = json.loads((resumed / "results.json").read_text())
            self.assertEqual(result["resume_mode"], "exact_epoch_boundary")
            self.assertFalse(result["testing_evaluated"])


if __name__ == "__main__":
    unittest.main()
