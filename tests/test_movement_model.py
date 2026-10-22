"""Model wiring checks on synthetic data; no research training runs."""
import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import Dataset

from src.data.torch_dataset import make_loader
from src.models.movement import MovementModel
from src.training.movement import evaluate_movement, run_epoch, train_movement


class SyntheticPairs(Dataset):
    def __init__(self, partition):
        self.partition = partition
        generator = torch.Generator().manual_seed(7)
        self.x = torch.randn(3, 10, 11, 2, generator=generator)
        self.y = torch.randn(3, 10, 11, 2, generator=generator)

    def __len__(self):
        return 3

    def __getitem__(self, index):
        return {"input": self.x[index], "target": self.y[index], "sample_id": str(index)}


class MovementModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x = torch.randn(2, 10, 11, 2)

    def test_shapes_all_horizons_and_gradient_flow(self):
        for horizon in (10, 20, 40):
            model = MovementModel(horizon=horizon)
            output = model(self.x)
            self.assertEqual(output.shape, (2, horizon, 11, 2))
            output.square().mean().backward()
            for component in (model.lstm, model.role_projection, model.transformer, *model.heads):
                gradients = [p.grad for p in component.parameters()]
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
                self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0)

    def test_within_role_permutations_preserve_predictions_and_pool(self):
        model = MovementModel().eval()
        permutation = [3, 0, 4, 1, 2, 7, 9, 5, 8, 6, 10]
        with torch.no_grad():
            original = model(self.x)
            shuffled = model(self.x[:, :, permutation])
            torch.testing.assert_close(shuffled, original[:, :, permutation], atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(model.encode(self.x)["pooled"],
                                       model.encode(self.x[:, :, permutation])["pooled"], atol=5e-6, rtol=1e-5)

    def test_validation_has_no_weight_updates_and_test_is_rejected(self):
        model = MovementModel()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        loss = run_epoch(model, make_loader(SyntheticPairs("Validation"), batch_size=2))
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            run_epoch(model, make_loader(SyntheticPairs("Testing")))
        with self.assertRaises(ValueError):
            run_epoch(model, make_loader(SyntheticPairs("Validation")), torch.optim.Adam(model.parameters()))

    def test_synthetic_optimizer_updates_and_training_opt_in(self):
        model = MovementModel()
        before = model.lstm.weight_ih_l0.clone()
        loss = run_epoch(model, make_loader(SyntheticPairs("Training"), batch_size=2),
                         torch.optim.Adam(model.parameters(), lr=5e-5))
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertFalse(torch.equal(before, model.lstm.weight_ih_l0))
        with self.assertRaisesRegex(ValueError, "Training disabled"):
            train_movement("unused", "unused")

    def test_position_metrics_integrate_velocity_and_use_last_history_velocity(self):
        dataset = SyntheticPairs("Validation")
        dataset.x.zero_()
        dataset.x[:, -1, :, 0] = .12
        dataset.y.zero_()
        dataset.y[:, :, :, 0] = 1.

        class ZeroVelocity(torch.nn.Module):
            def forward(self, x):
                return torch.zeros(x.shape[0], 10, 11, 2)

        result = evaluate_movement(ZeroVelocity(), make_loader(dataset, batch_size=2))
        self.assertAlmostEqual(result["constant_velocity"]["velocity_mse"], 0., places=6)
        self.assertAlmostEqual(result["constant_velocity"]["fde_feet"], 0., places=6)
        self.assertAlmostEqual(result["model"]["velocity_mse"], .5, places=6)
        self.assertAlmostEqual(result["model"]["ade_feet"], .66, places=6)
        self.assertAlmostEqual(result["model"]["fde_feet"], 1.2, places=6)

    def test_early_stopping_restores_best_before_opening_testing(self):
        # Controlled losses verify selection/order without another research run.
        events = []
        validation_losses = iter([3., 2., 2.5, 2.6])

        class TinyModel(torch.nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))

        def dataset(root, partition, horizon):
            events.append(partition)
            data = SyntheticPairs(partition)
            data.manifest = {"assignments": {}}
            return data

        def epoch(model, loader, optimizer=None, device="cpu"):
            if optimizer is not None:
                with torch.no_grad():
                    model.weight.add_(1)
                events.append("update")
                return 1.
            return next(validation_losses)

        def evaluate(model, loader, device="cpu", **kwargs):
            events.append(("evaluation", model.weight.item(), kwargs.get("allow_testing", False)))
            return {"model": {"velocity_mse": 1., "ade_feet": 1., "fde_feet": 1.}}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "configs").mkdir()
            config = {"epochs": 9, "early_stopping_patience": 2, "min_delta": .001,
                      "lr_scheduler_patience": 0, "run_smoke_step": False,
                      "horizon": 10, "seed": 42, "device": "cpu", "batch_size": 2,
                      "learning_rate": 5e-5, "model": {}}
            (root / "configs/movement_model.json").write_text(json.dumps(config))
            with patch("src.training.movement.MovementDataset", side_effect=dataset), \
                 patch("src.training.movement.make_loader", return_value=[None]), \
                 patch("src.training.movement.MovementModel", TinyModel), \
                 patch("src.training.movement.file_hash", return_value="fixture"), \
                 patch("src.training.movement.run_epoch", side_effect=epoch), \
                 patch("src.training.movement.evaluate_movement", side_effect=evaluate):
                output = train_movement(root, "fixture", allow_weight_updates=True, evaluate_test=True)
            result = json.loads((output / "results.json").read_text())
            self.assertEqual(result["best_epoch"], 2)
            self.assertEqual(result["completed_epochs"], 4)
            self.assertEqual(result["stopping_reason"], "validation_early_stopping")
            self.assertEqual(events.count("update"), 4)
            self.assertEqual(events[-3:], [("evaluation", 2., False), "Testing", ("evaluation", 2., True)])
            history = json.loads((output / "history.json").read_text())
            self.assertLess(history[-1]["learning_rate"], history[0]["learning_rate"])


if __name__ == "__main__":
    unittest.main()
