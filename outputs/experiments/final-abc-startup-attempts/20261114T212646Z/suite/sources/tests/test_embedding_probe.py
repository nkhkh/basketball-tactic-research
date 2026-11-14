"""Checks for leakage controls, class-imbalance metrics and geometric baseline."""
import unittest

import torch

from src.evaluation.embedding_probe import fit_probe, geometry_features, score, select_events, standardize


class EmbeddingProbeTests(unittest.TestCase):
    def test_selection_excludes_ambiguous_events_and_repeated_possessions(self):
        def row(i, kind="picks", possession="p", **kw):
            return {"partition": "Training", "kind": kind, "combined": False,
                    "other_target_center_in_window": False, "game_id": "g", "start_frame": i,
                    "event_id": str(i), "possession_id": possession, **kw}
        manifest = {"windows": [row(4, "handoffs"), row(2), row(1, combined=True),
                                row(6, possession="q", other_target_center_in_window=True),
                                row(7, possession="r", partition="Testing")]}
        selected, counts = select_events(manifest, "Training")
        self.assertEqual([w["event_id"] for w in selected], ["2"])
        self.assertEqual(counts["candidates"], 4)
        with self.assertRaises(ValueError):
            select_events(manifest, "Testing")

    def test_training_only_scaling_and_imbalanced_metrics(self):
        train = torch.tensor([[1., 3.], [3., 3.]])
        val = torch.tensor([[1001., 3.]])
        tr, va, mean, std = standardize(train, val)
        torch.testing.assert_close(mean, torch.tensor([2., 3.]))
        torch.testing.assert_close(tr.mean(0), torch.zeros(2))
        self.assertEqual(va[0, 1], 0)
        metrics = score(torch.tensor([0, 0, 0, 1]), torch.tensor([0, 0, 0, 0]))
        self.assertEqual(metrics["accuracy"], .75)
        self.assertEqual(metrics["balanced_accuracy"], .5)
        self.assertEqual(metrics["recall"][1], 0)

    def test_geometry_does_not_encode_player_slot_identity(self):
        x = torch.randn(3, 10, 11, 2)
        perm = [3, 1, 4, 0, 2, 9, 5, 6, 8, 7, 10]
        original = geometry_features(x)
        self.assertEqual(original.shape, (3, 113))
        torch.testing.assert_close(original, geometry_features(x[:, :, perm]))

    def test_probe_fit_uses_training_only_and_converges_on_separable_features(self):
        train = torch.tensor([[-2.], [-1.], [1.], [2.]])
        y = torch.tensor([0, 0, 1, 1])
        config = {"learning_rate": 1., "max_iterations": 100, "tolerance_grad": 1e-6,
                  "tolerance_change": 1e-9, "line_search": "strong_wolfe", "l2": .01}
        tr_pred, _, state, history = fit_probe(train, y, torch.tensor([[0.]]), config)
        _, _, changed, _ = fit_probe(train, y, torch.tensor([[10000.]]), config)
        torch.testing.assert_close(tr_pred, y)
        for key in state:
            torch.testing.assert_close(state[key], changed[key], atol=0, rtol=0)
        self.assertLess(history[-1]["training_objective"], history[0]["training_objective"])
        self.assertLess(history[-1]["max_abs_gradient"], 1e-4)


if __name__ == "__main__":
    unittest.main()
