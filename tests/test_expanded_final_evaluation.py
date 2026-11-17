import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.evaluation import expanded_final_evaluation as expanded
from src.evaluation.embedding_probe import score


def fixture_panel():
    panel = {'primary': [], 'secondary': []}
    for part, counts in (('primary', (155, 23)), ('secondary', (65, 18))):
        for kind, count in zip(('picks', 'handoffs'), counts):
            for unused in range(count):
                index = sum(len(rows) for rows in panel.values())
                panel[part].append({'window_id': index, 'kind': kind, 'partition': 'Testing',
                                    'game_id': str(index % 2), 'period': 1,
                                    'possession_id': str(index % 2), 'start_frame': index * 100,
                                    'end_frame': index * 100 + 50, 'combined': False,
                                    'other_target_center_in_window': False})
    return panel


def fixture_bundle(rows, constant=None):
    labels = torch.tensor([('picks', 'handoffs').index(row['kind']) for row in rows])
    predictions = labels.clone() if constant is None else torch.full_like(labels, constant)
    return {'rows': rows, 'labels': labels, 'predictions': predictions,
            'logits': torch.nn.functional.one_hot(predictions, num_classes=2).float()}


class ExpandedEvaluationTests(unittest.TestCase):
    def test_default_writes_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(expanded, 'prepare', side_effect=AssertionError('must not prepare')):
                self.assertEqual(expanded.run(Path(directory))['status'], 'describe_only_no_writes')
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_all_fixed_conditions_and_seeds(self):
        specs = expanded.registry(Path('/project'))
        self.assertEqual(len(specs), 48)
        self.assertEqual(len({row['key'] for row in specs}), 48)
        self.assertEqual(sum(row['secondary_tensor'] is not None for row in specs), 18)
        self.assertEqual(sum(row['mode'] == 'frozen' for row in specs), 12)

    def test_frozen_cache_keeps_correct_and_mismatched_separate(self):
        context = expanded.Inference.__new__(expanded.Inference)
        context.frozen = {'aligned_qwen': {'identity': 'correct'}, 'b2_qwen': {'identity': 'mismatched'}}
        for method, expected in (('aligned_qwen', 'correct'), ('b2_qwen', 'mismatched')):
            pair = context.feature_pair({'mode': 'frozen', 'method': method}, {})
            self.assertEqual(pair['identity'], expected)

    def test_historical_checkpoint_hash_spellings(self):
        for key in ('best_checkpoint_sha256', 'best_sha256'):
            self.assertEqual(expanded.checkpoint_hash({key: 'a' * 64}), 'a' * 64)
        with self.assertRaises(ValueError):
            expanded.checkpoint_hash({})

    def test_expanded_supports(self):
        panel = fixture_panel()
        self.assertEqual(len(expanded.validate_panel(panel)), 261)
        bundle = expanded.combine(*(fixture_bundle(panel[name]) for name in ('primary', 'secondary')), panel)
        metric = expanded.measure(bundle['labels'], bundle['predictions'], bundle['rows'])
        self.assertEqual(metric['confusion_matrix'], [[220, 0], [0, 41]])
        self.assertEqual(metric['macro_f1'], 1.)

    def test_duplicate_rejected(self):
        panel = fixture_panel()
        panel['secondary'][0]['window_id'] = panel['primary'][0]['window_id']
        with self.assertRaises(ValueError):
            expanded.validate_panel(panel)

    def test_overlapping_windows_rejected(self):
        panel = fixture_panel()
        panel['secondary'][0].update(game_id=panel['primary'][0]['game_id'], start_frame=0, end_frame=50)
        with self.assertRaises(ValueError):
            expanded.validate_panel(panel)

    def test_wrong_partition_rejected(self):
        panel = fixture_panel()
        panel['secondary'][0]['partition'] = 'Training'
        with self.assertRaises(ValueError):
            expanded.validate_panel(panel)

    def test_labels_cannot_change(self):
        panel = fixture_panel()
        bundle = fixture_bundle(panel['primary'])
        bundle['labels'][0] = 1
        with self.assertRaises(ValueError):
            expanded.validate_bundle(bundle, panel['primary'])

    def test_exact_replay_not_relaxed(self):
        rows = fixture_panel()['primary']
        historical, current = fixture_bundle(rows), fixture_bundle(rows)
        self.assertTrue(expanded.replay_exact(current, historical)['exact_predictions'])
        current['predictions'][0] = 1
        with self.assertRaises(ValueError):
            expanded.replay_exact(current, historical)

    def test_metrics_recomputed_not_average_of_f1(self):
        panel = fixture_panel()
        primary = fixture_bundle(panel['primary'], 0)
        secondary = fixture_bundle(panel['secondary'], 1)
        bundle = expanded.combine(primary, secondary, panel)
        metric = expanded.measure(bundle['labels'], bundle['predictions'], bundle['rows'])
        reference = score(bundle['labels'], bundle['predictions'])
        for key in ('accuracy', 'balanced_accuracy', 'macro_f1'):
            self.assertAlmostEqual(metric[key], reference[key], places=14)
        average = sum(expanded.measure(part['labels'], part['predictions'], part['rows'])['macro_f1']
                      for part in (primary, secondary)) / 2
        self.assertNotAlmostEqual(metric['macro_f1'], average, places=5)


if __name__ == '__main__':
    unittest.main()
