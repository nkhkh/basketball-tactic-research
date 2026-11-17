"""CPU-only synthetic unit tests. Never load research models or run experiments."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from src.data.final_abc_evaluation import (conditions, transform, secondary_events, overlap,
                                         object_offsets, transform_diagnostics)
from src.evaluation.final_abc import verify_original_replay, lock_selections
from src.evaluation.final_abc_report import flip_statistics, flat_metric, aggregate, replay
from src.models.activity_final_abc import features, head_for
from src.training.activity_final_abc import run as run_classifier, validate_recovery, head_penalty, execution_artifact_hashes, verify_permutation_parity
from src.training.final_abc import main, estimate, run as run_suite
from src.training.final_abc_common import config, digest, write_once, read, schedule, locations, process_lock

ROOT = Path(__file__).resolve().parents[1]


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(2, 96)

    def forward(self, observed):
        return {'context': self.layer(observed.mean(1))}


def event(window, start, end, possession, kind='picks', **extra):
    return {'game_id': 'game', 'period': 1, 'window_id': window, 'event_id': f'event{window}',
            'kind': kind, 'possession_id': possession, 'start_frame': start, 'end_frame': end,
            'partition': 'Testing', 'combined': False, 'other_target_center_in_window': False, **extra}


class TestTransforms(unittest.TestCase):
    def setUp(self):
        self.raw = torch.arange(51 * 11 * 2, dtype=torch.float32).reshape(51, 11, 2) / 10

    def test_ten_prespecified_conditions(self):
        self.assertEqual(len(conditions()), 10)
        self.assertEqual(conditions(), config(ROOT)['conditions'])

    def test_original_and_phase_indices(self):
        for shift in (0, 1, 2):
            condition = conditions()[0] if not shift else conditions()[shift + 1]
            torch.testing.assert_close(transform(self.raw, 3, condition), self.raw[torch.arange(0, 49, 3) + shift], atol=0, rtol=0)

    def test_mirror_involution_and_no_mutation(self):
        original = self.raw.clone()
        reflected = self.raw.clone()
        reflected[..., 1].neg_()
        torch.testing.assert_close(transform(reflected, 3, conditions()[1]), transform(self.raw, 3, conditions()[0]))
        torch.testing.assert_close(self.raw, original)

    def test_offsets_constant_and_repeatable(self):
        condition = conditions()[7]
        changed = transform(self.raw, 33, condition)
        original = transform(self.raw, 33, conditions()[0])
        delta = changed - original
        torch.testing.assert_close(delta, delta[:1].expand_as(delta), atol=2e-5, rtol=0)
        torch.testing.assert_close(changed.diff(dim=0), original.diff(dim=0), atol=3e-5, rtol=0)
        torch.testing.assert_close(changed, transform(self.raw, 33, condition), atol=0, rtol=0)

    def test_noise_shared_across_levels_not_models(self):
        low = transform(self.raw, 33, conditions()[4]) - transform(self.raw, 33, conditions()[0])
        high = transform(self.raw, 33, conditions()[7]) - transform(self.raw, 33, conditions()[0])
        torch.testing.assert_close(low * 4, high, atol=5e-5, rtol=0)
        self.assertFalse(torch.equal(object_offsets(33, 0), object_offsets(34, 0)))
        self.assertFalse(torch.equal(object_offsets(33, 0), object_offsets(33, 1)))

    def test_noise_independent_of_global_rng_and_order(self):
        torch.manual_seed(5)
        first = object_offsets(33, 0)
        torch.randn(500)
        torch.testing.assert_close(first, object_offsets(33, 0), atol=0, rtol=0)

    def test_invalid_transforms_rejected(self):
        for condition in ({'kind': 'time_reverse'}, {'kind': 'phase', 'shift': -1},
                          {'kind': 'offset', 'sigma': .5, 'draw': 0}):
            with self.assertRaises(ValueError):
                transform(self.raw, 3, condition)

    def test_diagnostics_do_not_clip(self):
        changed = transform(self.raw, 3, conditions()[7])
        before = changed.clone()
        record = transform_diagnostics(self.raw, changed, conditions()[7])
        self.assertTrue(record['no_clipping_or_rejection'])
        self.assertGreater(record['all_object_outside_court_samples'], 0)
        torch.testing.assert_close(before, changed)


class TestSelection(unittest.TestCase):
    def test_secondary_exclusions_overlap_and_greedy_order(self):
        windows = [event(1, 0, 50, 'one'), event(2, 200, 250, 'two', 'handoffs'),
                   event(3, 50, 100, 'one'), event(4, 51, 101, 'one'),
                   event(5, 100, 150, 'one'), event(6, 102, 152, 'one'),
                   event(7, 400, 450, 'one', combined=True),
                   event(8, 500, 550, 'one', other_target_center_in_window=True)]
        primary, secondary = secondary_events({'windows': windows})
        self.assertEqual([row['window_id'] for row in primary], [1, 2])
        self.assertEqual([row['window_id'] for row in secondary], [4, 6])

    def test_overlap_is_period_and_game_aware_and_inclusive(self):
        first = event(1, 0, 50, 'one')
        self.assertTrue(overlap(first, event(2, 50, 100, 'one')))
        self.assertFalse(overlap(first, event(2, 50, 100, 'one', period=2)))
        self.assertFalse(overlap(first, event(2, 50, 100, 'one', game_id='other')))

    def test_existing_metadata_panel_reproduced_without_tracking_or_models(self):
        manifest = read(ROOT / 'data/processed/two_second_v1/manifest.json')
        primary, secondary = secondary_events(manifest)
        self.assertEqual(len(primary), 178)
        self.assertEqual(len(secondary), 83)
        self.assertEqual(sum(row['kind'] == 'handoffs' for row in secondary), 18)
        ids = [row['window_id'] for row in secondary]
        self.assertEqual(hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest(),
                         config(ROOT)['secondary_id_sha256'])


class TestControlFeatures(unittest.TestCase):
    def test_order_width_and_no_language_dependency(self):
        encoder = TinyEncoder()
        projector = nn.Linear(96, 2048)
        observed = torch.randn(2, 17, 11, 2)
        with patch('src.models.activity_three_ball.three_ball_features', side_effect=AssertionError('Qwen forbidden for A')):
            value = features('ordered_noqwen', encoder, projector, None, None, observed, {})
        self.assertEqual(value.shape, (2, 18432))
        value.square().mean().backward()
        self.assertTrue(all(parameter.grad is not None for module in (encoder, projector) for parameter in module.parameters()))

    def test_team_permutation_structural_check(self):
        encoder, projector = TinyEncoder(), nn.Linear(96, 2048)
        observed = torch.randn(2, 17, 11, 2)
        permutation = [1, 2, 3, 4, 0, 6, 7, 8, 9, 5, 10]
        first = features('ordered_noqwen', encoder, projector, None, None, observed, {})
        second = features('ordered_noqwen', encoder, projector, None, None, observed[:, :, permutation], {})
        torch.testing.assert_close(first, second, atol=1e-5, rtol=1e-5)

    def test_heads_parameter_counts_and_determinism(self):
        first, second = head_for('ordered_noqwen', 42), head_for('shuffled_qwen', 42)
        self.assertEqual(sum(parameter.numel() for parameter in first.parameters()), 36866)
        self.assertEqual(sum(parameter.numel() for parameter in second.parameters()), 12290)
        for key, value in first.state_dict().items():
            self.assertTrue(torch.equal(value, head_for('ordered_noqwen', 42).state_dict()[key]))

    def test_all_nine_ordered_inputs_receive_gradients(self):
        values = torch.randn(2, 9, 2048, requires_grad=True)
        head = head_for('ordered_noqwen', 7)
        head(values.flatten(1)).square().sum().backward()
        self.assertTrue((values.grad.norm(dim=(0, 2)) > 0).all())

    def test_microbatch_weighted_objective_matches_full_batch(self):
        observed = torch.randn(9, 3)
        labels = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1])
        weights = torch.tensor([.75, 1.5])
        full, micro = nn.Linear(3, 2), nn.Linear(3, 2)
        micro.load_state_dict(full.state_dict())
        loss = nn.functional.cross_entropy(full(observed), labels, weight=weights) + head_penalty(full, .01)
        loss.backward()
        for start in range(0, 9, 4):
            (nn.functional.cross_entropy(micro(observed[start:start + 4]), labels[start:start + 4], weight=weights,
                 reduction='sum') / weights[labels].sum()).backward()
        head_penalty(micro, .01).backward()
        for first, second in zip(full.parameters(), micro.parameters()):
            torch.testing.assert_close(first.grad, second.grad)


class TestRecoveryAndSafety(unittest.TestCase):
    def test_qwen_rounding_keeps_strict_upstream_permutation_check(self):
        projected = torch.zeros(2, 9, 2048)
        hidden = torch.zeros(2, 6144)
        record = verify_permutation_parity(hidden, hidden + 4e-4, projected, projected + 1e-6, True)
        self.assertEqual(record['projected_atol_rtol'], 1e-4)
        self.assertEqual(record['feature_atol_rtol'], 2e-3)
        with self.assertRaises(AssertionError):
            verify_permutation_parity(hidden, hidden, projected, projected + 1e-3, True)
        with self.assertRaises(AssertionError):
            verify_permutation_parity(hidden, hidden + .1, projected, projected, True)

    def test_noqwen_permutation_tolerance_is_unchanged(self):
        projected = torch.zeros(2, 9, 2048)
        with self.assertRaises(AssertionError):
            verify_permutation_parity(projected.flatten(1), projected.flatten(1) + 4e-4, projected, projected, False)
        record = verify_permutation_parity(projected.flatten(1), projected.flatten(1), projected, projected, False)
        self.assertEqual(record['feature_atol_rtol'], 1e-4)

    def test_execution_artifacts_use_method_specific_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for method in ('ordered_noqwen', 'shuffled_qwen'):
                method_out = output / method
                method_out.mkdir()
                for name in ('execution_protocol.json', 'runtime_source_hashes.json', 'preflight.json'):
                    (method_out / name).write_text(json.dumps({'method': method, 'artifact': name}))
                initial_cache = output / f'initial_features_{method}.pt'
                initial_cache.write_bytes(method.encode())
                hashes = execution_artifact_hashes(method_out, initial_cache)
                self.assertEqual(len(hashes), 4)
                self.assertTrue(all(len(value) == 64 for value in hashes.values()))
                self.assertFalse((output / 'runtime_source_hashes.json').exists())

    def test_schedule_exact_twelve_balanced_subsets(self):
        specs = schedule(config(ROOT))
        self.assertEqual(len(specs), 12)
        self.assertEqual({spec['Training_count'] for spec in specs}, {140, 565})
        self.assertEqual(len({spec['fit_id'] for spec in specs}), 12)

    def test_classification_shared_policy_matches_original(self):
        current = config(ROOT)
        original = read(ROOT / 'configs/activity_three_ball_joint_label_budget.json')
        for field in ('encoder_path', 'encoder_sha256', 'alignment_path', 'alignment_sha256',
                      'max_epochs', 'patience', 'meaningful_BACC_delta', 'batch_size', 'microbatch',
                      'encoder_lr', 'projector_lr', 'head_lr', 'head_l2', 'clip_each_component',
                      'recovery_every_updates'):
            self.assertEqual(current[field], original[field], field)

    def test_checkpoint_boundary_and_adam_counters(self):
        state = {'epoch': 2, 'position': 8, 'updates': 19,
                 'order': torch.arange(140), 'optimizer_state': {'state': {0: {'step': torch.tensor(19.)}}}}
        validate_recovery(state, 140, config(ROOT))
        state['updates'] = 20
        with self.assertRaises(AssertionError):
            validate_recovery(state, 140, config(ROOT))

    def test_synthetic_adam_shuffle_dropout_resume_is_exact(self):
        torch.manual_seed(42)
        model = nn.Sequential(nn.Linear(3, 4), nn.Dropout(.2), nn.Linear(4, 2))
        optimizer = torch.optim.Adam(model.parameters(), lr=.01, foreach=False)
        generator = torch.Generator().manual_seed(7)
        data = torch.randn(8, 3)

        def update():
            optimizer.zero_grad()
            order = torch.randperm(8, generator=generator)
            model(data[order]).square().sum().backward()
            optimizer.step()

        update()
        saved = copy.deepcopy({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                               'random': torch.get_rng_state(), 'shuffle': generator.get_state()})
        update()
        expected = copy.deepcopy(model.state_dict())
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['random'])
        generator.set_state(saved['shuffle'])
        update()
        for key, value in expected.items():
            self.assertTrue(torch.equal(value, model.state_dict()[key]))

    def test_default_CLIs_read_only_without_tensor_loading(self):
        with patch('torch.load', side_effect=AssertionError('No tensor loads')), patch('builtins.print'):
            main([])
            run_classifier(ROOT, 'ordered_noqwen')
            estimate(ROOT)
            from src.evaluation.final_abc import evaluate
            from src.evaluation.final_abc_report import report
            evaluate(ROOT, 'robustness')
            report(ROOT)

    def test_resume_requires_explicit_run(self):
        with self.assertRaises(SystemExit), patch('sys.stderr'):
            main(['--resume'])

    def test_write_once_and_process_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'lock.json'
            write_once(path, {'fixed': 1})
            write_once(path, {'fixed': 1})
            with self.assertRaises(RuntimeError):
                write_once(path, {'fixed': 2})
            with process_lock(directory):
                with self.assertRaises(BlockingIOError):
                    with process_lock(directory):
                        pass

    def test_incomplete_selections_cannot_open_testing(self):
        with tempfile.TemporaryDirectory() as directory, patch('src.evaluation.final_abc.verify_preparation'):
            with self.assertRaises(FileNotFoundError):
                lock_selections(Path(directory))

    def test_suite_metadata_preparation_and_locks_without_tensor_loading(self):
        from src.training import final_abc_common as common
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory)
            targets = destination / 'suite', destination / 'output', destination / 'saved'
            with patch.object(common, 'locations', return_value=targets), patch('torch.load', side_effect=AssertionError('No tensor loads')):
                self.assertEqual(common.prepare(ROOT), targets)
                common.verify_preparation(ROOT)
                self.assertEqual(len(read(targets[1] / 'schedule.json')), 12)
                self.assertFalse((targets[0] / 'started.json').exists())

    def test_orchestrator_orders_training_lock_testing_and_audit(self):
        actions = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def fake_command(command, **kwargs):
                actions.append(command[2])

            with patch('src.training.final_abc.estimate', return_value={}), \
                 patch('src.training.final_abc.prepare'), \
                 patch('src.training.final_abc.verify_preparation'), \
                 patch('src.training.final_abc.subprocess.run', side_effect=fake_command), \
                 patch('src.evaluation.final_abc.lock_selections', side_effect=lambda root: actions.append('lock_all_twelve')):
                run_suite(root)
            self.assertEqual(actions, ['src.training.activity_final_abc', 'src.training.alignment_final_pairing',
                'src.training.activity_final_abc', 'lock_all_twelve', 'src.evaluation.final_abc',
                'src.evaluation.final_abc', 'src.evaluation.final_abc_report'])

    def test_expired_deadline_is_never_reset_on_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            suite, _, _ = locations(root)
            suite.mkdir(parents=True)
            deadline = suite / 'deadline.json'
            write_once(deadline, {'started_unix': 0, 'max_hours': 16, 'stop_work_unix': 0})
            original = deadline.read_bytes()
            with self.assertRaises(KeyboardInterrupt):
                run_suite(root, resume=True, max_hours=16)
            self.assertEqual(deadline.read_bytes(), original)


class TestSavedMetrics(unittest.TestCase):
    def bundle(self):
        return {'rows': [{'window_id': index, 'game_id': 'game'} for index in range(4)],
                'labels': torch.tensor([0, 0, 1, 1]), 'predictions': torch.tensor([0, 1, 0, 1]),
                'logits': torch.tensor([[2., 0.], [0., 2.], [2., 0.], [0., 2.]]), 'features': torch.zeros(4, 3)}

    def test_replay_refuses_real_prediction_change(self):
        original = self.bundle()
        changed = copy.deepcopy(original)
        changed['predictions'][0] = 1
        with self.assertRaises(RuntimeError):
            verify_original_replay(changed, original)

    def test_saved_feature_and_head_replay_and_scaler_tamper_detection(self):
        bundle = self.bundle()
        head = head_for('ordered_noqwen', 42).requires_grad_(False)
        bundle.update(method='ordered_noqwen', seed=42, features=torch.randn(4, 18432),
                      mean=torch.zeros(18432), std=torch.ones(18432), head_state=head.state_dict())
        bundle['logits'] = head(bundle['features'])
        bundle['predictions'] = bundle['logits'].argmax(1)
        state = {key: bundle[key] for key in ('mean', 'std', 'head_state')}
        self.assertEqual(replay(bundle, state)['samples'], 4)
        with self.assertRaises(AssertionError):
            replay(bundle, {**state, 'std': state['std'] * 2})

    def test_flip_directions_and_supports(self):
        original = self.bundle()
        changed = copy.deepcopy(original)
        changed['predictions'] = torch.tensor([1, 0, 0, 0])
        stats = flip_statistics(original, changed)
        self.assertEqual(stats['flips'], 3)
        self.assertEqual(stats['by_true_class']['handoffs']['support'], 2)
        self.assertEqual(stats['by_true_class']['picks']['pick_to_handoff'], 1)

    def test_noise_metric_mean_is_not_pooled_F1_or_TTA(self):
        from src.evaluation.embedding_probe import score
        labels = torch.tensor([0, 0, 0, 1])
        first, second = torch.tensor([0, 0, 0, 0]), torch.tensor([1, 1, 1, 1])
        mean = (score(labels, first)['macro_f1'] + score(labels, second)['macro_f1']) / 2
        pooled = score(labels.repeat(2), torch.cat([first, second]))['macro_f1']
        self.assertNotAlmostEqual(mean, pooled)

    def test_aggregate_paired_seed_changes(self):
        rows = [{'method': 'A', 'seed': seed, 'delta': delta} for seed, delta in [(42, 1.), (7, 2.), (123, 3.)]]
        result = aggregate(rows, ['method'], ['delta'])[0]
        self.assertEqual(result['n'], 3)
        self.assertEqual(result['delta_mean'], 2.)
        self.assertEqual(result['delta_sd'], 1.)


if __name__ == '__main__':
    unittest.main()
