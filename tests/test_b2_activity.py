"""CPU-only checks for the B2 activity runner and its independent audit/report.

No Qwen/encoder loading, MPS use, real-data training or writes inside the project tree:
synthetic fits run in temporary directories with toy modules; real-repository checks only
read existing JSON/raw-coordinate files.
"""
import contextlib
import copy
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from src.evaluation import b2_full_pairing_report as report
from src.evaluation.embedding_probe import score
from src.training import activity_b2_full_pairing as activity

ROOT = Path(__file__).resolve().parents[1]


def snapshot(directory):
    return sorted(str(p.relative_to(directory)) for p in Path(directory).rglob('*'))


def metric(bacc, ce):
    return {'balanced_accuracy': bacc, 'weighted_cross_entropy': ce}


def history(values, delta=.001, patience=8):
    out, best, best_epoch, meaningful, bad = [], None, None, -1., 0
    for epoch, (bacc, ce) in enumerate(values, 1):
        m = metric(bacc, ce)
        if activity.improved(m, best):
            best, best_epoch = m, epoch
        if bacc > meaningful + delta:
            meaningful, bad = bacc, 0
        else:
            bad += 1
        out.append({'epoch': epoch, 'Validation': m, 'best_epoch': best_epoch, 'patience_used': bad})
    return out


class Interrupt:
    """Raise KeyboardInterrupt on the n-th deadline check (simulates an interrupted process)."""
    def __init__(self, at):
        self.calls, self.at = 0, at

    def __call__(self):
        self.calls += 1
        if self.calls == self.at:
            raise KeyboardInterrupt('simulated interruption')


class Toy(nn.Module):
    def __init__(self, inputs, outputs, dropout=0.):
        super().__init__()
        self.layer, self.dropout = nn.Linear(inputs, outputs), nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.layer(x))


def toy_modules(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1000)
        encoder, projector = Toy(6, 8, dropout=.2), Toy(8, activity.WIDTH)
    return {'encoder': encoder, 'head': activity.head_for(seed), 'projector': projector}


def toy_feature(modules, x):
    return modules['projector'](torch.tanh(modules['encoder'](x.flatten(1))))


def rows_for(n, offset=0):
    return [{'game_id': ('g1', 'g2')[i % 2], 'window_id': offset + i, 'kind': 'picks'} for i in range(n)]


def synthetic_data(n_train=48, n_val=20, seed=0):
    generator = torch.Generator().manual_seed(seed)
    inputs = {'Training': torch.randn(n_train, 2, 3, generator=generator), 'Validation': torch.randn(n_val, 2, 3, generator=generator)}
    labels = {'Training': (torch.arange(n_train) % 4 == 0).long(), 'Validation': (torch.arange(n_val) % 3 == 0).long()}
    rows = {'Training': rows_for(n_train), 'Validation': rows_for(n_val, 1000)}
    return inputs, labels, rows


def spec_for(mode, pct, count):
    spec = copy.deepcopy(next(s for s in activity.schedule() if s['mode'] == mode and s['seed'] == 42 and s['pct'] == pct))
    spec['Training_count'] = count
    return spec


class TestDefaultsAndPlan(unittest.TestCase):
    def test_audit_keeps_fixed_buffers_and_requires_changed_parameters(self):
        initial = {'weight': torch.ones(2), 'role_one_hot': torch.eye(3)}
        trained = {'weight': torch.full((2,), 2.), 'role_one_hot': torch.eye(3)}
        report.check_trainable_updates(initial, trained, trained, {'weight'}, {'role_one_hot'})
        with self.assertRaisesRegex(AssertionError, 'unchanged trainable'):
            report.check_trainable_updates(initial, initial, trained, {'weight'}, {'role_one_hot'})
        changed_buffer = {**trained, 'role_one_hot': torch.zeros(3, 3)}
        with self.assertRaisesRegex(AssertionError, 'fixed buffer changed'):
            report.check_trainable_updates(initial, changed_buffer, changed_buffer, {'weight'}, {'role_one_hot'})

    def test_recovery_hash_overlay_accepts_only_explicit_original_to_new_hash(self):
        from src.evaluation.b2_audit_recovery import verify_paths
        from src.training.b2_study import file_hash
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'auditor.py'
            source.write_text('original\n')
            original = file_hash(source)
            source.write_text('corrected\n')
            amendment = {'changes': {'auditor.py': {'old_sha256': original, 'new_sha256': file_hash(source)}}}
            verify_paths(root, {'auditor.py': original}, amendment)
            with self.assertRaisesRegex(AssertionError, 'Unexpected original source hash'):
                verify_paths(root, {'auditor.py': 'different original'}, amendment)
            source.write_text('unapproved change\n')
            with self.assertRaisesRegex(RuntimeError, 'outside approved audit recovery'):
                verify_paths(root, {'auditor.py': original}, amendment)

    def test_default_run_and_report_write_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(activity.run(directory)['status'], 'PLAN_ONLY_NO_SIDE_EFFECTS')
            self.assertEqual(report.report(directory)['status'], 'DESCRIBE_ONLY_NO_WRITES')
            activity.paths(directory)
            self.assertEqual(snapshot(directory), [])

    def test_cli_requires_explicit_train_for_resume(self):
        with self.assertRaises(ValueError):
            activity.run(ROOT, resume=True)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                activity.main(['--resume'])
        with contextlib.redirect_stdout(io.StringIO()) as output:
            activity.main([])
        self.assertEqual(json.loads(output.getvalue())['writes'], False)

    def test_schedule_twelve_fits_and_exact_references(self):
        specs = activity.schedule()
        self.assertEqual(len(specs), 12)
        self.assertEqual(len({s['fit_id'] for s in specs}), 12)
        self.assertEqual(sorted({(s['mode'], s['Training_count'], s['seed']) for s in specs}),
                         sorted((m, c, s) for m in ('frozen', 'joint') for c in (140, 565) for s in (42, 7, 123)))
        frozen = next(s for s in specs if s['mode'] == 'frozen' and s['seed'] == 7 and s['pct'] == 25)
        joint = next(s for s in specs if s['mode'] == 'joint' and s['seed'] == 123 and s['pct'] == 100)
        self.assertEqual((frozen['reference_study'], frozen['reference_fit_id']),
                         ('activity-three-ball-classifier-comparison-2026-11-01', 'alignment_only-three_ball-seed7-pct025'))
        self.assertEqual((joint['reference_study'], joint['reference_fit_id']),
                         ('activity-three-ball-joint-label-budget-2026-11-01', 'three-ball-seed123-pct100'))
        self.assertEqual(frozen['trainable'], ['head'])
        self.assertEqual(joint['trainable'], ['encoder', 'projector', 'head'])
        self.assertTrue(all('Qwen' in s['frozen'] for s in specs))
        self.assertEqual([s['mode'] for s in specs], ['frozen'] * 6 + ['joint'] * 6)

    def test_policy_matches_plan_and_rejects_change(self):
        plan = json.loads((ROOT / activity.prep.PLAN).read_text())
        cfg = activity.activity_config(plan)
        self.assertEqual((cfg['max_epochs'], cfg['patience'], cfg['batch_size'], cfg['microbatch']), (30, 8, 8, 4))
        for path, value in ((('classification', 'patience'), 5), (('integrity', 'projected_permutation_tolerance'), 1e-3)):
            changed = copy.deepcopy(plan)
            changed[path[0]][path[1]] = value
            with self.assertRaises(RuntimeError):
                activity.activity_config(changed)

    def test_reference_artifacts_and_interface_exist_read_only(self):
        before = (ROOT / 'outputs').stat().st_mtime
        self.assertEqual(activity.interface(ROOT)['classes'], ['picks', 'handoffs'])
        subsets = {r['key']: r for r in json.loads((ROOT / 'outputs/classification' / activity.JOINT_STUDY / 'subsets.json').read_text())}
        for spec in activity.schedule():
            self.assertEqual(len(subsets[spec['subset_key']]['indices']), spec['Training_count'])
            for name in ('results.json', 'Testing.json'):
                self.assertTrue((ROOT / 'outputs/classification' / spec['reference_study'] / 'fits' / spec['reference_fit_id'] / name).exists())
            for name in ('best.pt', 'Testing.pt', 'initial.pt'):
                self.assertTrue((ROOT / 'outputs/checkpoints/classification' / spec['reference_study'] / 'fits' / spec['reference_fit_id'] / name).exists())
        self.assertEqual((ROOT / 'outputs').stat().st_mtime, before)

    def test_locked_testing_panel_from_final_abc(self):
        plan = json.loads((ROOT / activity.prep.PLAN).read_text())
        panel = activity.testing_panel(ROOT, plan)
        self.assertEqual((len(panel['primary']), len(panel['secondary'])), (178, 83))
        self.assertEqual(panel['secondary_id_sha256'], plan['evaluation']['secondary_id_sha256'])
        arrays, labels = activity.testing_arrays(ROOT, panel)
        self.assertEqual(tuple(arrays['primary'].shape), (178, 17, 11, 2))
        self.assertEqual(tuple(arrays['secondary'].shape), (83, 17, 11, 2))
        self.assertEqual((int(labels['primary'].sum()), int(labels['secondary'].sum())), (23, 18))


class TestPureHelpers(unittest.TestCase):
    def test_head_initialization_rule(self):
        head = activity.head_for(7)
        self.assertEqual(tuple(head.weight.shape), (2, 6144))
        self.assertTrue(torch.equal(head.bias, torch.zeros(2)))
        self.assertAlmostEqual(float(head.weight.detach().std()), .01, delta=.0005)
        self.assertTrue(torch.equal(head.weight, activity.head_for(7).weight))
        self.assertFalse(torch.equal(head.weight, activity.head_for(42).weight))
        self.assertTrue(report.states_equal({k: v for k, v in head.state_dict().items()}, report.seeded_head(7)))
        state = torch.random.get_rng_state()
        activity.head_for(3)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()), 'head init must not consume global RNG')

    def test_scaling_and_class_weights_match_independent_audit(self):
        x = torch.randn(30, 6144)
        x[:, 0] = 3.
        mean, std = activity.training_scaling(x)
        self.assertEqual(float(std[0]), 1.)
        audit_mean, audit_std = report.scaler(x)
        self.assertTrue(torch.equal(mean, audit_mean))
        torch.testing.assert_close(std, audit_std, atol=0, rtol=1e-6)
        labels = torch.tensor([0] * 22 + [1] * 6)
        torch.testing.assert_close(activity.class_weights(labels), torch.tensor([28 / 44, 28 / 12]))

    def test_selection_replay_with_exact_ties_and_patience(self):
        # .7005 beats .7 for selection but is not a meaningful (>.001) improvement: patience keeps counting.
        values = [(.6, .9), (.7, .8), (.7, .7), (.7005, .9)] + [(.69, .5)] * 6
        h = history(values)
        replay = activity.selection_from_history(h, .001)
        self.assertEqual(replay['best_epoch'], 4)
        self.assertEqual(replay['bad'], 8)
        self.assertEqual(report.replay_selection(h, .001, 8, 30)[0], 4)
        tie = history([(.7, .8), (.7, .7), (.7, .75)])
        self.assertEqual(activity.selection_from_history(tie, .001)['best_epoch'], 2)
        self.assertTrue(activity.stopping_valid(h, 30, 8))
        self.assertFalse(activity.stopping_valid(h[:-1], 30, 8))
        with self.assertRaises(AssertionError):
            report.replay_selection(h[:-1], .001, 8, 30)
        broken = copy.deepcopy(h)
        broken[3]['best_epoch'] = 2
        with self.assertRaises(AssertionError):
            report.replay_selection(broken, .001, 8, 30)

    def test_independent_metrics_equal_reference_score(self):
        generator = torch.Generator().manual_seed(3)
        for _ in range(20):
            labels = torch.randint(0, 2, (41,), generator=generator)
            predictions = torch.randint(0, 2, (41,), generator=generator)
            rows = rows_for(41)
            saved = score(labels, predictions)
            saved['by_game'] = {g: score(labels[m], predictions[m]) for g in ('g1', 'g2')
                                for m in [torch.tensor([r['game_id'] == g for r in rows])]}
            self.assertTrue(report.same_metric(report.evaluate(labels.tolist(), predictions.tolist(), rows), saved, 'random'))
        ours = report.metrics_from_confusion(report.confusion([0, 0, 1], [0, 0, 0]))
        self.assertEqual(ours['precision'], [2 / 3, 0.])
        self.assertEqual(ours['f1'][1], 0.)
        self.assertAlmostEqual(ours['balanced_accuracy'], .5)
        self.assertAlmostEqual(ours['macro_f1'], (.8 + 0) / 2)
        with self.assertRaises(AssertionError):
            report.same_metric(ours, report.metrics_from_confusion(report.confusion([0, 0, 1], [0, 1, 0])), 'different')

    def test_weighted_cross_entropy_matches_training_definition(self):
        logits, labels, weights = torch.randn(17, 2), torch.randint(0, 2, (17,)), torch.tensor([.7, 2.1])
        expected = float(nn.functional.cross_entropy(logits, labels, weight=weights, reduction='sum') / weights[labels].sum())
        self.assertAlmostEqual(report.weighted_ce(logits, labels, weights), expected, places=6)

    def test_permutation_and_prediction_replay_gates(self):
        base, projected = torch.randn(4, 6144), torch.randn(4, 9, 2048)
        activity.verify_permutation_parity(base, base + 1e-3, projected, projected + 5e-5)
        with self.assertRaises(AssertionError):
            activity.verify_permutation_parity(base, base, projected, projected + 1e-3)
        with self.assertRaises(AssertionError):
            activity.verify_permutation_parity(base, base + 1e-2, projected, projected)
        rows, labels, logits = rows_for(6), torch.zeros(6, dtype=torch.long), torch.randn(6, 2)
        historical = {'rows': rows, 'labels': labels, 'logits': logits, 'predictions': logits.argmax(1)}
        self.assertEqual(activity.verify_prediction_replay(dict(historical, logits=logits + 1e-4), historical)['status'], 'passed')
        flipped = dict(historical, predictions=1 - historical['predictions'])
        with self.assertRaises(RuntimeError):
            activity.verify_prediction_replay(flipped, historical)

    def test_alignment_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            p = activity.paths(directory)
            with self.assertRaises(FileNotFoundError):
                activity.verify_alignment_complete(directory)
            p['final_projector'].parent.mkdir(parents=True)
            torch.save({'projector_state': {'w': torch.ones(1)}, 'epoch': 4}, p['final_projector'])
            activity.write(p['alignment_complete'], {'status': 'complete'})
            with self.assertRaisesRegex(RuntimeError, 'lacks a final-checkpoint hash'):
                activity.verify_alignment_complete(directory)
            activity.write(p['alignment_complete'], {'status': 'complete', 'final_checkpoint_sha256': '0' * 64})
            with self.assertRaisesRegex(RuntimeError, 'hash differs'):
                activity.verify_alignment_complete(directory)
            sha = activity.file_hash(p['final_projector'])
            # Same field names as src.training.alignment_b2_full_pairing writes to complete.json.
            good = {'status': 'complete', 'final_checkpoint': activity.FINAL_PROJECTOR, 'final_checkpoint_sha256': sha,
                    'optimizer_updates': 7700}
            activity.write(p['alignment_complete'], good)
            self.assertEqual(activity.verify_alignment_complete(directory)['sha256'], sha)
            for change in ({'optimizer_updates': 7000}, {'final_checkpoint': 'elsewhere/epoch3.pt'}):
                activity.write(p['alignment_complete'], {**good, **change})
                with self.assertRaises(RuntimeError):
                    activity.verify_alignment_complete(directory)
            torch.save({'projector_state': {'w': torch.ones(1)}, 'stage': 5}, p['final_projector'])
            activity.write(p['alignment_complete'], {**good, 'final_checkpoint_sha256': activity.file_hash(p['final_projector'])})
            with self.assertRaisesRegex(RuntimeError, 'stage=5'):
                activity.verify_alignment_complete(directory)


class SyntheticStudy(unittest.TestCase):
    """End-to-end on CPU: frozen and joint fits, interruption/resume, selection lock, Testing records, independent audit."""
    cfg = None

    @classmethod
    def setUpClass(cls):
        plan = json.loads((ROOT / activity.prep.PLAN).read_text())
        cls.cfg = activity.activity_config(plan)

    def context(self, root, mode, data, features, resume=False, check=None):
        inputs, labels, rows = data
        p = activity.paths(root)
        n = len(labels['Training'])
        base = dict(root=Path(root), out=p['out'], saved=p['saved'], cfg=self.cfg,
                    subsets={'seed42-pct025': {'indices': list(range(n))}, 'seed42-pct100': {'indices': list(range(n))}},
                    labels=labels, rows=rows, resume=resume, lock_sha256='lock', hashes_sha256='hashes',
                    check=check or (lambda: None), live=lambda value: None)
        if mode == 'frozen':
            return SimpleNamespace(**base, features=features)
        modules = toy_modules(42)
        for module in modules.values():
            module.eval()
        with torch.no_grad():
            initial = toy_feature(modules, inputs['Training'])
        return SimpleNamespace(**base, inputs=inputs, initial=initial, device='cpu', micro=4, make_modules=toy_modules,
                               feature=toy_feature, frozen_check=lambda hash_check=False: None)

    def frozen_features(self, data):
        generator = torch.Generator().manual_seed(5)
        _, labels, _ = data
        return {part: torch.randn(len(labels[part]), activity.WIDTH, generator=generator) + labels[part][:, None].float() * .05
                for part in ('Training', 'Validation')}

    def run_fit(self, root, mode, spec, data, features=None, interrupt_at=None):
        fit = activity.fit_frozen if mode == 'frozen' else activity.fit_joint
        if interrupt_at:
            with self.assertRaises(KeyboardInterrupt):
                fit(self.context(root, mode, data, features, check=Interrupt(interrupt_at)), spec)
            with self.assertRaises(FileExistsError):
                fit(self.context(root, mode, data, features), spec)
            return fit(self.context(root, mode, data, features, resume=True), spec)
        return fit(self.context(root, mode, data, features), spec)

    def compare_runs(self, mode, spec, data, features, interrupt_at):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            first = self.run_fit(a, mode, spec, data, features)
            second = self.run_fit(b, mode, spec, data, features, interrupt_at=interrupt_at)
            for key in ('selected_epoch', 'stopped_epoch', 'updates', 'history', 'metrics'):
                self.assertEqual(first[key], second[key], key)
            best_a = torch.load(Path(a) / first['best_checkpoint'], weights_only=True)
            best_b = torch.load(Path(b) / second['best_checkpoint'], weights_only=True)
            for key in [k for k in best_a if k.endswith('_state') and k != 'optimizer_state' and isinstance(best_a[k], dict)]:
                self.assertTrue(report.states_equal(best_a[key], best_b[key]), key)
            self.assertEqual(report.steps(best_b['optimizer_state']), [best_b['updates']])
            return first

    def test_frozen_fit_resume_is_bitwise_identical(self):
        data = synthetic_data()
        result = self.compare_runs('frozen', spec_for('frozen', 25, 48), data, self.frozen_features(data), interrupt_at=17)
        self.assertEqual(result['upstream_updates'], 0)

    def test_joint_fit_resume_is_bitwise_identical_with_dropout(self):
        data = synthetic_data()
        result = self.compare_runs('joint', spec_for('joint', 100, 48), data, None, interrupt_at=23)
        self.assertTrue(all(v > 0 for values in result['parameter_changes'].values() for v in values.values()))

    def test_recovery_validation_rejects_tampering(self):
        data = synthetic_data()
        spec = spec_for('joint', 100, 48)
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(KeyboardInterrupt):
                activity.fit_joint(self.context(root, 'joint', data, None, check=Interrupt(15)), spec)
            last = activity.paths(root)['fits_saved'] / spec['fit_id'] / 'last.pt'
            state = torch.load(last, weights_only=True)
            self.assertTrue(activity.validate_recovery(state, 48, self.cfg))
            self.assertEqual((state['updates'], state['position']), (10, 32))
            for tamper in ('steps', 'order', 'patience', 'nan', 'position'):
                broken = copy.deepcopy(state)
                if tamper == 'steps':
                    next(iter(broken['optimizer_state']['state'].values()))['step'] += 1
                elif tamper == 'order':
                    broken['order'][0] = broken['order'][1]
                elif tamper == 'patience':
                    broken['bad'] += 1
                elif tamper == 'nan':
                    next(iter(broken['head_state'].values()))[0] = float('nan')
                else:
                    broken['position'] += 1
                with self.assertRaises(AssertionError, msg=tamper):
                    activity.validate_recovery(broken, 48, self.cfg)

    def test_end_to_end_testing_records_pass_independent_audit(self):
        data = synthetic_data()
        inputs, labels, rows = data
        features = self.frozen_features(data)
        frozen_spec, joint_spec = spec_for('frozen', 25, 48), spec_for('joint', 100, 48)
        generator = torch.Generator().manual_seed(9)
        panel = {'primary': rows_for(14, 5000), 'secondary': rows_for(6, 6000)}
        for name in panel:
            for i, row in enumerate(panel[name]):
                row['kind'] = ('picks', 'handoffs')[i % 3 == 0]
        testing_labels = {k: torch.tensor([report.CLASSES.index(r['kind']) for r in v]) for k, v in panel.items()}
        arrays = {k: torch.randn(len(v), 2, 3, generator=generator) for k, v in panel.items()}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p = activity.paths(root)
            frozen_result = activity.fit_frozen(self.context(root, 'frozen', data, features), frozen_spec)
            joint_ctx = self.context(root, 'joint', data, None)
            joint_result = activity.fit_joint(joint_ctx, joint_spec)
            for spec in (frozen_spec, joint_spec):
                reference = root / 'outputs/checkpoints/classification' / spec['reference_study'] / 'fits' / spec['reference_fit_id']
                reference.mkdir(parents=True)
                torch.save({'indices': torch.arange(48)}, reference / 'best.pt')
            entries = []
            for spec, result in ((frozen_spec, frozen_result), (joint_spec, joint_result)):
                entries.append({'fit_id': spec['fit_id'], 'selected_epoch': result['selected_epoch'],
                                'checkpoint_sha256': result['best_checkpoint_sha256']})
            activity.write(p['testing_lock'], {'fits': entries})
            frozen_testing = torch.randn(14, activity.WIDTH, generator=generator)
            activity.atomic_save(p['testing_frozen_features'], {'features': frozen_testing, 'rows': panel['primary'],
                                 'labels': testing_labels['primary'], 'selection_lock_sha256': activity.file_hash(p['testing_lock'])})
            activity.testing_inference(root, [frozen_spec, joint_spec], panel, arrays, testing_labels, None,
                                       toy_modules, toy_feature, None, None, None, None, self.cfg, lambda value: None, device='cpu')
            self.assertTrue((p['fits_out'] / joint_spec['fit_id'] / 'secondary83.json').exists())
            self.assertFalse((p['fits_out'] / frozen_spec['fit_id'] / 'secondary83.json').exists())
            cache = {'frozen': features, 'joint_initial_Training': joint_ctx.initial, 'labels': labels, 'rows': rows,
                     'panel': panel, 'testing_labels': testing_labels, 'testing_frozen': frozen_testing}
            toy = toy_modules(42)
            cache['state_metadata'] = report.state_membership(toy)
            subsets = {'seed42-pct025': {'indices': list(range(48))}, 'seed42-pct100': {'indices': list(range(48))}}
            lock = json.loads(p['testing_lock'].read_text())
            projector_state = {k: v.detach().clone() for k, v in toy['projector'].state_dict().items()}
            encoder_state = {k: v.detach().clone() for k, v in toy['encoder'].state_dict().items()}
            audited = [report.audit_fit(root, spec, self.cfg, cache, projector_state, encoder_state, lock, subsets)
                       for spec in (frozen_spec, joint_spec)]
            self.assertEqual(set(audited[1]['testing']), {'primary', 'secondary'})
            self.assertEqual(set(audited[0]['testing']), {'primary'})
            # Re-running Testing reuses records and changes nothing; tampering is detected by the audit.
            before = {path: activity.file_hash(root / path) for path in snapshot(root) if (root / path).is_file()}
            activity.testing_inference(root, [frozen_spec, joint_spec], panel, arrays, testing_labels, None,
                                       toy_modules, toy_feature, None, None, None, None, self.cfg, lambda value: None, device='cpu')
            self.assertEqual(before, {path: activity.file_hash(root / path) for path in snapshot(root) if (root / path).is_file()})
            record_path = p['fits_out'] / frozen_spec['fit_id'] / 'Testing.json'
            record = json.loads(record_path.read_text())
            record['Testing']['macro_f1'] += .01
            activity.write(record_path, record)
            with self.assertRaises(AssertionError):
                report.audit_fit(root, frozen_spec, self.cfg, cache, None, None, lock, subsets)

    def test_tables_report_every_seed_and_paired_sign(self):
        specs = activity.schedule()
        labels = torch.tensor([0] * 10 + [1] * 4)
        rows = rows_for(14)
        fits, references = [], {}
        for spec in specs:
            good = labels.clone()
            bad = labels.clone()
            bad[:3] = 1 - bad[:3]
            ours = report.evaluate(labels.tolist(), bad.tolist(), rows)
            panels = {'primary': {'metric': ours}}
            if spec['mode'] == 'joint' and spec['pct'] == 100:
                panels['secondary'] = {'metric': ours}
            fits.append({'fit_id': spec['fit_id'], 'testing': panels, 'selected_epoch': 1, 'stopped_epoch': 9, 'updates': 9,
                         'Validation': report.flat(ours)})
            for panel in panels:
                references[(spec['mode'], spec['pct'], spec['seed'], panel)] = {'metric': report.evaluate(labels.tolist(), good.tolist(), rows)}
        seed_rows, game_rows, summary, paired, estimand = report.tables(specs, fits, references)
        self.assertEqual(len(seed_rows), (12 + 3) * 2)
        self.assertEqual(len(game_rows), len(seed_rows) * 2)
        self.assertGreater(estimand['mean_difference'], 0)
        self.assertEqual(len(estimand['seed_differences']), 3)
        self.assertEqual(set(summary), {'primary/joint/565', 'primary/joint/140', 'primary/frozen/565', 'primary/frozen/140',
                                        'secondary/joint/565'})
        text = report.markdown(summary, paired, estimand, fits, {'status': 'PASS', 'method': 'm', 'alignment': {'checkpoint': 'c', 'sha256': 's'}},
                               {'individual_rows': 3000, 'group_rows': 3000, 'group_residual_fact_agreement_rate': .3})
        self.assertEqual(text, report.markdown(summary, paired, estimand, fits, {'status': 'PASS', 'method': 'm', 'alignment': {'checkpoint': 'c', 'sha256': 's'}},
                                               {'individual_rows': 3000, 'group_rows': 3000, 'group_residual_fact_agreement_rate': .3}))
        self.assertIn('Secondary 83', text)
        self.assertTrue(math.isfinite(estimand['sd_difference']))

    def test_write_text_once_refuses_changed_results(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'r.md'
            self.assertTrue(report.write_text_once(path, 'a'))
            self.assertFalse(report.write_text_once(path, 'a'))
            with self.assertRaises(RuntimeError):
                report.write_text_once(path, 'b')


if __name__ == '__main__':
    unittest.main()
