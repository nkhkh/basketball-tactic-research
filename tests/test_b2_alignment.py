"""CPU-only synthetic checks for the B2 QA runner: loss policies, exact recovery, evaluation semantics.

No Qwen, encoder, real optimizer run or Testing data. Run: .venv/bin/python -m unittest tests.test_b2_alignment
"""
from collections import Counter
from copy import deepcopy
import io
from pathlib import Path
import tempfile
import unittest

import torch

from src.training import alignment_b2_full_pairing as ab
from src.training import b2_preparation as bp

ROOT = Path(__file__).resolve().parents[1]
HAVE_PLAN = (ROOT / bp.PLAN).exists()


def problem(n=24):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 3, generator=g); y = torch.randn(n, 2, generator=g)
    rows = [{'kind': 'a' if i < n // 2 else 'b', 'module': ('G1', 'G2', 'G3')[i % 3]} for i in range(n)]
    donors = [(i + 5) % (n // 2) + (0 if i < n // 2 else n // 2) for i in range(n)]
    return x, y, rows, donors


def model():
    torch.manual_seed(1)
    return torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(.3), torch.nn.Linear(4, 2))


def serialize(net, optimizer, generator, state):
    buffer = io.BytesIO()
    torch.save({'model': net.state_dict(), 'optimizer': optimizer.state_dict(), 'cpu_rng': torch.get_rng_state(),
                'shuffle': None if generator is None else generator.get_state(), 'state': deepcopy(state)}, buffer)
    return buffer.getvalue()


def restore(blob, lr=.01):
    saved = torch.load(io.BytesIO(blob), weights_only=True); net = model(); net.load_state_dict(saved['model'])
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.01, foreach=False); optimizer.load_state_dict(saved['optimizer'])
    generator = torch.Generator()
    if saved['shuffle'] is not None:
        generator.set_state(saved['shuffle'])
    torch.set_rng_state(saved['cpu_rng'])
    return net, optimizer, generator, saved['state']


INDIVIDUAL_SPEC = {'epochs': 3, 'effective_batch': 4, 'updates': 18, 'clip': 1.0, 'train_qa': 24, 'updates_per_epoch': 6}
GROUP_SPEC = {'epochs': 3, 'effective_batch': 6, 'updates': 12, 'clip': 1.0, 'train_qa': 24, 'updates_per_epoch': 4}


def run_individual(net, optimizer, generator, state, store, interrupt_check=None, interrupt_finish=None):
    x, y, rows, donors = problem(); calls = {'check': 0, 'finish': 0}

    def example_loss(i):
        out = net(x[i:i + 1]); return ((out - y[donors[i]]) ** 2).sum(-1), torch.tensor([2])

    def check():
        calls['check'] += 1
        if interrupt_check and calls['check'] == interrupt_check:
            raise KeyboardInterrupt

    def save(s):
        store['last'] = serialize(net, optimizer, generator, s); store.setdefault('saves', []).append((s['epoch'], s['position'], s['updates']))

    def finish(s):
        calls['finish'] += 1
        if interrupt_finish and calls['finish'] == interrupt_finish:
            raise KeyboardInterrupt
        store.setdefault('finished', []).append(s['epoch'])

    ab.individual_epochs(rows, INDIVIDUAL_SPEC, optimizer, list(net.parameters()), generator, state, example_loss,
                         lambda i: 2, save, finish, check, every=5)
    return net, optimizer


def fresh_individual():
    net = model(); optimizer = torch.optim.AdamW(net.parameters(), lr=.01, weight_decay=.01, foreach=False)
    generator = torch.Generator().manual_seed(42)
    state = {'epoch': 1, 'position': 0, 'order': None, 'updates': 0, 'online_sum': 0., 'online_tokens': 0}
    torch.manual_seed(99)
    return net, optimizer, generator, state


def equal_models(a, b):
    return all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))


class ExactResumeTests(unittest.TestCase):
    def reference(self):
        net, optimizer, generator, state = fresh_individual(); store = {}
        run_individual(net, optimizer, generator, state, store)
        return net, optimizer, state, store

    def test_individual_uninterrupted_counts(self):
        net, optimizer, state, store = self.reference()
        self.assertEqual(state['updates'], 18); self.assertEqual(store['finished'], [1, 2, 3])
        self.assertEqual(ab.adam_steps(optimizer.state_dict()), [18])
        self.assertTrue(ab.validate_individual_state(state, INDIVIDUAL_SPEC))

    def test_individual_resume_mid_epoch_is_bitwise_identical(self):
        reference, ref_opt, _, _ = self.reference()
        for interrupt in (3, 8, 14):
            net, optimizer, generator, state = fresh_individual(); store = {}
            with self.assertRaises(KeyboardInterrupt):
                run_individual(net, optimizer, generator, state, store, interrupt_check=interrupt)
            if 'last' not in store:
                self.assertLess(interrupt, 5); net, optimizer, generator, state = fresh_individual()
            else:
                net, optimizer, generator, state = restore(store['last'])
            self.assertTrue(ab.validate_individual_state(state, INDIVIDUAL_SPEC))
            run_individual(net, optimizer, generator, state, store)
            self.assertTrue(equal_models(net, reference), interrupt)
            self.assertEqual(ab.adam_steps(optimizer.state_dict()), [18])
            for k, v in ref_opt.state_dict()['state'].items():
                self.assertTrue(torch.equal(v['exp_avg'], optimizer.state_dict()['state'][k]['exp_avg']))

    def test_individual_resume_after_interrupted_epoch_evaluation(self):
        reference, _, _, _ = self.reference()
        net, optimizer, generator, state = fresh_individual(); store = {}
        with self.assertRaises(KeyboardInterrupt):
            run_individual(net, optimizer, generator, state, store, interrupt_finish=2)
        net, optimizer, generator, state = restore(store['last'])
        self.assertEqual((state['epoch'], state['position'], state['updates']), (2, 24, 12))
        updates_before = state['updates']
        run_individual(net, optimizer, generator, state, store)
        self.assertEqual(store['finished'], [1, 2, 3]); self.assertTrue(equal_models(net, reference))
        self.assertEqual(state['updates'] - updates_before, 6)

    def test_group_resume_is_bitwise_identical(self):
        x, y, rows, donors = problem()
        order_fn = lambda r, epoch: torch.randperm(len(r), generator=torch.Generator().manual_seed(42 + epoch)).tolist()

        def go(net, optimizer, state, store, interrupt=None):
            calls = {'n': 0}
            def check():
                calls['n'] += 1
                if interrupt and calls['n'] == interrupt:
                    raise KeyboardInterrupt
            def example_mean(i):
                out = net(x[i:i + 1]); return ((out - y[donors[i]]) ** 2).mean()
            def save(s):
                store['last'] = serialize(net, optimizer, None, s)
            ab.group_epochs(rows, GROUP_SPEC, optimizer, list(net.parameters()), state, example_mean, save,
                            lambda s: store.setdefault('finished', []).append(s['epoch']), check, every=3, order_fn=order_fn)

        def fresh():
            net = model(); torch.manual_seed(5)
            return net, torch.optim.AdamW(net.parameters(), lr=.01, weight_decay=.01, foreach=False), \
                {'epoch': 1, 'position': 0, 'updates': 0, 'loss_sum': 0., 'examples': 0}
        ref, ref_opt, ref_state = fresh(); go(ref, ref_opt, ref_state, {})
        self.assertEqual(ref_state['updates'], 12); self.assertTrue(ab.validate_group_state(ref_state, GROUP_SPEC))
        net, optimizer, state = fresh(); store = {}
        with self.assertRaises(KeyboardInterrupt):
            go(net, optimizer, state, store, interrupt=7)
        net, optimizer, _, state = restore(store['last'])
        go(net, optimizer, state, store)
        self.assertTrue(equal_models(net, ref)); self.assertEqual(ab.adam_steps(optimizer.state_dict()), [12])


class LossPolicyTests(unittest.TestCase):
    def test_individual_gradient_is_sum_over_donor_token_total(self):
        x, y, rows, donors = problem(); net = model(); net.eval()
        tokens = {i: 1 + i % 3 for i in range(24)}
        captured = {}

        class Probe(torch.optim.SGD):
            def step(self, closure=None):
                captured.setdefault('grads', [p.grad.clone() for p in net.parameters()]); return super().step(closure)
        optimizer = Probe(net.parameters(), lr=0.)
        state = {'epoch': 1, 'position': 0, 'order': None, 'updates': 0, 'online_sum': 0., 'online_tokens': 0}
        order = list(range(24))
        def order_fn(r, b, g): return order
        def loss(i):
            return ((net(x[i:i + 1]) - y[donors[i]]) ** 2).sum(-1) * tokens[i], torch.tensor([tokens[i]])
        spec = dict(INDIVIDUAL_SPEC, epochs=1, updates=6, clip=1e9)
        rows2 = [{'kind': 'a' if (i // 2) % 2 == 0 else 'b'} for i in range(24)]
        ab.individual_epochs(rows2, spec, optimizer, list(net.parameters()), None, state, loss, lambda i: tokens[i],
                             lambda s: None, lambda s: None, order_fn=order_fn)
        net.zero_grad(); batch = order[:4]; total = sum(tokens[i] for i in batch)
        (sum(loss(i)[0].sum() for i in batch) / total).backward()
        for a, b in zip(captured['grads'], [p.grad for p in net.parameters()]):
            self.assertTrue(torch.allclose(a, b, atol=1e-7))

    def test_denominator_and_family_balance_are_enforced(self):
        x, y, rows, donors = problem(); net = model()
        optimizer = torch.optim.AdamW(net.parameters(), lr=.01, foreach=False)
        loss = lambda i: (((net(x[i:i + 1]) - y[i]) ** 2).sum(-1), torch.tensor([2]))
        state = {'epoch': 1, 'position': 0, 'order': None, 'updates': 0, 'online_sum': 0., 'online_tokens': 0}
        with self.assertRaises(RuntimeError):
            ab.individual_epochs(rows, INDIVIDUAL_SPEC, optimizer, list(net.parameters()), torch.Generator().manual_seed(42),
                                 dict(state), loss, lambda i: 3, lambda s: None, lambda s: None)
        with self.assertRaises(RuntimeError):
            ab.individual_epochs(rows, INDIVIDUAL_SPEC, optimizer, list(net.parameters()), None, dict(state), loss,
                                 lambda i: 2, lambda s: None, lambda s: None, order_fn=lambda r, b, g: list(range(24)))

    def test_group_loss_is_mean_of_example_means(self):
        x, y, rows, donors = problem(); net = model(); net.eval(); grads = {}

        class Probe(torch.optim.SGD):
            def step(self, closure=None):
                grads.setdefault('g', [p.grad.clone() for p in net.parameters()]); return super().step(closure)
        means = lambda i: ((net(x[i:i + 1]) - y[donors[i]]) ** 2).mean()
        state = {'epoch': 1, 'position': 0, 'updates': 0, 'loss_sum': 0., 'examples': 0}
        ab.group_epochs(rows, dict(GROUP_SPEC, epochs=1, updates=4, clip=1e9), Probe(net.parameters(), lr=0.), list(net.parameters()),
                        state, means, lambda s: None, lambda s: None, order_fn=lambda r, e: list(range(24)))
        net.zero_grad(); (sum(means(i) for i in range(6)) / 6).backward()
        for a, b in zip(grads['g'], [p.grad for p in net.parameters()]):
            self.assertTrue(torch.allclose(a, b, atol=1e-7))


class StateValidationTests(unittest.TestCase):
    def test_individual_boundaries(self):
        ok = {'epoch': 2, 'position': 8, 'order': list(range(24)), 'updates': 8}
        self.assertTrue(ab.validate_individual_state(ok, INDIVIDUAL_SPEC))
        self.assertTrue(ab.validate_individual_state({'epoch': 4, 'position': 0, 'order': None, 'updates': 18}, INDIVIDUAL_SPEC))
        for bad in (dict(ok, updates=9), dict(ok, position=6), dict(ok, order=list(range(23))),
                    {'epoch': 4, 'position': 0, 'order': list(range(24)), 'updates': 18}, {'epoch': 2, 'position': 4, 'order': None, 'updates': 6}):
            with self.assertRaises(ValueError):
                ab.validate_individual_state(bad, INDIVIDUAL_SPEC)

    def test_group_boundaries(self):
        self.assertTrue(ab.validate_group_state({'epoch': 2, 'position': 12, 'updates': 6}, GROUP_SPEC))
        for bad in ({'epoch': 2, 'position': 12, 'updates': 5}, {'epoch': 4, 'position': 6, 'updates': 13}, {'epoch': 1, 'position': 5, 'updates': 0}):
            with self.assertRaises(ValueError):
                ab.validate_group_state(bad, GROUP_SPEC)


class EvaluationTests(unittest.TestCase):
    def rows(self):
        rows = []
        for i, (key, target) in enumerate([('k1', 'up'), ('k1', 'down'), ('k2', 'up'), ('k2', 'down')]):
            rows.append({'sample_id': f's{i}', 'key': key, 'kind': 'x_direction', 'game_id': 'g', 'target': target,
                         'options': ['up', 'down'], 'swap_index': [1, 0, 3, 2][i]})
        return rows

    def test_matched_zero_contrasting_semantics(self):
        rows = self.rows(); calls = Counter()
        def option_nll(chunk, zero):
            calls['zero' if zero else 'matched'] += len(chunk)
            return [(0. if (not zero and a == r['target']) or (zero and a == 'up') else 5., 1) for r, a in chunk]
        def generate(chunk, zero):
            return ['Up.' if zero else r['target'].title() + '.' for r in chunk]
        result = ab.individual_evaluation(rows, option_nll, generate, generation_batch=3)
        self.assertEqual(calls, {'matched': 8, 'zero': 4})
        self.assertEqual(result['choice']['matched']['correct'], 4); self.assertEqual(result['generation']['matched']['correct'], 4)
        self.assertEqual(result['choice']['contrasting']['correct'], 0); self.assertEqual(result['generation']['contrasting']['correct'], 0)
        self.assertEqual(result['choice']['zero']['correct'], 2); self.assertEqual(result['generation']['zero']['correct'], 2)

    def test_group_validation_and_generation_metrics(self):
        grows = [{'module': m} for m in ('G1', 'G2', 'G3')]; irows = [{'kind': 'x_direction'}, {'kind': 'player_ball'}]
        report = ab.group_validation(grows, irows, lambda i, individual: float(i + (10 if individual else 0)))
        self.assertEqual(report['new']['G3']['mean_example_token_nll'], 2.); self.assertEqual(report['old']['player_ball']['questions'], 1)
        fake = lambda text, row, form: {'all_facts_correct': text == row['answer'], 'claim_f1': float(text == row['answer'])}
        row = {'qa_id': 'q', 'module': 'G1', 'family': 'f', 'question': 'Q', 'answer': 'A', 'claims': []}
        predictions = [ab.score_generation(dict(row, module=m), 'A', fake, lambda t: t) for m in ('G1', 'G2', 'G3')]
        self.assertEqual(ab.generation_metrics(predictions)['G2']['primary_factual_accuracy'], 1.)


@unittest.skipUnless(HAVE_PLAN, 'plan absent')
class ConfigAndModeTests(unittest.TestCase):
    def test_specs_match_plan_table(self):
        cfg = ab.load_config(ROOT); specs = ab.all_specs(cfg)
        self.assertEqual(sum(s['updates'] for s in specs), 7700)
        self.assertEqual(sum(s['train_qa'] * s['epochs'] for s in specs), 49200)
        for spec, planned in zip(specs, cfg['plan']['alignment']['stages']):
            self.assertEqual((spec['epochs'], spec['effective_batch'], spec['learning_rate'], spec['updates']),
                             (planned['epochs'], planned['effective_batch'], planned['lr'], planned['updates']))
        self.assertEqual([s['per_family'] for s in specs[:5]], [4, 2, 2, 2, 2])
        self.assertEqual(specs[5]['generation_max_tokens'], 256)
        self.assertEqual(cfg['individual_recipe']['evaluation']['generation'], 'greedy max8,thinkingOFF,original word answers')

    def test_default_run_writes_nothing_and_modes_are_explicit(self):
        p = ab.paths(ROOT); existed = {k: v.exists() for k, v in p.items()}
        result = ab.run(ROOT)
        self.assertEqual(result['mode'], 'plan_only_no_side_effects'); self.assertEqual(result['run_name'], bp.RUN_NAME)
        self.assertEqual({k: v.exists() for k, v in p.items()}, existed)
        with self.assertRaises(ValueError):
            ab.run(ROOT, resume=True)
        with self.assertRaises(ValueError):
            ab.run(ROOT, train=True, preflight=True)

    def test_donor_view_changes_only_targets(self):
        rows = [{'sample_id': f's{i}', 'kind': 'x_direction', 'target': t, 'question': 'Q', 'scene_index': i}
                for i, t in enumerate(['a', 'b', 'c'])]
        view = ab.individual_training_targets(rows, [1, 2, 0])
        self.assertEqual([r['target'] for r in view], ['b', 'c', 'a']); self.assertEqual([r['target'] for r in rows], ['a', 'b', 'c'])
        self.assertEqual([r['scene_index'] for r in view], [0, 1, 2]); self.assertEqual([r['correct_target'] for r in view], ['a', 'b', 'c'])
        receipt = ab.target_receipt(rows, [1, 2, 0], 'individual')
        self.assertEqual(receipt[0], {'recipient': 's0', 'donor': 's1', 'target': 'b'})


if __name__ == '__main__':
    unittest.main()
