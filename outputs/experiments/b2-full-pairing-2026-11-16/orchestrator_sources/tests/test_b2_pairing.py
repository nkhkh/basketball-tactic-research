"""CPU-only checks for B2 donor maps, reference gate and source manifest. No model, Qwen, optimizer or Testing data.

Run: .venv/bin/python -m unittest tests.test_b2_pairing
Real-artifact tests are read-only and skip when the historical outputs are absent.
"""
from copy import deepcopy
import json
from pathlib import Path
import random
import tempfile
import time
import unittest

from src.training import b2_preparation as bp

ROOT = Path(__file__).resolve().parents[1]
HAVE_DATA = (ROOT / 'outputs/alignment' / bp.INDIVIDUAL_RUN / 'stage5/selection.json').exists()


def individual_rows(per_answer=3, keys=('x:A1', 'x:A2'), kinds=('x_direction',), answers=('toward', 'away', 'unchanged')):
    rows = []
    for kind in kinds:
        for key in keys:
            for answer in answers:
                for k in range(per_answer):
                    rows.append({'kind': kind, 'key': f'{kind}:{key}', 'question': f'Q {kind} {key}', 'target': answer,
                                 'options': list(answers), 'sample_id': f'{kind}-{key}-{answer}-{k}', 'game_id': str(k % 2)})
    return rows


def g1(qa, target, window='Middle', scene=None, family='ball_x'):
    return {'module': 'G1', 'family': family, 'qa_id': qa, 'scene_id': scene or qa, 'game_id': '1', 'question': f'{window} {family}',
            'answer': f'The Ball moves {target}.', 'pattern': target,
            'claims': [{'quantity': family, 'window': window, 'target': target}]}


def g3(qa, targets, scene=None):
    claims = [{'quantity': 'ball_x', 'window': w, 'target': t} for w, t in zip(('Earlier', 'Middle', 'Later'), targets)]
    return {'module': 'G3', 'family': 'ball_motion', 'qa_id': qa, 'scene_id': scene or qa, 'game_id': '1', 'question': 'seq',
            'answer': ' '.join(targets), 'pattern': '|'.join(targets), 'claims': claims}


def fake_scorer(answer, row, form):
    """All facts correct iff the donor answer text equals the recipient's own answer (stand-in for the real scorer)."""
    ok = answer == row['answer']
    return {'all_facts_correct': ok, 'correct_claims': len(row['claims']) if ok else 0, 'claim_f1': 1.0 if ok else 0.0}


class MatchingTests(unittest.TestCase):
    def test_complete_matching_is_deterministic_bijective_and_eligible(self):
        rows = individual_rows(per_answer=4)
        eligible = bp.individual_eligible(rows)
        first = bp.build_donor_map(rows, bp.individual_stratum, eligible, 'sample_id', 4242)
        self.assertEqual(first, bp.build_donor_map(rows, bp.individual_stratum, eligible, 'sample_id', 4242))
        self.assertNotEqual(first, bp.build_donor_map(rows, bp.individual_stratum, eligible, 'sample_id', 7))
        self.assertEqual(sorted(first), list(range(len(rows))))
        self.assertTrue(bp.verify_donor_map(rows, first, bp.individual_stratum, eligible))
        for i, j in enumerate(first):
            self.assertEqual(rows[i]['key'], rows[j]['key']); self.assertNotEqual(rows[i]['target'], rows[j]['target'])
        # inventory per stratum preserved
        for key in {r['key'] for r in rows}:
            idx = [i for i, r in enumerate(rows) if r['key'] == key]
            self.assertEqual(sorted(rows[i]['target'] for i in idx), sorted(rows[first[i]]['target'] for i in idx))

    def test_matching_is_independent_of_input_row_order(self):
        rows = individual_rows(per_answer=3); shuffled = rows[:]; random.Random(1).shuffle(shuffled)
        eligible = bp.individual_eligible(rows); e2 = bp.individual_eligible(shuffled)
        a = bp.build_donor_map(rows, bp.individual_stratum, eligible, 'sample_id', 4242)
        b = bp.build_donor_map(shuffled, bp.individual_stratum, e2, 'sample_id', 4242)
        self.assertEqual({rows[i]['sample_id']: rows[j]['sample_id'] for i, j in enumerate(a)},
                         {shuffled[i]['sample_id']: shuffled[j]['sample_id'] for i, j in enumerate(b)})

    def test_infeasible_matching_stops_instead_of_relaxing(self):
        # One answer holds more than half of the stratum: no complete incompatible matching exists.
        rows = individual_rows(per_answer=1, keys=('k',), answers=('toward',)) * 1
        rows = [dict(r, sample_id=f'{r["sample_id"]}-{n}') for n, r in enumerate(rows * 3)] + \
               [dict(individual_rows(per_answer=1, keys=('k',), answers=('away',))[0], sample_id='away-0')]
        with self.assertRaises(RuntimeError):
            bp.build_donor_map(rows, bp.individual_stratum, bp.individual_eligible(rows), 'sample_id', 4242)

    def test_verify_rejects_invalid_maps(self):
        rows = individual_rows(per_answer=1, keys=('k',)); eligible = bp.individual_eligible(rows)
        good = bp.build_donor_map(rows, bp.individual_stratum, eligible, 'sample_id', 4242)
        for bad in ([0, 1, 2], [good[0], good[0], good[2]], [1, 0, 2]):
            if bad == good:
                continue
            with self.assertRaises(ValueError):
                bp.verify_donor_map(rows, bad, bp.individual_stratum, eligible)
        same_history = deepcopy(rows); same_history[1]['sample_id'] = same_history[0]['sample_id']
        self.assertFalse(bp.individual_eligible(same_history)(0, 1))
        cross = deepcopy(rows); cross[1]['question'] = 'other'
        self.assertFalse(bp.individual_eligible(cross)(0, 1))

    def test_cumulative_donor_availability(self):
        rows = []
        for f in bp.INDIVIDUAL_FAMILIES:
            rows += [dict(r, kind=f, sample_id=f'{f}-{r["sample_id"]}') for r in individual_rows(per_answer=50, keys=('a', 'b', 'c', 'd'))]
        self.assertEqual(len(rows), 3000)
        donors = bp.individual_donors(rows, 4242)
        self.assertTrue(bp.verify_cumulative_individual(rows, donors))
        leaked = donors[:]; leaked[0], leaked[700] = leaked[700], leaked[0]
        with self.assertRaises(ValueError):
            bp.verify_cumulative_individual(rows, leaked)


class GroupEligibilityTests(unittest.TestCase):
    def test_g1_keys_by_quantity_and_requires_disagreement(self):
        scorer = bp.CachedScorer(fake_scorer)
        rows = [g1('a', 'positive'), g1('b', 'positive', 'Later'), g1('c', 'negative')]
        eligible = bp.group_eligible(rows, scorer)
        self.assertEqual(bp.claim_agreement(rows[0], rows[1]), (1, 1))
        self.assertFalse(eligible(0, 1))
        self.assertTrue(eligible(0, 2))
        same_scene = [g1('a', 'positive'), g1('b', 'negative', scene='a')]
        self.assertFalse(bp.group_eligible(same_scene, scorer)(0, 1))

    def test_g3_partial_agreement_allowed_complete_agreement_rejected(self):
        scorer = bp.CachedScorer(fake_scorer)
        rows = [g3('a', ['up', 'up', 'down']), g3('b', ['up', 'down', 'down']), g3('c', ['up', 'up', 'down'])]
        rows[2]['answer'] = 'reworded but same facts'
        eligible = bp.group_eligible(rows, scorer)
        self.assertEqual(bp.claim_agreement(rows[0], rows[1]), (2, 3))
        self.assertTrue(eligible(0, 1))
        self.assertFalse(eligible(0, 2))

    def test_scorer_veto_and_cache(self):
        calls = []
        def strict(answer, row, form):
            calls.append(answer); return {'all_facts_correct': True, 'correct_claims': 1, 'claim_f1': 1.0}
        scorer = bp.CachedScorer(strict); rows = [g1('a', 'positive'), g1('c', 'negative'), g1('d', 'negative')]
        self.assertFalse(bp.group_eligible(rows, scorer)(0, 1))
        bp.group_eligible(rows, scorer)(0, 2)
        self.assertEqual(len(calls), 1)


class LockAndManifestTests(unittest.TestCase):
    def test_write_once_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'x.json'
            self.assertTrue(bp.write_once(path, {'a': 1})); self.assertFalse(bp.write_once(path, {'a': 1}))
            with self.assertRaises(RuntimeError):
                bp.write_once(path, {'a': 2})
            self.assertEqual(bp.read(path), {'a': 1})

    def test_deadline_is_read_only_and_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.assertIsNone(bp.check_deadline(root)); self.assertFalse((root / bp.SUITE).exists())
            (root / bp.SUITE).mkdir(parents=True)
            bp.write(root / bp.SUITE / 'deadline.json', {'stop_work_unix': time.time() + 3600})
            before = (root / bp.SUITE / 'deadline.json').read_bytes()
            self.assertIsNotNone(bp.check_deadline(root)); self.assertEqual(before, (root / bp.SUITE / 'deadline.json').read_bytes())
            bp.write(root / bp.SUITE / 'deadline.json', {'stop_work_unix': time.time() - 1})
            with self.assertRaises(KeyboardInterrupt):
                bp.check_deadline(root)

    def test_process_lock_excludes_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            with bp.process_lock(tmp):
                with self.assertRaises(RuntimeError):
                    with bp.process_lock(tmp):
                        pass
            with bp.process_lock(tmp):
                pass

    def test_execution_lock_requirements_are_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); p = bp.paths(root)
            for key in ('source_lock', 'preparation'):
                bp.write(p[key], {'k': key})
            bp.write(p['out'] / 'preflight.json', {'passed': True})
            with self.assertRaises(FileNotFoundError):
                bp.verify_execution_lock(root)
            bp.write(p['execution_lock'], bp.execution_lock_requirements(root))
            self.assertEqual(bp.verify_execution_lock(root)['status'], 'LOCKED_BEFORE_OPTIMIZER')
            bp.write(p['preparation'], {'k': 'changed'})
            with self.assertRaises(RuntimeError):
                bp.verify_execution_lock(root)

    def test_paths_are_pure_and_named_for_this_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = bp.paths(Path(tmp)); self.assertFalse(any(Path(tmp).iterdir()))
            self.assertEqual(p['out'].name, bp.RUN_NAME); self.assertEqual(p['activity_out'].name, bp.ACTIVITY_RUN_NAME)
            self.assertTrue(str(p['suite']).endswith(bp.SUITE))

    def test_imports_resolve_relative_and_absolute(self):
        found = bp._imports(ROOT, 'src/data/movement_pairs.py')
        self.assertIn('src/data/preparation.py', found); self.assertIn('src/data/window_audit.py', found)


@unittest.skipUnless(HAVE_DATA, 'historical artifacts absent')
class RealArtifactTests(unittest.TestCase):
    """Read-only checks on the real Training QA and references (CPU; no writes)."""

    @classmethod
    def setUpClass(cls):
        cls.rows = bp.individual_rows(ROOT); cls.grows, _ = bp.group_rows(ROOT)
        cls.originals = (deepcopy(cls.rows), deepcopy(cls.grows))
        cls.scorer = bp.CachedScorer()
        cls.idonors = bp.individual_donors(cls.rows['Training'], 4242)
        cls.gdonors = bp.group_donors(cls.grows['Training'], 4242, cls.scorer)

    def test_plan_parity_and_counts(self):
        self.assertEqual(bp.policy_parity(ROOT), [])
        self.assertEqual(len({bp.individual_stratum(r) for r in self.rows['Training']}), 57)
        self.assertEqual(len({bp.group_stratum(r) for r in self.grows['Training']}), 18)

    def test_individual_map_properties(self):
        rows, donors = self.rows['Training'], self.idonors
        summary = bp.summarize_individual(rows, donors)
        self.assertEqual(summary['complete_answer_incompatibility_rate'], 1.0)
        self.assertTrue(summary['inventory_preserved_every_stratum']); self.assertEqual(summary['same_history_pairs'], 0)
        self.assertTrue(bp.verify_cumulative_individual(rows, donors))
        swap = [r['swap_index'] for r in rows]
        self.assertNotEqual(donors, swap)
        self.assertEqual(donors, bp.individual_donors(rows, 4242))

    def test_group_map_properties(self):
        rows, donors = self.grows['Training'], self.gdonors
        records = bp.group_records(rows, donors, self.scorer); summary = bp.summarize_group(rows, donors, records)
        self.assertEqual(summary['complete_answer_incompatibility_rate'], 1.0)
        self.assertEqual(summary['total']['scorer_all_facts_correct'], 0); self.assertEqual(summary['total']['pattern_match'], 0)
        self.assertTrue(summary['inventory_preserved_every_stratum']); self.assertEqual(summary['same_history_pairs'], 0)
        self.assertGreater(summary['by_module']['G3']['residual_facts_matched'], 0)
        self.assertEqual(summary['by_module']['G1']['residual_facts_matched'], 0)

    def test_rows_and_validation_unchanged(self):
        self.assertEqual((self.rows, self.grows), self.originals)
        from src.training.alignment_b2_full_pairing import individual_training_targets, stage_training_records
        targets = individual_training_targets(self.rows['Training'], self.idonors)
        for r, t in zip(self.rows['Training'], targets):
            for key in ('question', 'key', 'kind', 'objects', 'sample_id', 'scene_index', 'swap_index', 'input_xy'):
                self.assertEqual(r[key], t[key])
            self.assertNotEqual(r['target'], t['target'])
        for stage in range(1, 6):
            self.assertEqual(len(stage_training_records(targets, stage)), 600 * stage)
        self.assertEqual(self.rows, self.originals[0])

    def test_references_fresh_and_orders(self):
        lock = bp.reference_lock(ROOT); self.assertTrue(bp.verify_reference_lock(ROOT, lock))
        self.assertEqual(lock['files'][f'outputs/checkpoints/alignment/{bp.GROUP_RUN}/B/epoch4.pt'], bp.CORRECT_GROUP_SHA256)
        fresh = bp.fresh_equivalence(ROOT)
        self.assertTrue(fresh['tensor_equal']); self.assertFalse(fresh['files_byte_identical'])
        orders = bp.saved_recipient_orders(ROOT, self.rows)
        self.assertTrue(all(all(v) for v in orders.values()))

    def test_source_manifest_covers_new_historical_and_data(self):
        manifest = bp.source_manifest(ROOT)
        for path in ('src/training/b2_preparation.py', 'src/training/alignment_b2_full_pairing.py', bp.PLAN, bp.PROTOCOL_DOC,
                     'src/models/temporal_team_language.py', 'src/data/preparation.py', bp.INDIVIDUAL_CONFIG, bp.GROUP_CONFIG):
            self.assertIn(path, manifest['code'] + manifest['data'])
        self.assertTrue(any(p.endswith('model-00001-of-00002.safetensors') for p in manifest['data']))
        self.assertIn(f'outputs/checkpoints/alignment/{bp.INDIVIDUAL_RUN}/fresh-initial.pt', manifest['data'])

    def test_prepare_and_source_lock_write_once_into_isolated_outputs(self):
        original = bp.paths
        with tempfile.TemporaryDirectory() as tmp:
            bp.paths = lambda root: {k: Path(tmp) / Path(v).relative_to(ROOT.resolve()) for k, v in original(ROOT.resolve()).items()}
            try:
                bp.prepare(ROOT, write=True); p = bp.paths(ROOT)
                for key in ('protocol', 'donor_individual', 'donor_group', 'donor_summary', 'reference_lock', 'parity', 'preparation'):
                    self.assertTrue(p[key].exists(), key)
                bp.prepare(ROOT, write=True)
                prep, idonors, gdonors = bp.verify_preparation(ROOT)
                self.assertEqual((idonors, gdonors), (self.idonors, self.gdonors)); self.assertEqual(prep['optimizer_steps'], 0)
                lock = bp.source_lock(ROOT, write=True)
                self.assertTrue((p['source_snapshots'] / 'src/training/b2_preparation.py').exists())
                self.assertEqual(bp.verify_source_lock(ROOT, require_same_manifest=True)['hashes'], lock['hashes'])
                tampered = bp.read(p['donor_group']); tampered['donor_index'][0], tampered['donor_index'][1] = \
                    tampered['donor_index'][1], tampered['donor_index'][0]
                bp.write(p['donor_group'], tampered)
                with self.assertRaises(RuntimeError):
                    bp.verify_preparation(ROOT)
            finally:
                bp.paths = original

    def test_runtime_config_documents_override_without_mutating_plan(self):
        before = (ROOT / bp.PLAN).read_bytes(); cfg = bp.runtime_config(ROOT)
        self.assertEqual(cfg['run_name'], bp.RUN_NAME); self.assertEqual(cfg['plan']['proposed_run_name'], bp.PLAN_PROPOSED_RUN_NAME)
        self.assertTrue(cfg['name_override']['plan_file_unchanged']); self.assertEqual(before, (ROOT / bp.PLAN).read_bytes())


if __name__ == '__main__':
    unittest.main()
