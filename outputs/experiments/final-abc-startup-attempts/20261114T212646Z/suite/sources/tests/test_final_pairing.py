"""CPU-only checks for Direction B (shuffled answer pairing). No model, Qwen, optimizer or Testing data."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import time
import unittest

import torch

from src.training import alignment_final_pairing as fp

ROOT = Path(__file__).resolve().parents[1]
NAME = 'alignment-final-shuffled-pairing-2026-11-14'
CASE = unittest.TestCase()


def _rows(sizes):
    rows = []
    for stratum, count in enumerate(sizes):
        for key in range(count):
            rows.append({'module': f'G{stratum % 3 + 1}', 'family': f'f{stratum}', 'scene_id': f'scene{stratum}-{key}', 'qa_id': f'q{stratum}-{key}'})
    return rows


def test_donor_map_bijective_within_stratum_deterministic():
    rows = _rows([2, 3, 5, 7])
    first = fp.build_donor_map(rows, 4242)
    assert first == fp.build_donor_map(rows, 4242) and first != fp.build_donor_map(rows, 7)
    assert sorted(first) == list(range(len(rows)))
    for index, donor in enumerate(first):
        assert donor != index and fp.stratum_key(rows[index]) == fp.stratum_key(rows[donor]) and rows[index]['scene_id'] != rows[donor]['scene_id']
    assert fp.verify_donor_map(rows, first)


def test_invalid_donor_maps_are_rejected():
    with CASE.assertRaises(ValueError):
        fp.build_donor_map(_rows([1, 3]), 4242)  
    dup = _rows([2]); dup[1]['scene_id'] = dup[0]['scene_id']
    with CASE.assertRaises(ValueError):
        fp.build_donor_map(dup, 4242)  
    rows = _rows([2, 2])
    for bad in ([0, 1, 2, 3], [1, 0, 0, 2], [2, 3, 0, 1]):  
        with CASE.assertRaises(ValueError):
            fp.verify_donor_map(rows, bad)


def test_structured_claim_agreement():
    def g1(check, window='Middle'):
        return {'module': 'G1', 'family': 'ball_x', 'qa_id': check, 'claims': [{'quantity': 'ball_x', 'window': window, 'target': check}]}
    assert fp.claim_agreement(g1('positive'), g1('positive', 'Later')) == (1, 1)  
    assert fp.claim_agreement(g1('positive'), g1('negative')) == (0, 1)

    def g3(*targets):
        return {'module': 'G3', 'family': 'ball_motion', 'qa_id': 'x',
                'claims': [{'quantity': parameter, 'window': window, 'target': check}
                           for (window, parameter), check in zip([(window, parameter) for window in ('Earlier', 'Middle', 'Later') for parameter in ('ball_x', 'ball_y')], targets)]}
    assert fp.claim_agreement(g3(*'aabbcc'), g3(*'abbbcd')) == (4, 6)
    with CASE.assertRaises(ValueError):
        fp.claim_agreement(g1('positive'), g3(*'aabbcc'))


def test_boundary_and_adam_counter_checks():
    cfg = fp.load_config(ROOT)
    for epoch, pos, updates in ((1, 150, 25), (2, 3000, 1000), (5, 0, 2000), (1, 0, 0)):
        assert fp.validate_boundary({'epoch': epoch, 'position': pos, 'updates': updates}, cfg)
    for epoch, pos, updates in ((1, 150, 26), (1, 151, 25), (5, 6, 2001), (6, 0, 2500), (1, 3006, 501)):
        with CASE.assertRaises(ValueError):
            fp.validate_boundary({'epoch': epoch, 'position': pos, 'updates': updates}, cfg)
    state = {'state': {0: {'step': torch.tensor(25.)}, 1: {'step': torch.tensor(25.)}}}
    assert fp.adam_steps(state) == [25]
    state['state'][1]['step'] = torch.tensor(24.)
    assert fp.adam_steps(state) == [24, 25]


def test_config_parity_owned_paths_and_checkpoint_layout():
    cfg = fp.load_config(ROOT); original = json.loads((ROOT / cfg['original_config']).read_text())
    assert fp.policy_parity(cfg, original) == {}
    assert cfg['run_name'] == NAME != original['run_name'] and cfg['arms'] == ['B'] and cfg['shuffle']['seed'] == 4242
    assert cfg['epochs'] == 4 and cfg['total_updates'] == 2000 and cfg['generation_max_tokens'] == 256
    run_paths = fp.paths(ROOT, cfg)
    assert run_paths['final_checkpoint'] == ROOT / f'outputs/checkpoints/alignment/{NAME}/B/epoch4.pt'
    assert run_paths['out'] == ROOT / f'outputs/alignment/{NAME}'
    fp.assert_owned_paths(ROOT, cfg, run_paths)
    bad = dict(cfg, run_name=cfg['original_run_name'])
    with CASE.assertRaises(ValueError):
        fp.assert_owned_paths(ROOT, bad, fp.paths(ROOT, bad))
    with CASE.assertRaises(ValueError):
        fp.assert_owned_paths(ROOT, cfg, dict(run_paths, saved=ROOT / cfg['warm_checkpoint']))


def test_plan_mode_and_cli_guards_have_no_side_effects():
    run_paths = fp.paths(ROOT)
    before = {key: Path(value).exists() for key, value in run_paths.items()}
    plan = fp.run(ROOT)
    assert plan['mode'] == 'plan_only_no_side_effects' and plan['final_checkpoint'].endswith(f'{NAME}/B/epoch4.pt')
    with CASE.assertRaises(ValueError):
        fp.run(ROOT, resume=True)
    with CASE.assertRaises(SystemExit):
        fp.main(['--resume'])
    with CASE.assertRaises(SystemExit):
        fp.main(['--prepare', '--train'])
    assert {key: Path(value).exists() for key, value in run_paths.items()} == before


def test_deadline_is_optional_enforced_and_never_created():
    tmp = Path(tempfile.mkdtemp()); cfg = {'deadline_file': fp.DEADLINE}
    assert fp.check_deadline(tmp, cfg) is None and not (tmp / fp.DEADLINE).exists()
    donor = tmp / fp.DEADLINE; donor.parent.mkdir(parents=True)
    donor.write_text(json.dumps({'stop_work_unix': 0}))
    with CASE.assertRaises(KeyboardInterrupt):
        fp.check_deadline(tmp, cfg)
    assert json.loads(donor.read_text()) == {'stop_work_unix': 0}
    donor.write_text(json.dumps({'stop_work_unix': time.time() + 3600}))
    assert fp.check_deadline(tmp, cfg)['stop_work_unix'] > time.time()


def test_process_lock_blocks_duplicates():
    tmp = Path(tempfile.mkdtemp())
    with fp.process_lock(tmp):
        with CASE.assertRaises(RuntimeError):
            with fp.process_lock(tmp):
                pass
    with fp.process_lock(tmp):
        pass


def test_real_training_donor_map_and_original_order():
    from src.training.alignment_temporal_team import new_order as original_order
    cfg = fp.load_config(ROOT); rows, _ = fp.read_rows(ROOT, cfg); training = rows['Training']
    donors = fp.build_donor_map(training, cfg['shuffle']['seed'])
    assert donors == fp.build_donor_map(training, cfg['shuffle']['seed'])
    records = fp.donor_records(training, donors); summary = fp.summarize_donors(training, donors, records)
    assert summary['fixed_points'] == 0 and summary['same_history_pairs'] == 0 and summary['bijective']
    assert summary['answer_inventory_preserved_within_every_stratum'] and len(summary['by_stratum']) == 18
    assert summary['total']['rows'] == 3000 and 0 < summary['total']['exact_answer_match'] < 3000
    assert Counter(record['answer'] for record in training) == Counter(training[donor]['answer'] for donor in donors)
    for epoch in range(1, 5):
        assert fp.new_order(training, epoch) == original_order(training, epoch)


def test_prepare_cpu_only_into_temporary_output_and_tamper_detection():
    tmp = Path(tempfile.mkdtemp()); real_out = ROOT / f'outputs/alignment/{NAME}'; existed = real_out.exists()
    loader = torch.load

    def forbidden(*args, **kwargs):
        raise AssertionError('prepare must not torch.load tensors')
    torch.load = forbidden
    try:
        run_paths = fp.prepare(ROOT, output_root=tmp)
        again = fp.prepare(ROOT, output_root=tmp)  
    finally:
        torch.load = loader
    assert run_paths == again and real_out.exists() == existed
    prep = json.loads(Path(run_paths['preparation']).read_text())
    assert prep['status'] == 'PREPARED_CPU_ONLY' and prep['model_loads'] == prep['optimizer_steps'] == 0
    summary = json.loads(Path(run_paths['donor_summary']).read_text())
    assert summary['correctly_paired_scorer_all_facts_correct'] == 3000 and summary['fixed_points'] == 0
    assert 'scorer_all_facts_correct' in summary['total'] and not summary['validation_reassigned']
    donor_map = json.loads(Path(run_paths['donor_map']).read_text())
    assert len(donor_map['donor_index']) == 3000 and donor_map['seed'] == 4242
    cfg = fp.load_config(ROOT); paths = fp.paths(ROOT, cfg, tmp)
    summary_path = paths['donor_summary']; summary['fixed_points'] = 1; summary_path.write_text(json.dumps(summary))
    with CASE.assertRaises(RuntimeError):
        fp._verify_prepared(ROOT, cfg, paths)


def load_tests(loader, standard_tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(check) for name, check in sorted(globals().items())
                              if name.startswith('test_') and callable(check))


if __name__ == '__main__':
    tests = [value for key, value in sorted(globals().items()) if key.startswith('test_')]
    for check in tests:
        check(); print('PASS', check.__name__, flush=True)
    print(f'FINAL_PAIRING_{len(tests)}_CPU_CHECKS_PASS')
