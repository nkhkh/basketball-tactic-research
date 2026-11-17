"""Explicit, resumable orchestration for the authorized full-history B2 study."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback


SUITE = 'outputs/experiments/b2-full-pairing-2026-11-16'
ALIGNMENT = 'outputs/alignment/alignment-b2-full-pairing-2026-11-16'
ACTIVITY = 'outputs/classification/activity-b2-full-pairing-2026-11-16'
PLAN = 'configs/alignment_b2_full_pairing_2026_11_15_plan.json'
RUNBOOK = 'B2_FULL_PAIRING_RUNBOOK_2026_11_16.md'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def process_lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'orchestrator.lock').open('a') as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('B2 orchestration is already running; do not start a duplicate') from error
        try:
            yield
        finally:
            fcntl.flock(guard, fcntl.LOCK_UN)


def source_files(root):
    root = Path(root)
    paths = {PLAN, RUNBOOK, 'FINAL_B2_FULL_PAIRING_PLAN_2026_11_15.md'}
    for directory in ('src', 'configs'):
        paths.update(str(path.relative_to(root)) for path in (root / directory).rglob('*')
                     if path.is_file() and path.suffix in ('.py', '.json'))
    paths.update(str(path.relative_to(root)) for path in (root / 'tests').glob('test_b2*.py'))
    return sorted(paths)


def lock_sources(root):
    root = Path(root)
    suite = root / SUITE
    hashes = {name: file_hash(root / name) for name in source_files(root)}
    destination = suite / 'orchestrator_source_hashes.json'
    if destination.exists():
        if read(destination) != hashes:
            raise RuntimeError('B2 source manifest changed; preserve provenance before any recovery patch')
    else:
        write(destination, hashes)
        for name in hashes:
            destination_file = suite / 'orchestrator_sources' / name
            destination_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, destination_file)
    return hashes


def verify_sources(root):
    root = Path(root)
    if (root / SUITE / 'recovery/audit_buffer_amendment.json').exists():
        from src.evaluation.b2_audit_recovery import verify_outer_sources
        return verify_outer_sources(root)
    path = root / SUITE / 'orchestrator_source_hashes.json'
    if not path.exists():
        raise RuntimeError('B2 has no source lock')
    for name, expected in read(path).items():
        if file_hash(root / name) != expected:
            raise RuntimeError(f'B2 locked source differs: {name}')


def check_deadline(root):
    path = Path(root) / SUITE / 'deadline.json'
    if path.exists() and time.time() >= read(path)['stop_work_unix']:
        raise KeyboardInterrupt('Existing B2 absolute deadline reached; never reset it')


def update_process_status(root, value):
    path = Path(root) / SUITE / 'active_process.json'
    if path.exists():
        existing = read(path)
        write(path, {**existing, 'status': value, 'status_updated_utc': now()})


def verify_execution_lock(root):
    root = Path(root)
    suite = root / SUITE
    lock = read(suite / 'execution_lock.json')
    if lock['source_manifest_sha256'] != file_hash(suite / 'orchestrator_source_hashes.json'):
        raise RuntimeError('B2 execution source-manifest hash differs')
    if lock['protocol_sha256'] != file_hash(root / 'FINAL_B2_FULL_PAIRING_PLAN_2026_11_15.md'):
        raise RuntimeError('B2 execution protocol hash differs')


def describe(root):
    return {'status': 'PLAN_ONLY_NO_SIDE_EFFECTS', 'alignment_updates': 7700,
            'alignment_presentations': 49200, 'new_activity_fits': 12,
            'alignment': ALIGNMENT, 'activity': ACTIVITY, 'suite': SUITE,
            'estimated_hours': [12, 18], 'new_time_cap': None,
            'run_command': '.venv/bin/python -u -m src.training.b2_study --run'}


def status(root):
    root = Path(root)
    suite = root / SUITE
    result = describe(root)
    result['status'] = 'NOT_STARTED'
    for name in ('complete', 'incomplete', 'live', 'active_process'):
        path = suite / (name + '.json')
        if path.exists():
            result[name] = read(path)
    if 'complete' in result:
        result['status'] = 'COMPLETE_REQUIRES_HASH_VERIFICATION'
    elif 'live' in result:
        result['status'] = 'VERIFY_ACTUAL_PROCESS_AND_LOCKS'
    return result


def prepare(root):
    from src.training.b2_preparation import prepare as prepare_inputs
    from src.training.b2_preparation import source_lock
    root = Path(root)
    source_lock(root, write=True, extra_data=activity_static_inputs(root))
    result = prepare_inputs(root, write=True)
    lock_sources(root)
    write(root / SUITE / 'authorization.json', {
        'date_local': '2026-11-16', 'instruction': 'User authorized full designed B2, 90-minute checks and final result recording',
        'runbook': RUNBOOK, 'scope': 'Original B2 design, no new conditions, downloads or publication',
        'no_new_time_cap': True, 'recorded_utc': now()})
    return result


def activity_static_inputs(root):
    from src.training import activity_b2_full_pairing as activity
    root = Path(root)
    joint = root / 'outputs/classification' / activity.JOINT_STUDY
    data_preparation = read(joint / 'preparation.json')
    required = {data_preparation['data_cache'], activity.DATA_MANIFEST, activity.ABC_PANEL,
                activity.FROZEN_REFERENCE_TRAINING_FEATURES, activity.JOINT_REFERENCE_INITIAL_FEATURES,
                activity.FROZEN_REFERENCE_TESTING_FEATURES, 'configs/activity_v1.json',
                'configs/activity_temporal_team_finetuning.json',
                'data/processed/two_second_v1/188630.jsonl.gz',
                'data/processed/two_second_v1/191313.jsonl.gz'}
    for name in ('preparation.json', 'subsets.json', 'execution_protocol.json', 'Testing_selection.json'):
        required.add(str((joint / name).relative_to(root)))
    for study, name in ((activity.FROZEN_STUDY, 'protocol.json'), (activity.NETS_STUDY, 'execution_protocol.json')):
        required.add(f'outputs/classification/{study}/{name}')
    for spec in activity.schedule():
        study, fit = spec['reference_study'], spec['reference_fit_id']
        for name in ('results.json', 'Testing.json'):
            required.add(f'outputs/classification/{study}/fits/{fit}/{name}')
        for name in ('initial.pt', 'best.pt', 'last.pt', 'evaluation.pt', 'Testing.pt'):
            required.add(f'outputs/checkpoints/classification/{study}/fits/{fit}/{name}')
        if spec['mode'] == 'joint' and spec['pct'] == 100:
            for panel in ('original', 'secondary83'):
                required.add(f'outputs/classification/{activity.ABC_STUDY}/robustness/{fit}/{panel}.json')
                required.add(f'outputs/checkpoints/classification/{activity.ABC_STUDY}/robustness/{fit}/{panel}.pt')
    for name in required:
        if not (root / name).is_file():
            raise FileNotFoundError(f'B2 activity reference/input is missing: {name}')
    return sorted(required)


def call(root, module, *arguments):
    root = Path(root)
    verify_sources(root)
    check_deadline(root)
    command = [sys.executable, '-u', '-m', module, *arguments]
    write(root / SUITE / 'live.json', {'status': 'running', 'phase': module,
          'arguments': list(arguments), 'started_utc': now(), 'parent_pid': os.getpid()})
    print('B2_PHASE', json.dumps(command), flush=True)
    environment = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    subprocess.run(command, cwd=root, env=environment, check=True)
    verify_sources(root)


def record_completion(root):
    root = Path(root)
    suite = root / SUITE
    if not (suite / 'complete.json').exists():
        raise RuntimeError('B2 is not complete; do not record unfinished results as final')
    with (suite / 'recording.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        try:
            return _record_completion(root)
        finally:
            fcntl.flock(guard, fcntl.LOCK_UN)


def _record_completion(root):
    root = Path(root)
    suite = root / SUITE
    receipt = suite / 'complete.json'
    if not receipt.exists():
        raise RuntimeError('B2 is not complete; do not record unfinished results as final')
    complete = read(receipt)
    audit = root / complete['audit']
    if file_hash(audit) != complete['audit_sha256']:
        raise RuntimeError('Final B2 audit hash differs')
    verify_sources(root)
    report = root / 'B2_FULL_PAIRING_RESULTS.md'
    if not report.exists():
        raise RuntimeError('Final B2 plain-English results report is missing')
    artifact_hashes = {str(path.relative_to(root)): file_hash(path)
                       for path in (root / ACTIVITY).rglob('*')
                       if path.is_file() and path.suffix in ('.csv', '.json')
                       and path.name not in ('live.json', 'active_process.json')}
    artifact_hashes[str(report.relative_to(root))] = file_hash(report)
    record = suite / 'finalization_record.json'
    payload = {'status': 'final_results_recorded', 'complete_sha256': file_hash(receipt),
               'audit': complete['audit'], 'audit_sha256': complete['audit_sha256'],
               'report': str(report.relative_to(root)), 'artifacts': artifact_hashes,
               'metrics': 'macro-F1, per-class precision/recall/F1, balanced accuracy, accuracy, confusion, per-game, each seed',
               'scope_preserved': True}
    if record.exists():
        if read(record) != payload:
            raise RuntimeError('Previously recorded final results changed')
    else:
        write(record, payload)
    return payload


def run(root, resume=False, preflight_only=False):
    root = Path(root)
    suite = root / SUITE
    if resume and (suite / 'recovery/audit_buffer_amendment.json').exists():
        from src.evaluation.b2_audit_recovery import finish
        return finish(root)
    with process_lock(suite):
        if (suite / 'complete.json').exists():
            record_completion(root)
            return {'status': 'already_complete_no_rerun'}
        if (suite / 'started.json').exists() and not resume:
            raise RuntimeError('B2 already started; explicit --run --resume is required')
        try:
            if not (suite / 'orchestrator_source_hashes.json').exists():
                prepare(root)
            verify_sources(root)
            from src.training.b2_preparation import verify_source_lock
            verify_source_lock(root, require_same_manifest=True)
            check_deadline(root)
            if not (suite / 'execution_lock.json').exists():
                call(root, 'src.training.alignment_b2_full_pairing', '--preflight')
                if preflight_only:
                    return {'status': 'preflight_only_no_training'}
                from src.training.b2_preparation import execution_lock_requirements
                write(suite / 'execution_lock.json', {**execution_lock_requirements(root), 'created_utc': now(),
                      'source_manifest_sha256': file_hash(suite / 'orchestrator_source_hashes.json'),
                      'protocol_sha256': file_hash(root / 'FINAL_B2_FULL_PAIRING_PLAN_2026_11_15.md'),
                      'authorization': 'Full B2 run authorized 2026-11-16; no additional time cap'})
            elif preflight_only:
                return {'status': 'existing_execution_lock_no_training'}
            verify_execution_lock(root)
            if not (suite / 'started.json').exists():
                write(suite / 'started.json', {'started_utc': now(), 'started_unix': time.time(),
                      'alignment_updates': 7700, 'activity_fits': 12, 'deadline_reset_allowed': False})
            if not (root / ALIGNMENT / 'complete.json').exists():
                alignment_extra = ['--resume'] if resume and (root / ALIGNMENT / 'started.json').exists() else []
                call(root, 'src.training.alignment_b2_full_pairing', '--train', *alignment_extra)
            call(root, 'src.training.alignment_b2_full_pairing', '--audit')
            qa_audit = root / ALIGNMENT / 'audit.json'
            if not qa_audit.exists() or read(qa_audit).get('status') != 'PASS':
                raise RuntimeError('Independent B2 QA audit failed; activity fitting may not start')
            if not (root / ACTIVITY / 'complete.json').exists():
                activity_extra = ['--resume'] if resume and (root / ACTIVITY / 'execution_lock.json').exists() else []
                call(root, 'src.training.activity_b2_full_pairing', '--train', *activity_extra)
            call(root, 'src.evaluation.b2_full_pairing_report', '--audit')
            audit = root / ACTIVITY / 'completion_verification.json'
            if not audit.exists():
                raise RuntimeError('Independent B2 completion audit receipt is absent')
            verification = read(audit)
            if verification.get('status') not in ('passed', 'PASS', 'complete', 'PASS_ALL_CHECKS') and verification.get('passed') is not True:
                raise RuntimeError('Independent B2 completion audit did not pass')
            write(suite / 'complete.json', {'status': 'complete', 'finished_utc': now(),
                  'audit': str(audit.relative_to(root)), 'audit_sha256': file_hash(audit),
                  'alignment_updates': 7700, 'activity_fits': 12})
            write(suite / 'live.json', {'status': 'complete_audit_PASS', 'finished_utc': now()})
            record_completion(root)
            update_process_status(root, 'complete_audit_PASS')
            print('B2_SUITE_COMPLETE_AUDIT_PASS', flush=True)
        except BaseException as error:
            write(suite / 'incomplete.json', {'status': 'incomplete', 'time_utc': now(),
                  'error': repr(error), 'traceback': traceback.format_exc(),
                  'resume': '.venv/bin/python -u -m src.training.b2_study --run --resume',
                  'no_scope_changes_or_deadline_reset': True})
            update_process_status(root, 'stopped_exception_requires_diagnosis')
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for name in ('run', 'prepare', 'preflight', 'status', 'record-completion'):
        modes.add_argument('--' + name, action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.resume and not args.run:
        parser.error('--resume requires --run')
    root = Path(__file__).resolve().parents[2]
    if args.run or args.preflight:
        result = run(root, resume=args.resume, preflight_only=args.preflight)
    elif args.prepare:
        result = prepare(root)
    elif args.status:
        result = status(root)
    elif args.record_completion:
        result = record_completion(root)
    else:
        result = describe(root)
    print(json.dumps(result, indent=2, default=str))


if __name__ == '__main__':
    main()
