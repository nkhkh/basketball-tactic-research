"""Strict audit-only provenance overlay; original training locks and models stay intact."""
import argparse
import json
from pathlib import Path

from src.training import b2_preparation as preparation
from src.training import activity_b2_full_pairing as activity
from src.training import b2_study as study


AMENDMENT = study.SUITE + '/recovery/audit_buffer_amendment.json'
ORIGINAL_SOURCE_LOCK_SHA256 = '275630e84b2c5cc733f1e89034c76ba639bb7f04ea828832883b62140d4726cb'
ORIGINAL_EXECUTION_LOCK_SHA256 = 'bc33074b1f4f18b5a1c46c40de5c5f9ad1af2ee02ed8723f5c1c54ea730941c4'
ORIGINAL_OUTER_MANIFEST_SHA256 = 'b7cfd6c93a7ac7b5f6b69665724566649d271f7dd3700662bafe74d5e3566111'
CHANGES = {'src/evaluation/b2_full_pairing_report.py', 'src/training/alignment_b2_full_pairing.py',
           'src/training/b2_study.py', 'tests/test_b2_activity.py'}
ADDITIONS = {'src/evaluation/b2_audit_recovery.py'}


def amendment(root):
    root = Path(root)
    value = study.read(root / AMENDMENT)
    assert value['status'] == 'AUDIT_ONLY_SOURCE_OVERLAY_LOCKED'
    assert value['no_training_or_inference'] is True and value['scientific_scope_unchanged'] is True
    assert set(value['changes']) == CHANGES and set(value['additions']) == ADDITIONS
    anchors = {study.SUITE + '/source_lock.json': ORIGINAL_SOURCE_LOCK_SHA256,
               study.SUITE + '/execution_lock.json': ORIGINAL_EXECUTION_LOCK_SHA256,
               study.SUITE + '/orchestrator_source_hashes.json': ORIGINAL_OUTER_MANIFEST_SHA256}
    for name, expected in anchors.items():
        assert study.file_hash(root / name) == expected, f'Original training lock changed: {name}'
    for name, expected in value['original_locks'].items():
        assert study.file_hash(root / name) == expected, f'Original provenance file changed: {name}'
    for name, entry in value['changes'].items():
        assert study.file_hash(root / entry['archived_original']) == entry['old_sha256'], name
        assert study.file_hash(root / name) == entry['new_sha256'], name
    for name, expected in value['additions'].items():
        assert study.file_hash(root / name) == expected, name
    assert study.file_hash(root / value['preserved_inventory']) == value['preserved_inventory_sha256']
    qa = study.read(root / study.ALIGNMENT / 'complete.json')
    completed = study.read(root / study.ACTIVITY / 'complete.json')
    assert qa['optimizer_updates'] == 7700 and qa['stages'] == 6
    assert completed['status'] == 'training_and_testing_complete_audit_pending'
    assert completed['training_fits'] == 12 and completed['primary_Testing_fits'] == 12
    assert completed['secondary_Testing_fits'] == 3
    return value


def verify_paths(root, hashes, value, include_large=True):
    root = Path(root)
    for name, expected in hashes.items():
        if name in value['changes']:
            change = value['changes'][name]
            assert expected == change['old_sha256'], f'Unexpected original source hash: {name}'
            expected = change['new_sha256']
        if not include_large and (root / name).stat().st_size > preparation.LARGE_FILE_BYTES:
            continue
        if study.file_hash(root / name) != expected:
            raise RuntimeError(f'Locked source/data differs outside approved audit recovery: {name}')


def verify_source_lock(root, include_large=True):
    root = Path(root)
    if not (root / AMENDMENT).exists():
        return preparation.verify_source_lock(root, include_large=include_large)
    value = amendment(root)
    lock = study.read(preparation.paths(root)['source_lock'])
    verify_paths(root, lock['hashes'], value, include_large)
    return lock


def verify_runtime_hashes(root, include_large=True):
    root = Path(root)
    if not (root / AMENDMENT).exists():
        return activity.verify_runtime_hashes(root, include_large=include_large)
    value = amendment(root)
    verify_paths(root, study.read(activity.paths(root)['runtime_hashes']), value, include_large)


def verify_outer_sources(root):
    root = Path(root)
    value = amendment(root)
    hashes = study.read(root / study.SUITE / 'orchestrator_source_hashes.json')
    verify_paths(root, hashes, value)


def verify_preserved(root):
    root = Path(root)
    value = amendment(root)
    hashes = study.read(root / value['preserved_inventory'])
    for name, expected in hashes.items():
        assert study.file_hash(root / name) == expected, f'Completed scientific artifact changed: {name}'
    return len(hashes)


def disclosure(root):
    root = Path(root)
    if not (root / AMENDMENT).exists():
        return ''
    value = amendment(root)
    return ('\n## Audit recovery disclosure\n\n'
            'The original final audit incorrectly treated the fixed `role_one_hot` buffer as a trainable parameter. '
            'The corrected audit requires every trainable parameter to change and every registered buffer to remain unchanged. '
            'All original training/execution locks and all224 completed scientific artifacts were preserved byte-for-byte. '
            'Only CPU auditing/reporting was resumed; no model was retrained, no inference rerun, and no metric, '
            'selection rule or numerical tolerance changed. Original and corrected source hashes are recorded in '
            f'`{AMENDMENT}` (reason: {value["reason"]}).\n')


def finish(root):
    root = Path(root)
    suite = root / study.SUITE
    with study.process_lock(suite):
        if (suite / 'complete.json').exists():
            return study.record_completion(root)
        amendment(root)
        verify_source_lock(root)
        verify_runtime_hashes(root)
        verify_outer_sources(root)
        preserved = verify_preserved(root)
        from src.evaluation.b2_full_pairing_report import report
        study.write(suite / 'live.json', {'status': 'running', 'phase': 'CPU_audit_only_recovery', 'started_utc': study.now()})
        result = report(root, execute=True)
        assert result['status'] == 'PASS'
        assert verify_preserved(root) == preserved
        audit = activity.paths(root)['completion_verification']
        receipt = {'status': 'complete', 'finished_utc': study.now(), 'audit': str(audit.relative_to(root)),
                   'audit_sha256': study.file_hash(audit), 'alignment_updates': 7700, 'activity_fits': 12,
                   'recovery': AMENDMENT, 'recovery_sha256': study.file_hash(root / AMENDMENT),
                   'preserved_scientific_artifacts': preserved, 'recovery_encoder_Qwen_forwards': 0, 'recovery_optimizer_steps': 0}
        study.write(suite / 'complete.json', receipt)
        study.record_completion(root)
        study.update_process_status(root, 'complete_audit_PASS')
        study.write(suite / 'live.json', {'status': 'complete_audit_PASS', 'finished_utc': study.now(), 'audit_only_recovery': True})
        print('B2_AUDIT_RECOVERY_COMPLETE_NO_RETRAINING', flush=True)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--finish', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    result = finish(root) if args.finish else {'status': 'AUDIT_ONLY_RECOVERY_DESCRIBE_NO_WRITES', 'amendment': AMENDMENT}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
