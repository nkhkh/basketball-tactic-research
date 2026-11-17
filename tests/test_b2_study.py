"""CPU-only orchestration checks, without research-model loading."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.training import b2_study


class TestB2Study(unittest.TestCase):
    def test_default_is_read_only(self):
        with patch.object(b2_study, 'run', side_effect=AssertionError('execution forbidden')):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                b2_study.main([])
        result = json.loads(output.getvalue())
        self.assertEqual(result['status'], 'PLAN_ONLY_NO_SIDE_EFFECTS')
        self.assertEqual(result['alignment_updates'], 7700)
        self.assertEqual(result['new_activity_fits'], 12)

    def test_resume_needs_explicit_execution(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                b2_study.main(['--resume'])

    def test_lock_rejects_duplicate(self):
        with tempfile.TemporaryDirectory() as directory:
            with b2_study.process_lock(directory):
                with self.assertRaises(RuntimeError):
                    with b2_study.process_lock(directory):
                        self.fail('Duplicate lock acquired')

    def test_missing_completion_cannot_be_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, 'not complete'):
                b2_study.record_completion(directory)

    def test_source_tamper_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source.py'
            source.write_text('original\n')
            manifest = root / b2_study.SUITE / 'orchestrator_source_hashes.json'
            b2_study.write(manifest, {'source.py': b2_study.file_hash(source)})
            b2_study.verify_sources(root)
            source.write_text('changed\n')
            with self.assertRaisesRegex(RuntimeError, 'source differs'):
                b2_study.verify_sources(root)

    def test_status_does_not_create_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(b2_study.status(directory)['status'], 'NOT_STARTED')
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_final_recording_is_idempotent_and_detects_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            suite = root / b2_study.SUITE
            activity = root / b2_study.ACTIVITY
            audit = activity / 'completion_verification.json'
            b2_study.write(audit, {'status': 'PASS'})
            b2_study.write(suite / 'orchestrator_source_hashes.json', {})
            report = root / 'B2_FULL_PAIRING_RESULTS.md'
            report.write_text('Audited outcomes\n')
            b2_study.write(suite / 'complete.json', {'status': 'complete',
                  'audit': str(audit.relative_to(root)), 'audit_sha256': b2_study.file_hash(audit)})
            first = b2_study.record_completion(root)
            self.assertEqual(first, b2_study.record_completion(root))
            report.write_text('Altered outcomes\n')
            with self.assertRaisesRegex(RuntimeError, 'final results changed'):
                b2_study.record_completion(root)

    def test_execution_lock_cannot_silently_rehash_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            suite = root / b2_study.SUITE
            source_manifest = suite / 'orchestrator_source_hashes.json'
            b2_study.write(source_manifest, {})
            protocol = root / 'FINAL_B2_FULL_PAIRING_PLAN_2026_11_15.md'
            protocol.write_text('Fixed design\n')
            b2_study.write(suite / 'execution_lock.json', {
                  'source_manifest_sha256': b2_study.file_hash(source_manifest),
                  'protocol_sha256': b2_study.file_hash(protocol)})
            b2_study.verify_execution_lock(root)
            b2_study.write(source_manifest, {'different': 'manifest'})
            with self.assertRaisesRegex(RuntimeError, 'source-manifest hash differs'):
                b2_study.verify_execution_lock(root)

    def test_explicit_prepare_persists_inputs_and_locks(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('src.training.b2_preparation.prepare', return_value={'status': 'prepared'}) as inputs:
                with patch('src.training.b2_preparation.source_lock') as source:
                    with patch.object(b2_study, 'lock_sources') as outer:
                        with patch.object(b2_study, 'activity_static_inputs', return_value=['stable.bin']):
                            result = b2_study.prepare(directory)
            inputs.assert_called_once_with(Path(directory), write=True)
            source.assert_called_once_with(Path(directory), write=True, extra_data=['stable.bin'])
            outer.assert_called_once_with(Path(directory))
            self.assertEqual(result['status'], 'prepared')

    def test_generated_results_report_is_not_a_new_locked_source(self):
        from src.training.b2_preparation import discovered_new_files
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'B2_FULL_PAIRING_RUNBOOK_2026_11_16.md').write_text('Fixed runbook\n')
            before = discovered_new_files(root)
            (root / 'B2_FULL_PAIRING_RESULTS.md').write_text('Generated results\n')
            self.assertEqual(before, discovered_new_files(root))


if __name__ == '__main__':
    unittest.main()
