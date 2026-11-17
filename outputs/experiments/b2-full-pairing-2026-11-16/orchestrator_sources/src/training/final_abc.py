"""Final A/B/C suite. No flags describes only; --run explicitly launches experiments."""
import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

from src.training.final_abc_common import (config, locations, read, write, prepare, process_lock,
    verify_preparation, check_deadline, CORRECT, COMPONENT)


def estimate(root):
    """Read previous timing receipts. No benchmarks, model/tensor loads or writes."""
    root = Path(root)
    alignment_path = 'outputs/alignment/alignment-v2-temporal-team-mixed-2026-10-30/preflight.json'
    component_path = f'outputs/classification/{COMPONENT}/preflight.json'
    alignment = read(root / alignment_path)
    component = read(root / component_path)['methods']['unaligned_qwen']
    fb = statistics.median(component['repeat_microbatch_FB_seconds'])
    validation = component['Validation_batch8_seconds']
    updates = epochs = 0
    for seed in (42, 7, 123):
        for budget in (25, 100):
            result = read(root / 'outputs/classification' / CORRECT / 'fits'
                          / f'three-ball-seed{seed}-pct{budget:03d}' / 'results.json')
            updates += result['updates']
            epochs += result['stopped_epoch']
    alignment_training_hours = 12000 * alignment['seconds_per_new_forward_backward_median'] / 3600
    classifier_fb_hours = updates * 2 * fb / 3600
    classifier_validation_hours = epochs * 23 * validation / 3600
    c_qwen_scenes = 9 * (10 * 178 + 83)
    c_forward_hours = c_qwen_scenes / 8 * validation / 3600
    return {'status': 'HISTORICAL_EXTRAPOLATION_NOT_NEW_MEASUREMENT',
            'machine': 'Apple M4 Pro, 24GB unified memory, sequential jobs',
            'historical_sources': [alignment_path, component_path,
                f'outputs/classification/{CORRECT}/fits/three-ball-seed*/results.json'],
            'recorded_seconds': {'alignment_QA_forward_backward': alignment['seconds_per_new_forward_backward_median'],
                                 'Qwen_microbatch4_forward_backward': fb, 'Qwen_batch8_forward': validation},
            'calculation': {'B_alignment_training_only_hours': alignment_training_hours,
                'historical_six_correct_pairing_classifier_updates': updates,
                'historical_six_classifier_epochs': epochs,
                'B_classifier_backward_only_hours_at_historical_epochs': classifier_fb_hours,
                'B_classifier_epoch_validation_hours_at_historical_epochs': classifier_validation_hours,
                'B_classifier_maximum_updates_30_epochs_all_six': 3 * 30 * (math.ceil(140 / 8) + math.ceil(565 / 8)),
                'C_scene_checkpoint_evaluations': 15 * (10 * 178 + 83),
                'C_Qwen_scene_checkpoint_evaluations': c_qwen_scenes,
                'C_Qwen_raw_forward_hours_before_overhead': c_forward_hours},
            'phase_planning_hours': {'A_six_joint_fits': [.25, .75],
                'B_alignment_with_validation_and_750_generation': [2.5, 4.],
                'B_six_joint_classifiers': [3., 5.],
                'primary_and_C_frozen_evaluation': [.75, 1.5],
                'preflights_checkpoints_CPU_audits_reports': [.5, 1.]},
            'full_run_likely_hours': [8., 12.], 'full_run_conservative_reserve_hours': [12., 16.],
            'worst_case_guaranteed': False,
            'uncertainties': ['A ordered head has not been benchmarked',
                'B can converge later than correctly paired classifiers; all six may reach 30 epochs',
                '750 greedy outputs may be longer on a shuffled-alignment model',
                'Disk checkpoints, validation, audits, thermal load and interrupted recovery add time'],
            'deadline_policy': 'No new time cap assumed; optional fixed --max-hours on first --run only. Never reset on resume.',
            'experiment_training_executed_for_estimate': False}


def run(root, resume=False, max_hours=None):
    root = Path(root)
    suite, output, _ = locations(root)
    with process_lock(suite):
        if (suite / 'complete.json').exists():
            raise FileExistsError('Final suite is complete; do not rerun experiments')
        if (suite / 'started.json').exists() and not resume:
            raise FileExistsError('Existing suite requires --run --resume')
        if max_hours is not None:
            if not math.isfinite(max_hours) or max_hours <= 5 / 60:
                raise ValueError('Positive time cap greater than the five-minute safety reserve required')
            if (suite / 'deadline.json').exists():
                if read(suite / 'deadline.json')['max_hours'] != max_hours:
                    raise ValueError('Cannot change/reset an existing deadline')
            elif resume or (suite / 'started.json').exists():
                raise ValueError('Cannot create/reset a deadline on resume')
            else:
                now = time.time()
                write(suite / 'deadline.json', {'started_unix': now, 'max_hours': max_hours,
                      'deadline_unix': now + max_hours * 3600, 'stop_work_unix': now + max_hours * 3600 - 300})
        check_deadline(root)
        runtime = estimate(root)
        if (suite / 'deadline.json').exists() and not (suite / 'started.json').exists():
            available = read(suite / 'deadline.json')['stop_work_unix'] - time.time()
            if available < runtime['full_run_conservative_reserve_hours'][0] * 3600:
                raise RuntimeError('Historical conservative estimate does not fit this cap; no optimizer launched. '
                                   'Do not silently shorten scope or epochs.')
        if not (suite / 'panel_lock.json').exists():
            prepare(root)
        verify_preparation(root)
        if not (suite / 'started.json').exists():
            write(suite / 'started.json', {'started_unix': time.time(), 'protocol': 'A+B+C fixed before inference'})
            write(suite / 'runtime_estimate_at_launch.json', runtime)
        try:
            commands = []
            if not (output / 'ordered_noqwen/complete.json').exists():
                commands.append(['src.training.activity_final_abc', '--method', 'ordered_noqwen', '--train'])
            alignment_output = root / 'outputs/alignment/alignment-final-shuffled-pairing-2026-11-14'
            if not (alignment_output / 'complete.json').exists():
                commands.append(['src.training.alignment_final_pairing', '--train'])
            if not (output / 'shuffled_qwen/complete.json').exists():
                commands.append(['src.training.activity_final_abc', '--method', 'shuffled_qwen', '--train'])
            for command in commands:
                check_deadline(root)
                if resume:
                    command.append('--resume')
                subprocess.run([sys.executable, '-m', *command], cwd=root, check=True)
                verify_preparation(root)
            from src.evaluation.final_abc import lock_selections
            lock_selections(root)
            for phase in ('primary', 'robustness'):
                check_deadline(root)
                if not (output / (phase + '_complete.json')).exists():
                    subprocess.run([sys.executable, '-m', 'src.evaluation.final_abc', '--phase', phase, '--evaluate'],
                                   cwd=root, check=True)
            subprocess.run([sys.executable, '-m', 'src.evaluation.final_abc_report', '--audit'], cwd=root, check=True)
        except (KeyboardInterrupt, subprocess.CalledProcessError) as error:
            write(suite / 'incomplete.json', {'status': 'incomplete', 'reason': str(error),
                  'resume': '--run --resume', 'deadline_reset_allowed': False,
                  'no_partial_subset_or_missing_seed_means_called_complete': True})
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--run', action='store_true')
    modes.add_argument('--prepare', action='store_true', help='Explicit CPU metadata locks only; no inference')
    modes.add_argument('--estimate', action='store_true', help='Read historical timing receipts only')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-hours', type=float)
    args = parser.parse_args(argv)
    if (args.resume or args.max_hours is not None) and not args.run:
        parser.error('--resume/--max-hours require --run')
    root = Path(__file__).resolve().parents[2]
    if args.run:
        run(root, args.resume, args.max_hours)
    elif args.prepare:
        print(json.dumps([str(path) for path in prepare(root)], indent=2))
    elif args.estimate:
        print(json.dumps(estimate(root), indent=2))
    else:
        cfg = config(root)
        print(json.dumps({'mode': 'DESIGNED_NOT_EXECUTED', 'fits': cfg['planned_fits'],
            'A': 'six ordered nine-vector no-Qwen joint fits at 140/565 labels, three seeds',
            'B': '3000 shuffled Training QA four passes, then six Qwen joint fits',
            'C': '15 full-data checkpoints; original178 x ten conditions plus83 secondary real events',
            'default_side_effects': False, 'run_command': 'python -m src.training.final_abc --run'}, indent=2))


if __name__ == '__main__':
    main()
