# Authorized B2 full-history pairing run — 16 November 2026

## Authority and fixed scope

The user authorized the full B2 design on 16 November 2026: start the run, schedule agent checks 90 minutes apart, and arrange final results recording. This supersedes the historical design's no-launch/no-scheduling status, but changes no scientific condition. The original design/config remain historical records, not rewritten as though authorization existed earlier.

Read `AGENTS.md`, `FINAL_B2_FULL_PAIRING_PLAN_2026_11_15.md`, the original design config, this runbook, and any B2 recovery amendments before acting. Preserve the completed A/B/C experiments byte-for-byte. No new data/models, provider contact, commits, pushes or publication are authorized.

Actual execution names use the authorization date:

- Suite: `outputs/experiments/b2-full-pairing-2026-11-16/`.
- QA: `outputs/alignment/alignment-b2-full-pairing-2026-11-16/`.
- Activity: `outputs/classification/activity-b2-full-pairing-2026-11-16/`.
- Tensors: corresponding alignment/classification directories under ignored `outputs/checkpoints/`.
- Final report: `B2_FULL_PAIRING_RESULTS.md`.

## Required order

1. Implement and pass focused CPU tests; verify compatible historical correct references; construct and verify fixed incompatible-answer donor maps for all individual and group QA.
2. Prepare immutable reference/data/source locks. Preflight on the local MPS device without an optimizer step; do not download a model.
3. Run five individual QA stages and the group QA stage from the original untrained projector, continuing only B2's own checkpoints. Total 7,700 updates, 49,200 presentations. Fixed-final QA checkpoints.
4. Evaluate correctly paired Validation QA throughout, preserving the original diagnostics and final group generations.
5. Fit six frozen heads and six joint classifiers on the original 140/565 subsets × seeds 42/7/123. Keep Qwen frozen, labels correct, and original BACC-based checkpoint selection despite the F1-focused reporting.
6. Lock all 12 new selections before new Testing. Score original178 for all12 and secondary83 only for the three full-budget joint fits. No new C transformations.
7. Independently audit on CPU; generate per-class precision/recall/F1, macro-F1, accuracy, balanced accuracy, confusion, per-game and paired-seed reports; write completion and finalization receipts only after PASS.

The primary estimand is correct-pair minus B2 mean joint-mode macro-F1 at565 labels on original178. Report every seed, both budgets and both trainability modes. No unfavorable seed is dropped; no extra corruption seeds are searched. Testing is development-informed, with two games, not new-game confirmation. Deliberately wrong QA is negative supervision, not a neutral no-training baseline.

## Commands

No flags describes the plan and writes nothing:

` .venv/bin/python -m src.training.b2_study `

Explicit CPU preparation: `.venv/bin/python -m src.training.b2_study --prepare`.

Explicit no-optimizer MPS preflight: `.venv/bin/python -u -m src.training.b2_study --preflight`.

Authorized execution: `caffeinate -i .venv/bin/python -u -m src.training.b2_study --run`.

Recovery only after interruption and integrity checks: `caffeinate -i .venv/bin/python -u -m src.training.b2_study --run --resume`.

Metadata-only status: `.venv/bin/python -m src.training.b2_study --status`.

Idempotent final recording after verified completion: `.venv/bin/python -m src.training.b2_study --record-completion`.

Launch detached with `stdin=DEVNULL`, durable stdout/stderr, `start_new_session=True`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `TOKENIZERS_PARALLELISM=false`. Record PID, exact command, time and log in suite `active_process.json`. Verify actual saved updates and optimizer counters before claiming that training is underway. Keep only one MPS experiment active.

## Status and recovery checks

The user asked for recurring 90-minute agent checks, not a continuous inference watcher. Scheduled-task IDs, next times and lifecycle instructions live in suite `agent_schedule.json`, outside scientific source locks. Do not discover a scheduled task by listing tasks during its own scheduled run; read that file and use its explicit ID.

At every check inspect actual process command/ancestry, held orchestrator/QA/activity locks, checkpoint and log timestamps, durable stage/update/epoch counters, long-running Validation/generation/preflight activity, completed artifacts and audit receipts. A stale PID or live file alone is not evidence. If healthy, do not launch a second process or interrupt a slow legitimate evaluation.

If interrupted, diagnose the actual cause, verify sources/references/donor maps/data and model/optimizer/counters/RNG/order/patience, preserve failure evidence and resume only incomplete work. Never rerun completed QA stages or completed classifier fits. Retain any fixed deadline; none is newly imposed by this run authorization.

A genuine implementation bug may be repaired only after the suite stops: archive original sources/locks/failure metadata, use `apply_patch`, add focused CPU tests, record an explicit minimal recovery amendment, preserve completed models/results and transparently re-lock. Do not change data/subsets, seeds, loss, optimizer, patience, readout, trainability, donor eligibility, selection, metrics or gates. Strict projected permutation tolerance stays1e-4; disclosed post-Qwen feature parity stays2e-3; original-scene prediction replay stays exact. If a fix would change scientific scope or invalidate completed work, report the blocker rather than bypassing it.

## Scheduled finalization

The runner itself records audited results at actual completion; that does not depend on an estimated finish time. A separate scheduled final-results agent reviews and records the completed results. The 90-minute checker should trigger that final-results task early when it detects verified completion, then disable its recurring check. The final task also has an estimated-time fallback; if work is still healthy and incomplete then, it must not call it complete and should defer its own one-time check by90minutes using its existing task ID, not create extra recurring tasks.

Finalization is idempotent. Once final results have been verified and the agent's summary is saved, disable both B2 schedules and leave all results intact. If execution is genuinely blocked, record the blocker and disable automatic recovery checks rather than repeatedly changing scientific conditions.

## Timing and stopping

Historical planning estimate:12–18hours with existing correct references, allowing18–24hours of free machine time. It is not a guarantee, cap, or permission to shorten the protocol. If references are incompatible, stop before training and report; a new correct-arm fallback was not automatically authorized. Stop after the fixed workload and independent audit regardless of outcome. Do not extend the study to obtain a favorable F1 difference.
