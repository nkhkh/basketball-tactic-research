# B2 final-audit recovery — 17 November 2026

## Diagnosis

Training and Testing completed normally. The final independent CPU auditor stopped at08:55 Beirut because it required every floating-point encoder state tensor to change. `role_one_hot` is a registered, fixed buffer, not a trainable parameter. All30 encoder parameters changed in every one of the six joint fits; the role buffer was the sole unchanged tensor in each.

The corrected check retains the requirement that every trainable parameter change and adds the proper separate requirement that every registered buffer remain exactly unchanged in both selected and last checkpoints. Parameter/buffer membership comes from the existing CPU encoder architecture; no forward pass is performed. Projector and head checks retain their exact parameter sets.

## Preserved work

Before editing, all source/data/reference/runtime hashes were verified with the original strict functions. Actual processes had stopped and all process locks were free. Original sources, locks, failure metadata and console were copied to `before_buffer_audit_amendment/`. The preserved inventory contains224 completed scientific artifacts, including all model checkpoints and Training/Validation/Testing results.

No training, optimizer step, movement-encoder inference, Qwen inference, data change, checkpoint selection, metric change, or threshold/tolerance change is part of this recovery. CPU re-derivation of saved head logits and metrics remains required.

## Transparent audit-only source lock

Original training source manifests, execution locks, runtime hashes, preflight records, model checkpoint provenance fields and source snapshots remain byte-for-byte unchanged. Replacing those old hashes would falsely rewrite training history, so this recovery does not do that.

Instead, `audit_buffer_amendment.json` is a separate strict source overlay. It records old and new hashes and archived originals for exactly four changed files, plus one new recovery helper. Original lock hashes are anchored in that helper. Every other locked file still has to match its original hash. The helper also verifies the224 preserved artifacts before and after the corrected audit.

The source changes are limited to the auditor's parameter/buffer distinction, focused tests, the QA auditor's audit-only provenance verification, and an audit-only resume route in the orchestrator. Training and inference implementations are unchanged. Both alignment and classification completion receipts must already exist with all7,700 QA updates,12 fits,12 primary Testing records and3 secondary Testing records before the overlay is accepted.

The locked `--run --resume` command routes to CPU audit/finalization only when this amendment exists. It cannot retrain a completed stage or score another scene. The normal no-amendment path retains its original strict verification.

## Validation and stopping

Focused tests must reject an unchanged trainable parameter, a changed fixed buffer, a different original source hash, and an unapproved source alteration. The complete B2 CPU suite is rerun. Final completion still requires every original audit check to pass, plus the new buffer check and preserved-artifact verification. If another substantive issue is found, stop and diagnose it rather than changing scientific gates.

The final results report includes this recovery disclosure. The existing scheduled final-results agent can verify the completed receipts and end both B2 schedules; no new experiment condition is authorized.
