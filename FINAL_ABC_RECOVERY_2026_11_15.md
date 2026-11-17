# A/B/C recovery — 15 November 2026

## Why the run stopped

All six A classifiers and all 2,000 B alignment updates finished. At 01:27 Beirut time, the preflight for B's six classifiers stopped because a player-order check used the same strict numerical tolerance before and after Qwen. No B classifier optimizer had started, and no new Testing inference had started.

The stop was a safety-check failure, not a failed training result. It was appropriate to investigate instead of ignoring it.

## What we checked

Using only the first 16 Training scenes, with no optimizer updates:

- Reordering players within each team changed the encoder and projected vectors by roughly one millionth in float32.
- The same encoder/projector calculation in CPU float64 agreed to about `1.8e-15`. This supports the intended structural invariance.
- Frozen Qwen amplified the small input-rounding differences into hidden-feature differences up to `0.00134` across the four batches.
- Repeating exactly the same input produced exactly the same Qwen features in this diagnostic.

This identifies numerical amplification through Qwen, not a player-slot feature in the architecture. It does not establish that every possible classifier prediction is unchanged; later Testing replay checks remain strict about prediction equality.

## The correction

The corrected preflight retains the original `atol=rtol=1e-4` test on the projected movement vectors **before Qwen**. For the final Qwen features, it uses `atol=rtol=2e-3`, the tolerance already used by this study's batch-versus-single feature-parity and original-feature replay checks. The no-Qwen feature tolerance remains unchanged at `1e-4`.

This is an explicitly disclosed preflight amendment after a Training-only failure. No encoder, projector, Qwen, head, input, scaler, training objective, optimizer, subset, seed, selection rule, Testing panel, or experiment condition changes. Tests reject both genuine upstream differences and excessive downstream differences.

## Preservation and restart

The recovery records under `outputs/experiments/final-abc-2026-11-14/recovery/` preserve the failed preflight metadata, original source hashes and panel lock, changed source snapshots, diagnostic results, and a manifest of completed A and B alignment artifacts.

Only the trainer's check, its regression tests, and final-audit disclosure are amended and explicitly re-locked. The original lock versions are retained. Completed A checkpoints, B alignment checkpoints, metrics and predictions remain byte-for-byte unchanged. The final CPU audit verifies this preservation and references the amendment.

The authorized resume skips completed A and B alignment. It runs B's six classifiers, locks all twelve Validation selections, performs primary Testing evaluation, then C, then the independent CPU audit. There is no new time cap, no shortened scope, and no automatic relaxation of future checks. A new failure still stops safely.
