# Expanded final evaluation: 261 real events

## User-requested reporting change

On 17 November 2026 the user requested final comparisons on the larger available Testing inventory. The operational interpretation is **all 261 distinct real events: 178 original plus 83 additional**, comprising 220 picks and 41 handoffs. The additional 83 alone would be a smaller panel, not the higher-count panel.

Use this expanded panel as the headline for subsequent final-comparison reports. Preserve and identify the original178 and additional83 component results. Do not overwrite historical protocols, primary estimands, predictions, reports or audit receipts. This is a user-requested, post-hoc evaluation extension after seeing earlier results, not a retroactive preregistration or an untouched confirmatory test. A larger panel does not guarantee a higher score.

## Scope fixed before new inference

- Joint mode: correct-pair Qwen, NETS-style, A ordered no-Qwen, original B group-shuffled Qwen, unaligned Qwen and B2 full-history-mismatched Qwen.
- Frozen/head-only mode: correct-pair Qwen and B2, kept separate from joint mode.
- Every method/mode uses both existing 140/565-label budgets and all three original classifier seeds (42/7/123): 48 locked fitted models, no new fits.
- Primary reporting metrics: macro-F1 and both class F1s; also precision, recall, ordinary accuracy, balanced accuracy, confusion matrices, per-game results and paired-seed differences. Checkpoint selection remains the historical Validation-balanced-accuracy rule.
- Concatenate scene-level predictions from the two disjoint components, then recompute every metric on 261 events. Never average the two panels' F1s or aggregate seeds into one enlarged sample.
- Reuse already saved 83-event predictions where present. For missing predictions, perform inference only with the existing Validation-selected checkpoint, original scaler, head, readout, precision, device and batch route. Do not refit, tune thresholds, recalibrate or select by expanded-set scores.
- Before each new inference route, replay original178 predictions exactly; features/logits must also remain within the existing 2e-3 parity tolerance. Freeze all weights, use eval/inference mode, and verify state preservation. No optimizer is constructed.
- No new transformations, augmentation, synthesis, robustness conditions, QA training, activity training, downloads, new games or external contact. Existing C mirror/noise results retain their historical panel; they are not relabelled as 261-event results.

## Data and uncertainty

The frozen final-ABC panel specifies all events. Check unique IDs, correct labels, original exclusions, Testing partitions, raw hashes, no overlapping windows and no Training/Validation game overlap. The added events are from the same two Testing games and already represented possessions. There are **261 distinct event windows, not 261 independent games or possessions**. Report both component panels and each game separately; no new-game generalization or significance claim. Three classifier seeds are not three alignment replications.

## Provenance and execution

New files and outputs only. Verify the B2 audit-recovery overlay rather than rewriting original source locks; preserve all 224 original B2 scientific artifacts and all reused ABC/reference inputs byte-for-byte. Lock this protocol, current sources/configs, panel, checkpoints and existing prediction files before new inference. Use offline local Qwen, one MPS workload and a process lock. Respect any existing deadline without resetting it. Save each completed new inference branch and audit on CPU from saved features, heads and predictions. Resume skips hash-verified completed branches.

Runner: `.venv/bin/python -m src.evaluation.expanded_final_evaluation` describes without writing. `--prepare` locks metadata without loading a model. `--run` performs only missing inference plus CPU reporting/audit. `--audit` audits existing expanded outputs without model inference.

Outputs: `outputs/experiments/expanded-final-evaluation-2026-11-17/`; new tensors under ignored `outputs/checkpoints/classification/expanded-final-evaluation-2026-11-17/`. New report: `EXPANDED_FINAL_RESULTS_261.md`. All scores and all seeds are retained regardless of outcome.
