# Full-QA alignment: 12-hour maximum for 2 November 2026

**User constraint: no more than 12 hours.** This replaces the earlier four-pass/42-hour proposal, archived under `outputs/plans/full-qa-2026-11-02/`. This remains a plan only; it launches no training, reminder or scheduled job. The current authorized joint study continues independently.

## Deliverable and comparison

Aim to finish one full pass over every eligible temporal/team Training QA, followed by a focused **joint** classification comparison against the existing NETS-style and small-QA models. Preserve comparable trainability: encoder/MLP/head learn during language-pipeline classification, Qwen frozen. Do not silently substitute a head-only study.

The existing joint experiments supply the full five-budget reference curves. Tomorrow's full-QA condition will add two predeclared points: **10% and 50% Training labels**, each with seeds42/7/123 (six independent fits). These test limited-label performance and halve the number of expensive high-label fits relative to a new five-budget curve. There is no new100%-label full-QA point in this bounded plan. A two-point scaling experiment must not be described as a complete five-point full-QA curve.

## Hard budget

| Phase | Reserved time |
|---|---:|
| Source/data checks and throughput preflight | 30 minutes |
| One full alignment pass | At most8hours |
| Six matched joint classifier fits | About3hours reserved |
| Fixed Testing, audit and paper-ready tables | 30 minutes reserved |
| **Total maximum** | **12hours** |

The start time and absolute deadline must be recorded before tomorrow's GPU work. Resuming a process does not reset the deadline. Checkpoint and stop before the deadline, including if a fit remains incomplete; record missing seeds/results honestly. Per-phase allocations are planning limits, not a performance guarantee. Do not alter an ongoing fit's checkpoint policy or choose a favorable seed to meet the deadline.

## Feasibility gate before alignment updates

At the earlier measured0.469seconds/QA, one80,690-QA pass alone takes about**10.5Training hours**, leaving too little time for the requested matched joint comparison. Full alignment plus classification within12hours therefore requires faster batching than the old microbatch1 implementation.

Benchmark a correct batched assembler at microbatch1/2/3/6, keeping the effective update, prefixes, targets, EOS masking and group-weighted objective unchanged. Compare batched outputs and gradients with individual examples, include long sequences, verify frozen model weights and measure sustained throughput/memory.

To complete the full pass in8hours requires at least**2.80QA/second**, about**1.31times** the old measured rate, before allowing extra overhead. Use measured timings and a margin before committing to optimizer updates.

If this cannot be achieved, the combination of all80,690QA and the planned joint follow-up cannot honestly be promised within12hours. Record that before starting the full optimizer run and resolve the trade-off with the user. Do not silently subsample, drop groups, run only easy questions, call a partial pass full alignment, or exceed the limit.

## Alignment data and starting point

- Training: `outputs/alignment/alignment-v2-temporal-team-descriptions-2026-10-29/full.Training.jsonl.gz`: **80,690QA /5,437histories**, G1=32,127, G2=32,072, G3=16,491.
- Validation: separate27,130QA /1,831histories. No Validation or Testing updates. Keep reader reservations excluded and verify source/cache/QA hashes and coverage. Multiple QA share histories; report both counts.
- Scale recipeB: groups only, no old individual-QA replay; inherited earlier individual alignment remains in its warm start.
- Reset to B's same pre-group V2 MLP: `outputs/checkpoints/alignment/alignment-v2-cumulative-qwen1.7b-nonthinking-2026-10-28/stage5/epoch4.pt`, SHA256 `eb4af8781f5071e19986d848e2940b9ab54c2f5844f9b151563e1a4bfe3c7e2c`.
- Frozen original encoder277, SHA256 `134329d275eec9ff872a0a9b648f64c410d543087f3348e7da3aebcf522b784a`; frozen pinnedQwen3-1.7B nonthinkingfloat32/eager. Only96→512→2048alignment MLP learns. Never start from an activity-adapted encoder/MLP or classifier.
- Same observed17timestamps/threeH10windows, nine contextual vectors, team sums /5, Ball unchanged, existing wording. The threeBalloutput readout remains a downstream classifier choice; alignment still consumes all9input vectors.

## One-pass schedule

Every eligible Training QA appears exactly once, with G1/G2/G3 mixed throughout. Nominal six-question updates contain at least one example per group, distributing G3 across the full pass. Merge the last two-question remainder into a final eight-question update: **13,448updates**, **80,690QA exposures**. No QA dropped or duplicated.

Loss: answer-plus-EOS token-mean CE per example; average within each group; equally average the three group means. This preserves temporal supervision despite unequal full-inventory module counts. Verify sampler coverage and weighted-gradient equivalence before locking execution.

Starting optimization: AdamW5e-5, weight decay0.01, clip1, seed42; physical microbatch chosen by verified preflight. Save recoveries every25updates and at completion, including Adam, exact order/position, CPU+MPS RNG, loss weights and source locks. Use one GPU trainer, a process lock and durable detached logs. The primary full-alignment checkpoint is the fixed completed first pass, not a checkpoint selected on Testing.

This compares the earlier3,000-QA/four-pass B recipe (12,000new-QA exposures) with80,690QA/one pass. Data, exposure and pass count differ; report them explicitly. The experiment tests a bounded full-data scaling condition, not data quantity in isolation.

## Bounded alignment evaluation

Use the existing fixed750Validation QA for teacher-forced loss before/after training, reporting each group. Avoid the full27,130-Validation sweep under this hard budget.

If time permits, generate a fixed90Validation descriptions (30per group), with IDs chosen and locked before training and max256tokens. Compare old saved750-question outputs on these same90IDs. Generation is secondary and can be omitted under the deadline; the activity-classification comparison is primary. No performance-based question selection or prompt changes.

## Six matched joint classification fits

After the complete pass, independently initialize each fit with original encoder277, the fixed new full-QA MLP and a fresh6144→2head. Fine-tune encoder/MLP/head, keeping Qwen frozen. No carryover across budgets or seeds.

Use exact existing10% and50% subsets:58labels (46picks/12handoffs) and281labels (224/57), seeds42/7/123. Retain original17timestamps, three ordered contextualBalloutputs, learning rates, selected-Training-only initial scaling/class weights, batch8micro4, max30epochs/patience8 and ValidationBACC/tie policy. Reuse immutable NETS and small-QA joint reference results at these same points. Do not shorten epochs/patience mid-run and then describe the policies as identical.

Benchmark the real classification runtime before committing the reserve. Lock all six selected checkpoints before new inference on the same178previously disclosedTesting scenes. Report BACC, both classP/R/F1, macroF1, ordinary accuracy, confusion matrices, paired differences and game-level behavior; perform saved-only audit and preserve originals. Missing seeds remain incomplete, not a three-seed mean.

## Paper work and limits

Draft the data/methods, existing results and figure layout while GPU training runs; insert the bounded full-QA results after audit. The current15-fit joint study supplies the main five-budget comparison, and tomorrow adds the two-point full-alignment scaling experiment.

The budget constrains computation; it cannot guarantee favorable findings or publication readiness. A BACC improvement with lower F1 is an error trade-off, not universal superiority. Disclose auxiliary generated QA, inherited alignment and externalLLM pretraining. Existing Testing has informed development. No extra model sizes, thinking mode, no-alignment control, downloads, label changes, promotion, submission or GitHub push is launched by this plan.
