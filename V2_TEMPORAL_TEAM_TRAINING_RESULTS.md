# Temporal/team MLP alignment — three-run comparison

Run: `alignment-v2-temporal-team-mixed-2026-10-30`. Latest saved status: **complete**.

A continues original alignment-only V2 with all old individual questions replayed; B continues the same V2 with new group questions only; C starts a fresh seed42 MLP with new group questions only. G1/G2/G3 are mixed from the first epoch in every arm. Each new question uses all nine scaled team/Ball vectors across the three overlapping windows. D is deferred and has not been launched.

All runs use the frozen original encoder277 and frozen pinned Qwen3-1.7B, non-thinking, float32/eager. MLP96→512→2048 only is trainable. Team sums are divided by five, Ball unchanged, using a fixed participant-count scale. Individual replay retains the original input paths and prompts without scaling. Raw feature caches, source datasets and original checkpoints are preserved.

The locked budget is four epochs, 3,000 new QA once per epoch, 500 updates per epoch, 2,000 updates per arm, and 6,000 updates total. A additionally sees all3,000 old QA once per epoch. Across all arms:36,000 new-question presentations plus12,000 old-question presentations. Effective batch6new (2/module); A adds6old in the same update. Microbatch1. AdamWlr5e-5,wd.01,clip1; independent optimizer per arm. Mean token CE within each answer+EOS, then equal weight per question. A weights new/old halves equally; the same new examples have half the per-update loss coefficient in A versus B/C because of replay normalization. This is a comparison of training recipes, not a pure old-replay cost-neutral causal test. No Validation-based checkpoint selection or QA early-stop gate.

All18 new families and all5 old families passed warm-start gradient checks; fresh-start gradients passed. Allnine input vectors receive finite nonzero gradients. Prefix labels masked; answers include EOS. No optimizer updates during preflight. Short batched generation matched individual generation. Sampled driver allocation 9.95GB; this is not continuous peak memory. Estimated training-only duration 6.3hours, excluding validation/generation, not a guarantee. Three deterministic CPU checks passed for balanced/exhaustive sampling, scaling/cache preservation, and target masking/vector gradients.

Initial and per-epoch Validation reports contain teacher-forced NLL on all750new plus750old questions, measuring both new learning and individual retention. Final greedy descriptions cover all750new Validation examples at max256tokens, with raw responses saved. Primary fixed-parser and separate comma-clause audit scores are reported; both can miss paraphrases. These scores do not use activity labels. Zero/shuffled-input controls and the collapsed-time control are not run by this protocol, so do not claim demonstrated input dependence or temporal causality from description accuracy alone. Classification has not run and remains the next separate evaluation after alignment. Testing is unopened. No thinking/download/promotion/push.

**Arm A: complete**, 2000 updates.

| Module | Fixed-parser factual accuracy | Secondary clause accuracy | Claim F1 |
|---|---:|---:|---:|
| G1 | 49.20% | 49.20% | 49.20% |
| G2 | 40.00% | 40.00% | 40.00% |
| G3 | 1.20% | 1.20% | 27.16% |

**Arm B: complete**, 2000 updates.

| Module | Fixed-parser factual accuracy | Secondary clause accuracy | Claim F1 |
|---|---:|---:|---:|
| G1 | 49.20% | 49.20% | 49.20% |
| G2 | 41.20% | 41.20% | 41.20% |
| G3 | 1.20% | 1.20% | 36.60% |

**Arm C: complete**, 2000 updates.

| Module | Fixed-parser factual accuracy | Secondary clause accuracy | Claim F1 |
|---|---:|---:|---:|
| G1 | 44.40% | 44.40% | 44.40% |
| G2 | 40.40% | 40.40% | 40.40% |
| G3 | 2.40% | 2.40% | 35.91% |

Recovery: `.venv/bin/python -m src.training.alignment_temporal_team --train --resume`, only after verifying the existing process ended. Source/protocol hashes must match; never start a duplicate process. Recovery checkpoints include optimizer moments and exact epoch/position counters; deterministic new/replay orders reconstruct from the recorded seeds. SIGINT discards incomplete gradient accumulation and saves the last completed update. Completed arms are skipped.
