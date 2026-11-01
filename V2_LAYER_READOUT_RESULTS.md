# V2 frozen layer readout comparison

Same completed stage5 MLP and Qwen3-1.7B, non-thinking, same eleven-object prefix and scene IDs. Only activity heads learned. Task: provider picks (including pick-and-pop) versus handoffs. No other class or new Testing evaluation.

Read the last input position after blocks14/21/28. Apply the existing frozen final RMSNorm to intermediate states; final state already includes it. Every feature has2048dimensions. Eight fixed head epochs,144updates, identical initial heads, batches and selected140labels per seed; own Training-only scaling/class weights. Original final-layer features/heads reused exactly; new forward outputs checked against them.

| Layer | Subset42 BACC | Subset7 | Subset123 | Mean ± subset SD | Difference vs final |
|---|---:|---:|---:|---:|---:|
| layer14 | 63.59% | 59.13% | 48.74% | 57.15 ± 7.62% | -3.55pp |
| layer21 | 65.71% | 59.04% | 48.09% | 57.61 ± 8.90% | -3.09pp |
| layer28 | 68.96% | 60.25% | 52.91% | 60.71 ± 8.03% | +0.00pp |

## Training-only layer selection

Leave-one-game-out across the six Training games, restricted to the selected140labeled scenes. Pooled out-of-fold balanced accuracy selects one layer per subset, ties prefer28/21/14. Choices saved before candidate Validation scoring. CV folds use the same eight epochs but fewer examples/updates.

| Label subset | Selected layer | CV BACC layer14 / layer21 / layer28 | Selected Validation BACC |
|---|---|---|---:|
| 42 | layer21 | 61.16% / 64.29% / 62.95% | 65.71% |
| 7 | layer21 | 52.68% / 66.52% / 63.84% | 59.04% |
| 123 | layer21 | 55.36% / 62.95% / 58.48% | 48.09% |

Training-selected procedure: **57.61 ± 8.90% BACC**, -3.09pp versus the fixed final-layer reference.

Candidate Validation differences are descriptive; no best-Validation layer is promoted. One trained alignment MLP, three label subsets, reused Validation and small Training folds limit conclusions. A changed readout cannot recover information absent from input embeddings. No alignment retraining, temporal representation change, generated reasoning, model download or automatic continuation.
