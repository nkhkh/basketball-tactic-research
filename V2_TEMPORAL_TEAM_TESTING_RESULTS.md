# Held-out Testing: all16 temporal/team classifiers

Explicitly requested Testing evaluation of the16 existing Validation-selected checkpoints. No training, optimizer steps, checkpoint selection, calibration or normalization fitting on Testing. Geometry is excluded. A/B/C and matchedoriginalV2 each have head_only, mlp_head, encoder_head and joint variants.

Testing contains **178scenes** from 2games: {'handoffs': 23, 'picks': 155}. The selection is the same fixed earliest-clean-event-per-possession rule, disjoint from all Training/Validation games. Allbranches use identical178scenes and17observed timestamps/threeH10windows/nine scaled team/Ball vectors. Provider picks includes pick-and-pop; no other class. Ball trajectories are provider-supplied; detection flags false.

Balanced accuracy averages pick recall and handoff recall equally. Class order in confusion matrices is picks,handoffs (rows truth, columns prediction). Each percentage is a point estimate from one trained seed; only23handoffs across twoTestinggames make handoff recall coarse (one scene changes recall by4.35points and overallBACC by2.17points). No significance claim.

| Alignment start | Head only | MLP + head | Encoder + head | Joint |
|---|---:|---:|---:|---:|
| A | 79.28% | 81.80% | 82.44% | 79.78% |
| B | 79.37% | 77.45% | 72.45% | 82.76% |
| C | 75.26% | 77.52% | 77.77% | 72.37% |
| original_v2 | 68.09% | 72.20% | 76.16% | 74.54% |

| Alignment / branch | Validation BACC | Testing BACC | Picks recall | Handoff recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| A / head_only | 74.52% | 79.28% | 71.61% | 86.96% | 64.25% |
| A / mlp_head | 71.91% | 81.80% | 89.68% | 73.91% | 76.69% |
| A / encoder_head | 75.90% | 82.44% | 90.97% | 73.91% | 78.17% |
| A / joint | 76.92% | 79.78% | 81.29% | 78.26% | 69.77% |
| B / head_only | 75.72% | 79.37% | 76.13% | 82.61% | 66.65% |
| B / mlp_head | 74.88% | 77.45% | 89.68% | 65.22% | 73.80% |
| B / encoder_head | 75.71% | 72.45% | 88.39% | 56.52% | 69.44% |
| B / joint | 81.65% | 82.76% | 91.61% | 73.91% | 78.94% |
| C / head_only | 71.83% | 75.26% | 72.26% | 78.26% | 62.61% |
| C / mlp_head | 75.44% | 77.52% | 76.77% | 78.26% | 66.03% |
| C / encoder_head | 69.68% | 77.77% | 90.32% | 65.22% | 74.51% |
| C / joint | 75.99% | 72.37% | 83.87% | 60.87% | 66.80% |
| original_v2 / head_only | 67.01% | 68.09% | 70.97% | 65.22% | 58.37% |
| original_v2 / mlp_head | 66.53% | 72.20% | 74.84% | 69.57% | 62.24% |
| original_v2 / encoder_head | 70.88% | 76.16% | 87.10% | 65.22% | 71.16% |
| original_v2 / joint | 74.13% | 74.54% | 83.87% | 65.22% | 68.18% |

The previously Validation-leading candidate Bjoint scores **82.76%TestingBACC**, compared with 81.65%Validation and 74.54%Testing for matchedoriginalV2joint (+8.22points). Its Testing confusion matrix is [[142, 13], [6, 17]]. These are observed comparisons, not a new checkpoint-selection rule; all16original selected checkpoints remain fixed.

All16Testing metrics are now disclosed. Later decisions informed by these scores must treat this Testing split as development evidence; it cannot be described as untouched finalTesting for subsequently changed/full-data models. No model is automatically promoted. This comparison does not isolate temporal ordering from pooling/wording/pretraining, and geometry/NETS comparisons remain deferred.

Independent saved-only completion audit **PASS**: all2,848Testing predictions, logits/metrics/per-game metrics, fixed selected checkpoints/scalers/heads and source/data hashes replayed; zerooptimizersteps.

Exact checkpoints and their hashes were locked in protocol.json before Testing access. Per-branch raw features/logits/predictions are stored in ignored checkpoint artifacts and hashed from each result. Input selection/quality/source hashes are in selection.json. Existing Validation/training results and original weights are preserved.
