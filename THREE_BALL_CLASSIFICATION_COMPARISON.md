# Three Ball outputs: classification comparison — 1 November

All 54 classifier fits and their Validation-selected Testing evaluations are complete. This is a **classifier-only readout comparison**: encoder, alignment MLP and Qwen were frozen. The previous joint-adaptation study remains a separately labeled reference, not a matched trainability baseline.

The new input to the classifier concatenates the final Qwen hidden outputs at Earlier Ball, Middle Ball and Later Ball (6,144 dimensions). The previous readout takes the last input position (2,048). The NETS-style reference uses 864 pooled trajectory features and its existing 512-ReLU nonlinear head. Language heads are fresh linear 2-class heads. All source weights and original results are preserved.

## Matched comparison from original models

Each label-budget point starts from the original trajectory encoder. Language branches use the same alignment-only B MLP and frozen Qwen. No full-label activity-adapted checkpoint enters these low-label points. All three methods use the same 15 nested subset manifests, fixed Training/Validation games, three seeds, head-learning policy and Validation selection rule.

Percentages below are **balanced accuracy**, averaged across three seeds. A seed changes the classifier initialization, batch order and (below 100%) selected Training scenes; the Validation and Testing scenes remain the same.

### Validation

| Training budget | Scenes | NETS-style | Previous single | Three Ball | Three Ball − previous |
|---|---:|---:|---:|---:|---:|
|5%|28|62.15%|68.55%|64.38%|-4.18 pp|
|10%|58|63.71%|61.02%|66.18%|+5.16 pp|
|25%|140|66.99%|68.46%|70.31%|+1.85 pp|
|50%|281|74.20%|71.80%|74.86%|+3.05 pp|
|100%|565|80.28%|75.51%|78.41%|+2.91 pp|

### Testing

| Training budget | Scenes | NETS-style | Previous single | Three Ball | Three Ball − previous |
|---|---:|---:|---:|---:|---:|
|5%|28|55.72%|60.81%|63.24%|+2.43 pp|
|10%|58|60.11%|63.98%|64.38%|+0.40 pp|
|25%|140|64.86%|70.21%|74.05%|+3.84 pp|
|50%|281|74.57%|70.72%|78.37%|+7.66 pp|
|100%|565|78.60%|78.03%|85.33%|+7.30 pp|

### What the result means

At 100% labels, the three-Ball readout reaches **85.33% ± 1.33 Testing balanced accuracy**, compared with 78.03% ± 2.61 for the previous single output and 78.60% ± 4.68 for NETS-style. The gain is +7.30 percentage points versus the single output and +6.73 versus NETS-style. Three-Ball wins all three paired seeds against both at 100%.

Across all five Training budgets, the three-Ball mean Testing BACC is higher than both matched baselines. Individual seed wins are 11/15 against the single output and 12/15 against NETS; the mean improvement is not a universal per-seed win. Validation is mixed: at 5% the single output has the higher mean, and at 100% NETS-style has the higher mean. This comparison cannot be described as a win on every partition or metric.

The full-data advantage over NETS is especially driven by finding more handoffs. Against the previous single output, both class recalls improve on average. The following table exposes the trade-off rather than treating balanced accuracy as ordinary accuracy.

| Frozen original-model readout | Pick recall | Handoff recall | Ordinary accuracy | Testing BACC |
|---|---:|---:|---:|---:|
|nets_style|90.54%|66.67%|87.45%|78.60%|
|previous_single|76.34%|79.71%|76.78%|78.03%|
|three_ball|79.35%|91.30%|80.90%|85.33%|

NETS has higher ordinary accuracy because it correctly classifies more of the 155 majority pick scenes. The three-Ball model is more balanced between the two classes, the study's primary metric. This is not an across-the-board dominance claim or evidence of expert-verified mechanics.

The separately adapted-feature check below is less stable: three-Ball Testing BACC averages 84.63% ± 6.46 (seeds 88.88/77.19/87.83). It improves two of three seeds against each matched refit, not all three. The alignment-only result is stronger and more stable in this run; no checkpoint is promoted using these disclosed Testing results.

## Full-data activity-adapted features: separate readout check

Here the upstream weights already learned from all 565 Training activity labels in the previous joint study. They are now frozen and each method receives a fresh head with its own Training-only normalization. The three-Ball and single-output heads share exactly the same upstream encoder/MLP/Qwen for a given seed. The NETS head uses its own previous seed-matched adapted encoder. This is not additional low-label evidence and is not new joint adaptation through the three-Ball readout.

### Validation

| Training budget | Scenes | NETS-style | Previous single | Three Ball | Three Ball − previous |
|---|---:|---:|---:|---:|---:|
|100%|565|81.95%|78.65%|78.44%|-0.22 pp|

### Testing

| Training budget | Scenes | NETS-style | Previous single | Three Ball | Three Ball − previous |
|---|---:|---:|---:|---:|---:|
|100%|565|80.16%|81.01%|84.63%|+3.62 pp|

Per-seed Testing balanced accuracy:

| Upstream scope | Seed | NETS-style refit | Single refit | Three Ball refit |
|---|---:|---:|---:|---:|
|alignment_only|42|78.98%|79.37%|83.80%|
|alignment_only|7|73.74%|75.02%|85.97%|
|alignment_only|123|83.09%|79.69%|86.21%|
|activity_adapted|42|78.42%|78.98%|88.88%|
|activity_adapted|7|81.80%|79.05%|77.19%|
|activity_adapted|123|80.27%|85.01%|87.83%|

## Previous joint-adaptation reference: unchanged

These are the original saved classifiers, which updated their upstream weights as well as their heads. The preceding refits update only heads; these rows are therefore context, not an isolated readout-effect comparison.

| Previous pipeline | Validation mean | Testing mean ± SD |
|---|---:|---:|
|nets joint|80.19%|76.51% ± 0.65|
|ours joint|79.05%|78.52% ± 7.00|

## Training, selection and audit

- Training: 565 scenes (450 picks / 115 handoffs, 6 games), Validation: 184 (135/49, 2 games), Testing: 178 (155/23, 2 games). Whole-game partitions unchanged. Labels are provider categories; pick includes pick-and-pop.
- Actual subset counts: 28/58/140/281/565. Selected-subset-only feature mean/population std and class weights; no Validation/Testing scaling. The full 184 Validation labels are used for checkpoint selection at every budget, as in the earlier study.
- Adam head LR 0.001, batch 8 / micro 4, explicit 0.01 L2 on all head Linear weights, head gradient clip 1, max 30 epochs / patience 8. Select maximum Validation BACC; exact ties lower weighted CE. Patience meaningful delta 0.001. Same seed initializes/shuffles the paired methods.
- All 54 selected checkpoints, epochs and hashes were locked before Testing feature extraction or scoring. Testing is inference only: no optimizer, threshold calibration or selection. The set was inspected in earlier work and representation development; these are development-informed results, not untouched final confirmation.
- Three-Ball changes head width/parameter count, while the NETS head is nonlinear. This study does not isolate language alignment or temporal causality. There is one alignment seed and two Testing games; three classifier seeds do not create three independent datasets. One handoff changes Testing BACC by about 2.17 points.
- Independent saved-only audit verifies initial heads, subset/scaler/class weights, best-epoch/tie/patience rules, Adam counters, all per-scene logits/predictions/metrics, unchanged source hashes and original weights. Three CPU tests cover microbatch equivalence, Adam recovery and low-label source selection. Frozen Testing readouts replay the previous adapted NETS/Qwen features within declared tolerances.

Machine-readable `comparison.csv` includes mean/sample SD, `results.json` includes all 54 fits, `paired_differences.json` counts scene corrections/regressions, and `completion_verification.json` records the audit. Large heads, optimizer states, features and raw predictions remain in ignored checkpoint storage. No original result is overwritten, no model is promoted, and no new joint-adaptation run was queued.
