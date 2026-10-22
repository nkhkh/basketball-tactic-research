# Validation follow-up — 22 October 2026

Completed the three user-authorized checks before language representation work.
All new analysis and model selection used Validation. **No new Testing evaluation
was performed.** Historical original seed-42 Testing scores remain separate;
new model candidates have no new Testing scores. No language model, alignment
module or tactic classifier was trained.

## 1. Original model: role/per-game errors and predicted paths

The diagnostics use the original seed-42 epoch-198 checkpoint on all 2,879
Validation windows. All three error metrics improve over constant velocity for
attackers, defenders and ball, and all-object metrics improve on each of the two
Validation games separately. Metrics below average observations, not independent
games. Units: velocity MSE in (ft/s)², ADE/FDE in feet. Lower is better.

| Role | Model MSE | Model ADE | Model FDE | Baseline ADE |
|---|---:|---:|---:|---:|
| attackers | 3.9925 | 0.9736 | 2.2557 | 1.3493 |
| defenders | 3.5665 | 0.9431 | 2.1480 | 1.3328 |
| ball | 42.7313 | 3.2496 | 6.1783 | 4.9156 |
| all | 7.3206 | 1.1666 | 2.5633 | 1.6660 |

Ball errors are larger than player errors. This separates a limitation hidden
by the all-object score; it does not by itself diagnose the cause or prove data
are bad. Offensive-only metrics are closer to NETS's published evaluation
definition, but different datasets/splits prevent a direct benchmark claim.

Nine plots show the 10th/50th/90th-percentile all-object window errors, with
fixed slots 0/5/10 (attacker/defender/ball) within each. This selection rule is
disclosed; these are not nine random plays or cherry-picked successes. Some
individual forecasts overshoot or lose to constant velocity. Notebook section13
lets the user select each plot. PNGs and full per-game/role metrics are under
`outputs/training/validation_diagnostics/`.

## 2. Matched-seed repeats

**Matched repeats completed.** seed 42: 200 epochs, selected 198; seed 7: 200 epochs, selected 197; seed 123: 200 epochs, selected 196.

All three runs used the same six Training/two Validation games, H10, architecture,
optimizer, stopping rules, 200-epoch cap and eight CPU threads; only the seed changed.
A seed controls starting weights, batch shuffling and dropout. Each score is
from that run's lowest-Validation-MSE checkpoint, not necessarily its final epoch.

Across three seeds: Validation MSE **7.3736 ± 0.0500**;
ADE **1.1683 ± 0.0065 feet**;
FDE **2.5647 ± 0.0090 feet**.
± is sample standard deviation across seeds: how much these three runs vary.
It is not a confidence interval across games or proof of statistical significance.
We keep three separate models; the mean summarizes their scores, not an ensemble
prediction or averaged model weights.
No Testing evaluation was repeated; the original seed-42 Testing result remains historical.

| Seed | Validation velocity MSE | ADE (feet) | FDE (feet) |
|---|---:|---:|---:|
| 42 | 7.3206 | 1.1666 | 2.5633 |
| 7 | 7.3803 | 1.1627 | 2.5565 |
| 123 | 7.4200 | 1.1754 | 2.5743 |

![Matched seed learning curves](outputs/training/validation_seed_curves.png)

These repetitions measure variability from initialization/shuffling/dropout,
holding dataset/split/protocol fixed. Three seeds are not three independent
datasets or a game-level uncertainty estimate. The selected epoch may differ
because the stopping rules and Validation-based checkpoint selection are the
same, not because every run must execute the same number of epochs.

## 3. Conditional longer run

### Conditional longer run — separate from the three-seed average

The original run improved its best Validation MSE by 3.7% in its last 50 epochs
relative to the preceding 50, with a new best at epoch 198. This passed the
declared continuation gate (at least 1% and a new best in the final 15 epochs).

We restored the original **epoch-198** weights and Adam state and reconstructed
the learning-rate scheduler from saved Validation history. Its old checkpoint
lacked random/shuffling state, so this is a **disclosed warm restart**, not an
exact uninterrupted continuation. The original epochs 199–200 are not part of
this branch. New continuation checkpoints preserve full state for exact CPU
epoch-boundary resumption; a split-versus-uninterrupted code check passed.

Added **80 epochs** and stopped at total epoch
**278** due to **Validation early stopping**. Best checkpoint:
**epoch 277**. Velocity MSE changed by
**1.90%** relative to the original model (positive means improvement).
This extra-budget result is excluded from the matched-seed mean/std above.
No Testing data were loaded. Original checkpoint and prior scores are preserved.

Lowest Validation-MSE encoder candidate among these completed runs:
**`validation-extension-seed-42-2026-10-22/best.pt`**, epoch **277**. This is a Validation-based
candidate for later language alignment, not a claim of best tactic recognition.
No new Testing score has been measured for the new candidates. The movement-only
and language-informed downstream comparisons should start from the same chosen
encoder. We have not started language alignment or implemented a tactic classifier.

| Metric | Original seed42 | Longer seed42 |
|---|---:|---:|
| Velocity MSE | 7.3206 | 7.1815 |
| ADE (feet) | 1.1666 | 1.1309 |
| FDE (feet) | 2.5633 | 2.5098 |

![Warm-restart learning curve](outputs/training/validation_extension_curve.png)

Decision evidence: `outputs/training/extension_decision.json`.
Continuation code: `src/training/continuation.py`. Native continuation files
retain model/Adam/scheduler state, Torch and DataLoader generator states,
history and stopping counters. The old checkpoint requires explicit
`allow_legacy_restart=True`; a native `last.pt` can resume without that flag.
Exact CPU resumption assumes unchanged data, code/configuration and compatible
runtime; it is not a promise of bitwise equality across hardware or Torch versions.
Original files are preserved and new run names cannot overwrite them.

## Worked encoder examples in the notebook

Section14 uses actual trained embeddings from Validation sample
`184439:51203:h10`. The LSTM receives ten past x/y
pairs per object and yields 64 features. Replacing one attacker's history with a
stationary history at the same endpoint changes its embedding, demonstrating
dependence on the past. Moving a defender by an artificial +3 feet in y leaves
that attacker's LSTM embedding unchanged but changes its 96-feature Transformer
embedding and velocity forecast. This illustrates cross-object computation,
not causal basketball understanding or a learned named tactic. Feature values
are anonymous learned numbers, not predefined speed/strategy dimensions.

We currently have learned per-object histories `[1,11,64]`, contextual object
features `[1,11,96]`, a pooled scene vector `[1,288]` and a movement-prediction
head `[1,10,11,2]`. Choosing object tokens versus pooled features for language
alignment remains open. Section15 displays this follow-up's final numbers.
Opening the notebook/refreshing saved reports never starts training.

## Artifacts, reproducibility and scope

Seed configs: `configs/movement_seed_7.json`, `configs/movement_seed_123.json`.
Weights/logs: separate ignored folders under `outputs/checkpoints/movement/`
with the run names above. The continuation preserves `best.pt` and `last.pt`.
Compact summary: `outputs/training/validation_followup.json`; original complete
per-epoch logs remain with checkpoints. Diagnostics code:
`src/evaluation/movement_diagnostics.py`; report assembly:
`src/evaluation/followup_report.py`. Matplotlib 3.11.2 was installed/pinned for
standard standalone figures. Raw data, prepared pairs and game assignments were
not rebuilt or changed. No GitHub push was requested.

Thirteen code checks passed, including role-slot aggregation and a split-versus-
uninterrupted resume comparison with dropout, shuffling and Adam. Source
provenance, data manifest hashes and selected checkpoints are retained. These
checks validate implementation; Validation scores do not establish tactic
recognition quality or language-alignment benefit. The research remains evolving.
