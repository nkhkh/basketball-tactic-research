# Full movement training and evaluation — 22 October 2026

The user requested a complete run beyond the short pilot and detailed beginner
explanations inside the notebook. Completed a 200-epoch run of the existing small
NETS-style LSTM/Transformer/velocity-head model on all 9,324 H10 Training examples.
All components trained jointly. The split and architecture were unchanged.
This is a completed movement-training experiment, not completed tactic recognition,
language alignment or proof of the best achievable model.

## Fixed protocol

Used `configs/movement_full.json`: seed 42, CPU, batch 32, Adam initial learning
rate 5e-5, at most 200 epochs, early-stopping patience 15 with minimum absolute
Validation-MSE improvement 0.001. `ReduceLROnPlateau` halves learning rate after
six epochs without sufficient improvement (PyTorch patience=5), down to 1e-6.
No disposable smoke test was repeated. The full run began from fresh seed-42
weights, not a partially resumed pilot; the first five epoch losses reproduce
the original pilot. Each epoch makes 292 updates, including a final 12-example
batch: **58,400 full-run optimizer updates** in total.

Validation used 2,879 examples from two separate games. Each new lowest
Validation velocity MSE saved a checkpoint. The run reached the **200-epoch cap**;
early stopping did not trigger. The lowest Validation MSE occurred at **epoch 198**.
This is not a demonstrated plateau or proof of global convergence. Practical
completion means the declared run finished and its selected checkpoint was
evaluated, not that no further improvement is possible.

The selected checkpoint was reloaded before final evaluation. Only then were
the **2,881 Testing examples from two games** loaded. Testing was evaluated once
for the model/baseline comparison, never used for gradients, scheduling,
checkpoint selection or stopping. No architecture or hyperparameters were changed
after inspecting Testing results in this run. Testing is now an exposed benchmark
for future work; do not claim subsequent decisions are independent of these scores.

## Measured results

All errors below average the eleven objects and all examples in the named
partition. Lower is better. Coordinates are feet and velocities ft/s.

| Partition / method | Velocity MSE (ft/s)² | ADE (feet) | FDE at 1.2 s (feet) |
|---|---:|---:|---:|
| Validation — untrained model | 19.8479 | 2.8552 | 4.9825 |
| Validation — five-epoch pilot | 15.1610 | 2.5067 | 4.4386 |
| Validation — selected full-run model | 7.3206 | 1.1666 | 2.5633 |
| Validation — constant velocity | 15.3443 | 1.6660 | 3.7949 |
| Testing — selected full-run model | 7.1258 | 1.1387 | 2.4890 |
| Testing — constant velocity | 15.0471 | 1.6278 | 3.7016 |

On Testing, the learned model reduced velocity MSE about **52.6%**, ADE **30.0%**,
and FDE **32.8%** relative to continuing the last observed velocity. Unlike the
five-epoch pilot, it beats the baseline on all three metrics on both partitions.
The baseline sees only the same input history as the model. Positions are
reconstructed by accumulating future velocities from the final past position
with dt=0.12 seconds. ADE measures mean Euclidean distance across future steps;
FDE measures distance only at the final step. No tactic-label accuracy was measured.

The epoch loop and final Validation evaluation took **778.4 seconds (13.0 minutes)**
on CPU with eight PyTorch threads. This excludes initial loading/evaluation and
the final Testing evaluation. The environment is Python 3.11 / torch 2.14.1.

This shows improved short-horizon movement prediction in this dataset/run; it
does not establish generalization to unseen teams or datasets, statistical
significance, or useful language/tactic representations. There is one seed and
only two Testing games, with correlated windows. The metrics aggregate players
and ball equally; no separate role or per-game uncertainty analysis was performed.
Provider-extrapolated coordinates, possession-derived roles/direction and the
half-court selection remain disclosed assumptions. Methodology remains evolving.

## Where to read the code and explanations

Open `notebooks/movement_pretraining.py`:

- Section 10 retains the original five-epoch pilot for comparison.
- Section 11 embeds **TRAINING_WALKTHROUGH.md** in full: examples/tensors, the
  game split, batch/step/epoch, LSTM/Transformer roles, weights, attention heads,
  projection/pooling, dropout, loss, backpropagation, Adam, clipping, learning-rate
  scheduling, early stopping, checkpoints and evaluation metrics.
- Section 12 reads the full-run report and displays a learning curve, final
  Validation/Testing comparison and exact epoch history. Refresh rereads saved
  files; it neither trains nor repeats Testing evaluation.

`src/training/movement.py` retains explicit weight-update opt-in and now accepts
a separate full-run config. `run_epoch()` cannot use Testing. `evaluate_movement()`
requires separate explicit permission to evaluate Testing. Code/data hashes,
game assignments and versions are recorded with each run. Existing directories
cannot be overwritten. No notebook cell starts training automatically.

To deliberately repeat training under a new name:

```bash
.venv/bin/python -u -m src.training.movement --run-name full-training-repeat --config configs/movement_full.json --train
```

This command repeats Training/Validation only; it does not repeat Testing unless
`--evaluate-test` is explicitly added. Do not rerun to view the existing results.

Saved model and logs:
`outputs/checkpoints/movement/full-training-2026-10-22/` contains `best.pt`,
`run.json`, `initial_validation.json`, `history.json` and `results.json`.
This checkpoint directory is ignored by Git. The compact, versionable report is
`outputs/training/full_training_2026_10_22.json`. Original pilot artifacts remain.

Eleven code checks pass, including a controlled early-stopping/checkpoint-reload
test proving that Testing opens after selecting the best epoch, a learning-rate
reduction check, and known-answer ADE/FDE integration. These checks are separate
from the real-data experiment. The real run also completed checkpoint reload and
finite final Validation/Testing metrics. No GitHub push was requested or made.
