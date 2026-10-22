# First movement training — 22 October 2026

Completed the first full five-epoch run of our small NETS-style movement model.
The data supports forward prediction, finite backpropagation, optimizer updates,
validation and checkpoint reload. This is a trained movement encoder, not a
tactic classifier or language-aligned model. The research methodology remains open.

## What we ran and why

First, a separate copy of the model received one real 32-example Training batch.
We measured its evaluation-mode loss before and after one Adam update so dropout
would not confound the comparison: 25.0696 → 24.9901 (ft/s)². All three major
components changed: LSTM, Transformer and prediction heads. The gradient norm
before clipping was 7.5942; clipping to 1 kept the update bounded. This verifies
the update path; one batch does not demonstrate generalization.

That copy was discarded. The full model started from fresh seed-42 weights,
trained jointly on all 9,324 H=10 Training examples, and used 2,879 Validation
examples. Five epochs × 292 batches = 1,460 full-run optimizer updates. The
separate diagnostic made one additional update to a discarded model. The last
batch has 12 examples and is retained. No Testing file was loaded by the trainer.

Configuration is `configs/movement_model.json`: ten past positions and ten
future velocity steps, CPU/8 PyTorch threads, batch 32, Adam learning rate 5e-5,
64-unit shared LSTM, 96-dimensional Transformer, two layers/four heads, dropout
0.1. This is our existing small adaptation, not the full NETS architecture.
No data was reimported or prepared again. Positions are direction-normalized
feet; there is no fitted scaling. Whole games retain the provisional 6/2/2 split.

## Measured results

| Epoch | Training velocity MSE | Validation velocity MSE |
|---|---:|---:|
| 1 | 18.1410 | 17.8098 |
| 2 | 17.2516 | 17.1709 |
| 3 | 16.6975 | 16.5794 |
| 4 | 16.0658 | 15.8143 |
| 5 | 15.4354 | 15.1610 |

| Validation method | Velocity MSE (ft/s)² | ADE (feet) | FDE (feet) |
|---|---:|---:|---:|
| Untrained model | 19.8479 | 2.8552 | 4.9825 |
| Trained checkpoint, epoch 5 | 15.1610 | 2.5067 | 4.4386 |
| Constant last observed velocity | 15.3443 | 1.6660 | 3.7949 |

Lower is better. Velocity MSE averages both coordinate components, every future
step, all eleven objects and all validation examples. The baseline computes
`(last_input_xy - previous_input_xy) / 0.12` for each object, repeating that
velocity for all future steps; it never sees future positions.

For position metrics, integrate velocities from the final observed position:
`predicted_xy = last_input_xy + 0.12 * cumsum(predicted_velocity)`.
ADE averages Euclidean distance from true future positions across all ten steps;
FDE measures the final step, 1.2 seconds after the last input. The evaluator
integrates the target velocities to obtain true positions; prior preparation
checks established that this reconstructs the exported future coordinates.
Metrics currently weight players and ball equally and are not separated by role.

Validation velocity MSE improved about 23.6% from random weights, and about 1.2%
relative to constant velocity. However, the baseline has lower ADE and FDE.
Thus the first model learned useful prediction behavior relative to initialization,
but has not established better trajectory forecasting than the simple baseline.
These scores do not establish that embeddings help tactic labeling. Both losses
are still falling, so five epochs do not establish convergence. A single seed,
two validation games, correlated within-game windows and provider-derived roles
limit conclusions. Do not tune on Testing games. Choosing a longer run or changing
the architecture is a subsequent experiment, not a result demonstrated here.

The epoch loop plus final validation evaluation took 21.5 seconds locally;
this excludes dataset loading, the diagnostic step and initial evaluation.

## How the code runs

`src/training/movement.py` now performs these steps within `train_movement()`:

1. Check explicit opt-in; load only Training and Validation from saved pairs.
2. Create the model and Adam; reserve a new directory without overwriting runs.
3. Verify a single real-batch update on a disposable model copy.
4. Evaluate the initial model and constant-velocity baseline on Validation.
5. Call `run_epoch()` for training and validation five times. Only training calls
   backward, clips gradients and updates weights. Save the lowest-validation-MSE
   model and its optimizer state, configuration and source manifest hash.
6. Reload the saved best checkpoint with `weights_only=True`, evaluate it and
   save the measured results. A fresh model is used for each new named run;
   this entry point does not resume previous optimizer state.

The existing notebook preview still makes zero updates. Section 10 reads the
completed report without running training. To reproduce training deliberately
with a **new** run name from the project folder:

```bash
.venv/bin/python -u -m src.training.movement --run-name first-training-repeat --train
```

Omitting `--train` refuses training. This command performs new weight updates;
there is no need to rerun it simply to inspect the results.

## Saved artifacts

`outputs/checkpoints/movement/first-training-2026-10-22/` contains `run.json`,
`smoke_step.json`, `initial_validation.json`, `history.json`, `results.json`, and
`best.pt`. The checkpoint includes model/optimizer state and provenance. This
directory remains ignored by Git. The compact report
`outputs/training/first_training_2026_10_22.json` keeps metrics/configuration and
history in the research repository, without the weight file. No push was made.

Ten unit tests pass, including a known-answer integration test for ADE/FDE and
the last-observed-velocity baseline. The completed real run also verifies that
the saved checkpoint can be loaded and evaluated.
