# From prepared trajectories to a trainable model

PyTorch 2.14.1 is installed in the project's Python 3.11 `.venv` and pinned in
`pyproject.toml` and `requirements.lock.txt`. NumPy 2.4.6 is included for PyTorch's
array integration. The first five-epoch movement run completed on 22 October 2026. See FIRST_TRAINING.md.
The methodology is still evolving. This is a small NETS-style first trial,
not a faithful reproduction or a model that already understands tactics.

## Follow the data through the code

1. `src/data/movement_pairs.py` already extracted and saved the valid examples.
   We read these exports; installing PyTorch does not download or prepare them
   again. See MOVEMENT_PRETRAINING.md for raw-frame selection and calculations.
2. `src/data/torch_dataset.py`: `MovementDataset` reads one partition and one
   horizon, checks that the audit and split hashes still match, and converts
   position histories and velocity answers into float32 tensors. Metadata and
   player IDs stay outside the model inputs. Only that partition's files load.
   Selected tensors are held in memory, so shuffling does not repeatedly decompress
   files. H=10 Training contains 9,324 examples (roughly 16 MB of tensor values).
3. `make_loader()` groups examples into batches of 32. A tensor is an array on
   which PyTorch can perform numerical operations and calculate gradients.
   `[32,10,11,2]` means 32 examples, ten past snapshots, eleven objects, x/y.
   Training order is shuffled reproducibly; validation order stays fixed.
4. `src/models/movement.py`: `MovementModel.encode()` reshapes the batch into
   352 independent object histories. One shared LSTM reads each object's ten
   positions in time order and returns 64 numbers. These are the individual
   movement embeddings, shape `[32,11,64]`. Its memory starts from zero for each
   history; it does not carry state between unrelated windows.
5. Each embedding gets three role indicators: attacker, defender or ball.
   A linear layer maps those 67 numbers to 96. The Transformer then sees all
   eleven objects together and returns `[32,11,96]` context embeddings. Its
   attention operates across objects; temporal information came from the LSTM.
6. `forward()` sends these embeddings through three small prediction heads,
   one shared across attackers, one across defenders, and one for the ball.
   Output `[32,10,11,2]` is ten predicted future vx/vy values in ft/s. The real
   targets have exactly that shape. H=20/40 are supported alternatives.

`encode()` also sums attacker embeddings, sums defender embeddings, and appends
the ball embedding: `[32,288]`. This is an available group representation for
later experiments. Before training it contains random-model features; it is
not a learned or evaluated basketball representation. Language alignment and
tactic classification have not been implemented.

## What the future training function does

`src/training/movement.py` contains two functions:

- `run_epoch()` goes through batches. It calculates mean squared error between
  predicted and actual future velocities. During training, `loss.backward()`
  calculates how each weight contributed to the error; Adam adjusts those
  weights. Gradients flow through the heads, Transformer **and LSTM together**.
  This is joint movement prediction, rather than two separately trained models.
  Gradient norm clipping at 1 limits unstable updates. Validation uses no
  gradients and no weight updates; epoch MSE weights every target element equally.
- `train_movement()` constructs the datasets, model and optimizer, then runs
  the configured epochs. It refuses to run unless `allow_weight_updates=True`
  is explicitly supplied. The notebook does not call it. It reads only Training
  and Validation; Testing is reserved for a later evaluation step.

`configs/movement_model.json` selects CPU, H=10, seed 42, batch 32, Adam learning
rate 0.00005 and five epochs. An epoch is one full pass through Training.
Five epochs is a proposed smoke trial, not a convergence claim. We use a 64-unit
single-layer LSTM and two Transformer layers with four attention heads and
96-dimensional features to keep the first local trial manageable. These sizes,
the extra role projection and standard PyTorch Transformer block are explicit
adaptations from NETS. No fitted coordinate scaling has been added; existing
direction-normalized coordinates remain in feet.

When explicitly run later, a new run directory under ignored
`outputs/checkpoints/movement/` will contain `run.json` (configuration, versions,
data hashes and split), `history.json` (epoch losses), and `best.pt` (the lowest
validation-MSE weights and optimizer state). Existing run names cannot be
overwritten. The first checkpoint is saved under `first-training-2026-10-22/best.pt`. Validation MSE is
a movement diagnostic; it does not measure tactic labeling accuracy. Position error metrics and a constant-velocity baseline are now included; see FIRST_TRAINING.md.

## Inspect it in marimo

Open `notebooks/movement_pretraining.py` using `.venv/bin/marimo edit`.
Sections 1–6 explain the source data and answers. Section 7 converts one selected
example to tensors. Section 8 has an explicit button that loads an H=10 Training
batch, constructs a random model, and displays embeddings, predictions and MSE.
It uses evaluation mode and `torch.no_grad()`: zero weight updates. This preview
uses the model config, independent of the exploration example's selectors.
Section 9 explains training; section 10 reads the saved first-run results. Neither opening the notebook
nor pressing the preview button starts training.

Official references: [PyTorch datasets and loaders](https://docs.pytorch.org/docs/2.14/data.html),
[LSTM](https://docs.pytorch.org/docs/2.14/generated/torch.nn.LSTM.html),
[TransformerEncoder](https://docs.pytorch.org/docs/2.14/generated/torch.nn.TransformerEncoder.html).

## Full-run update — 22 October 2026

Completed 200 epochs using `configs/movement_full.json`, with validation-based
checkpoint selection, learning-rate scheduling and a 15-epoch early-stopping
rule. The epoch cap was reached; best checkpoint was epoch 198. Final Testing
was explicitly authorized and performed once after selection. Read FULL_TRAINING.md.
Notebook section 11 embeds TRAINING_WALKTHROUGH.md with beginner explanations;
section 12 reads the completed full-run results. The original five-epoch config
and pilot remain for comparison. Testing is no longer an unseen benchmark.
