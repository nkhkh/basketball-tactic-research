## 11. Read this first: training explained without an AI background

Our current task is **movement prediction**. Give the computer the recent x/y
positions of ten players and the ball, and ask it to predict their future
velocities. We know the actual future from the recording, so we can measure
its mistakes and adjust it. We are not yet teaching pick/handoff categories,
training a language model, or proving that the embeddings recognize tactics.

### A. What is one example?

An **example** (also called a sample) is one short piece of recorded basketball:

- **Input:** ten past snapshots, with eleven objects and two coordinates each.
- **Target:** ten actual future velocity vectors for those same objects.
- **Metadata:** source game/frame IDs and roles, kept for tracing the example.

The dataset records 25 frames per second (**fps**): one frame every 0.04 seconds.
We keep every third frame, giving **0.12 seconds between selected snapshots**.
Ten past positions have nine gaps and span 1.08 seconds. Ten future velocity
steps extend 1.2 seconds after the last input. Together the selected first input
and final future position span 2.28 seconds, not exactly two seconds.
**L=10** means history length; **H=10** means future prediction horizon.
The H20/H40 exports are longer-future alternatives, not extra independent games.

All raw frames between the first past and last future frame were checked before
export, including frames skipped by downsampling. Players/ball must have finite
coordinates; the same ten players, period and possession must continue. All ten
players must stay in the attacking half; the ball may cross midcourt. Detected
and provider-extrapolated positions are accepted; our code adds no interpolation.
Everything is rotated together so the attacking basket is toward negative x.
**Preprocessing** means these data-selection/transformation steps before learning.

### B. What do arrays, tensors and shapes mean?

A **vector** is an ordered list of numbers. A **feature** is a value representing
some aspect of an observation, either provided (such as x) or learned internally.
A **tensor** is a container of numbers with named-by-position axes. A **shape**
lists how many entries each axis contains. This is indexing, not a prediction.

| Tensor shape | Read it in this order |
|---|---|
| `[10,11,2]` | Ten times, eleven objects, x/y |
| `[32,10,11,2]` | 32 separate examples, ten times, eleven objects, x/y |
| `[32,11,64]` | 32 examples, eleven objects, 64 learned features per object |

Slots 0–4 are attackers, 5–9 defenders, and 10 the ball. For example,
`x[0,3,2,1]` is the y coordinate of attacker slot 2 at past time 3 in example 0.
Python starts indexing at zero. Player ordering is stable inside an example.
Numeric player IDs are not supplied as input features.

`float32` means each number uses a 32-bit floating-point representation, which
can store decimals. **NumPy** is a numerical-array library; **PyTorch** provides
tensors and the machinery for learning neural-network weights. Our loader uses
`torch.tensor(...)` directly on saved JSON lists. There is no NumPy learning
stage. **CPU** means these calculations run on the computer's main processor.

### C. Which games can teach the model?

| Partition | Games | H10 examples | Purpose |
|---|---:|---:|---|
| Training | 6 | 9,324 | Change weights using prediction errors |
| Validation | 2 | 2,879 | Monitor progress, adjust learning rate, choose checkpoint and stopping |
| Testing | 2 | 2,881 | Evaluate the selected model after all training decisions are finished |

We assign whole games, not random neighboring windows, to these groups.
**Data leakage** would mean letting information from an evaluation set influence
learning or selection. Keeping all overlapping source frames in their game's
partition prevents frame overlap between groups. Teams/players can still recur
across games; this is not a test of unseen teams. Many windows from one game
are correlated, so the number of examples is not the number of independent games.

The Testing set was unused in the five-epoch pilot. For the full run, we first
finish training using only Training and Validation, reload the best checkpoint,
then evaluate Testing once. Once these scores have been inspected, the set is
no longer an unseen benchmark for subsequent research decisions. We must disclose
that exposure in later experiments and avoid repeatedly tuning to its results.

### D. Batch, step and epoch: three different things

A **batch** is a small group of examples processed together. We use 32.
An **optimizer step** is one weight update after one Training batch.
An **epoch** is one complete pass through every Training example.

With 9,324 examples and batch size 32, there are **292 batches per epoch**:
291 full batches of 32, followed by 12 examples. We retain that final batch.
An epoch therefore makes 292 weight updates. Validation batches do not update
weights. Training examples are shuffled between epochs; their internal time
order is preserved. Seeing the same data again is how the current model gradually
improves; it does not create new independent examples.

The five-epoch pilot made 1,460 updates. The full run permits up to 200 epochs
and can stop earlier. A larger number of epochs is not automatically better:
the model can begin memorizing Training details that do not help other games.
That is **overfitting**. **Generalization** means performing well on separate games.

### E. What exactly are we training?

A **neural network** is a composition of mathematical operations with adjustable
numbers called **parameters** or **weights** (including bias offsets). Our model
has **207,260 parameters**. These begin with randomized values. Training changes
them; it does not edit the recorded coordinates.

The complete path is:

`past positions → shared LSTM → role indicators → Transformer → velocity heads`

**LSTM** stands for Long Short-Term Memory. It is a recurrent network: it reads
one time step, updates an internal memory, then reads the next. Gates are learned
operations controlling what information to keep or replace. Our LSTM receives
two coordinates per step and returns a final **hidden state** with 64 numbers.
This vector is an **embedding**: a numerical summary whose useful content is
learned through the prediction task. Those 64 numbers do not have preset meanings
such as speed, direction or a tactic label.

**Shared** means every player and the ball use the same LSTM parameters, applied
separately to each object's history. With 32 examples and eleven objects, the
code temporarily presents 352 histories to the LSTM. Memory starts at zero for
each history; it does not carry across unrelated examples.

**Role encoding** adds `[1,0,0]` for attacker, `[0,1,0]` for defender or `[0,0,1]`
for ball. This is **one-hot encoding**: one category indicator is on. Roles come
from the provider's possession metadata, an assumption of our current experiment.
We join these three values to each 64-value embedding, producing 67 values.

A **linear layer** computes weighted sums plus offsets. Our **projection** layer
maps those 67 values to 96 so they fit the Transformer's chosen dimension.
Changing dimensions does not by itself teach meaning; training adjusts the weights.

The **Transformer** lets each object's representation incorporate the other
objects in the same example. **Self-attention** calculates learned, input-dependent
weights for combining their representations. Four **attention heads** are four
parallel learned combinations; they are not four players or named basketball
relationships. Each uses 24 of the 96 features. We stack two Transformer **layers**,
meaning two successive rounds of attention and processing. Here attention is
across eleven objects, not across raw frames; the LSTM already summarized time.
It returns 96 context features per object.

The standard Transformer block also uses a **feedforward network** (weighted
layers applied to each object's features), **ReLU** (keeps positive values and
sets negative ones to zero), **residual connections** (add earlier features back
to a block's output), and **layer normalization** (rescales internal features).
Internal layer normalization is different from rescaling court coordinates.
**Dropout 0.1** randomly zeros some internal values during training to discourage
reliance on one particular feature. It is switched off for evaluation.

A **prediction head** is the final small network that translates features into
the answer. Attackers share one head; defenders share another; the ball has a
third. For H10 each produces twenty numbers per object: ten vx/vy pairs. We
reshape these to `[batch,10,11,2]`. All ten future steps are predicted at once;
the code does not repeatedly feed a predicted position back as the next input.

**Pooling** combines many vectors into one. We sum the five attacker context
vectors, sum the five defender vectors and append the ball vector: 96+96+96=288
numbers per example. This group embedding is available for later classification
or language alignment; no tactic classifier or alignment module is trained here.

### F. What is the correct answer, and what does loss mean?

Velocity has direction: `vx = change_in_x / elapsed_time`, with an analogous vy.
For each target step we subtract the previous sampled position and divide by
0.12 seconds. The first future step uses the final past position. Coordinates
are feet, so velocity is **ft/s**, feet per second. The provider's scalar speed
is not our target because it does not include x/y direction.

**Loss** is a numerical measure of prediction error used for learning.
**MSE**, mean squared error, squares each predicted-minus-actual component and
averages all components. If actual vx is 5 and predicted vx is 3, that term is
`(3−5)² = 4`. Squaring makes large errors matter more and avoids positive and
negative errors canceling. Its unit here is **(ft/s)²**. It is not an accuracy
percentage. Lower is better; zero would mean exact velocity predictions.

The future target enters the error calculation, not the model's input. This
movement task needs no tactic labels. It is called **self-supervised learning**
because the recording itself supplies the learning target.

### G. Read the actual training code

The following lines are the central operations in `run_epoch()` in
`src/training/movement.py` (conditional checks omitted here for readability):

```python
for batch in loader:
    x, target = batch["input"].to(device), batch["target"].to(device)
    optimizer.zero_grad(set_to_none=True)
    prediction = model(x)
    loss = nn.functional.mse_loss(prediction, target)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()
```

`loader` supplies each batch; `.to(device)` puts numbers on CPU in this run.
`model(x)` calls the model's **forward pass**: LSTM, Transformer and heads compute
predictions using the current weights. `mse_loss` compares them to the target.

A **gradient** describes how changing a weight would change the loss locally.
`loss.backward()` performs **backpropagation**, calculating gradients through the
heads, Transformer and LSTM. This is why the whole model learns together; we do
not train only the heads. `zero_grad()` clears old batch gradients so they do
not accidentally accumulate. **Gradient clipping** limits their combined norm
to 1 if necessary, reducing the effect of unstable, excessively large updates.

An **optimizer** uses gradients to update weights. We use **Adam**, an algorithm
that tracks recent gradients and their sizes to adjust updates for each weight.
`optimizer.step()` makes the actual update. A **learning rate** controls update
size. Initially ours is 0.00005 (`5e-5` in scientific notation); this is not a
fraction of examples and not a promised reduction in error.

Validation performs the forward pass and error calculation without backward or
optimizer steps. `model.eval()` disables training behaviors such as dropout;
`torch.no_grad()` disables gradient recording. These are separate controls.
Epoch losses weight every target element equally, including the shorter final
batch. Training loss is collected as weights change through the epoch and with
dropout active; Validation loss uses the end-of-epoch weights with dropout off.
This is why the two reported losses are not identical measurements.

`train_movement()` surrounds this batch loop: loads data, builds the model,
sets up Adam, repeats epochs, saves checkpoints and performs final evaluation.
The **Dataset** class reads/validates examples; the **DataLoader** groups them.
`MovementModel.__init__()` defines components; `encode()` returns embeddings;
`forward()` produces predictions. `__init__` runs when creating an object, and
`self` refers to that object. `permute`, `reshape` and `stack` rearrange/collect
tensor axes; `cat` joins features; they do not perform learning on their own.

### H. How does the full run know when to stop?

Our fixed full-run settings are saved in `configs/movement_full.json`:

| Setting | Value | Meaning |
|---|---:|---|
| Maximum epochs | 200 | Upper limit, not a claim that learning needs 200 |
| Early-stopping patience | 15 | Stop after 15 epochs without meaningful Validation improvement |
| Minimum improvement | 0.001 | Absolute Validation MSE decrease needed to reset patience |
| Learning-rate scheduler patience | 5 | After six non-improving epochs, halve the rate |
| Minimum learning rate | 0.000001 | Stop shrinking the rate below this value |
| Random seed | 42 | Reproduce randomized initialization/shuffling on this setup |

A **scheduler** changes learning rate over time. `ReduceLROnPlateau` halves it
when Validation improvement stalls; **plateau** means little further progress.
**Early stopping** ends training if further epochs do not meaningfully help.
The best checkpoint is saved whenever Validation MSE reaches a new lowest value,
even if that small decrease is below the early-stopping threshold. These are
different rules: patience avoids endless negligible changes, while the checkpoint
retains the numerically lowest score. **Convergence** means settling toward a
stable solution; our stopping rule is practical evidence of a plateau, not a
mathematical guarantee of the globally best possible model.

We begin this full run from seed-42 weights, not from a partially resumed pilot.
**Hyperparameters** are choices we set rather than weights the model learns:
batch size, architecture, learning rate, patience and maximum epochs. The test
scores do not choose them. The original full run used one seed and one configuration;
the matched repeats and conditional continuation appear in section 15. This is
not an exhaustive search for the best possible architecture.

### I. How do we judge the finished model?

The **constant-velocity baseline** assumes every object continues at the velocity
calculated from its last two observed positions. A baseline is a simple reference
to check whether the learned model adds value. It uses only past observations.

**ADE**, average displacement error, is the average Euclidean distance (straight
line distance on the court) between predicted and actual future positions.
**FDE**, final displacement error, measures that distance at the final step,
1.2 seconds ahead. Both are in feet and lower is better. We obtain predicted
positions by starting at the last observed position and accumulating each
predicted velocity multiplied by 0.12 seconds. This is numerical **integration**.
Small directional velocity biases can accumulate, so lower velocity MSE does
not always imply lower position error. We report all three measurements.

The original aggregate scores weight all eleven objects equally; section 13 now
separates attacker, defender and ball errors on Validation. **Checkpoint selection** uses Validation velocity MSE,
the same objective as training, not whichever test metric happens to look best.
Final Testing compares that frozen choice with the same baseline on the same
2,881 examples. There is no Testing gradient calculation, weight update, stopping
decision or later checkpoint selection.

### J. What is saved, and what is safe to open?

A **checkpoint** (`best.pt`) stores learned weights and optimizer state. `run.json`
records configuration, versions, source-code/data hashes and game assignments.
A **hash** is a fingerprint used to detect changed inputs. `history.json` records
losses, time and learning rate for each epoch; `results.json` records the selected
epoch and final metrics. JSON is a readable text format for structured data.
The compact result report is kept separately from ignored large model weights.

Opening this notebook reads saved results. The example/model-preview buttons
make no weight updates. Training requires explicit `--train` / an explicit
`allow_weight_updates=True` call; the final test also has a separate opt-in.
No notebook cell automatically starts training. The original five-epoch results
are retained as history; the longer run's results appear in section 12.

The trained LSTM/Transformer can now output **learned embeddings**, but good
forecasting does not prove good tactic recognition or language understanding.
Those remain separate downstream experiments. Training longer also cannot
replace independent games when assessing how broadly the method generalizes.
