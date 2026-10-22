# Our saved movement encoder — epoch 277

Saved on 22 October 2026 at the user's request. This is the selected movement
representation for our first language-alignment experiment. The methodology can
still change. No language alignment has been trained. At export there was no
tactical classifier; a subsequent frozen-feature diagnostic probe is documented
in EMBEDDING_PROBE.md and notebook sections 17–18.

## Why this epoch?

An **epoch** is one pass through our 9,324 Training examples. At each epoch we
also measured errors on 2,879 separate Validation examples, without updating
weights from those examples. We selected the checkpoint with the lowest
Validation velocity mean squared error (MSE): square each predicted vx/vy error,
then average over examples, future times, objects and coordinates. Lower is better.

| Validation measure | Original selected epoch 198 | Selected epoch 277 |
|---|---:|---:|
| Velocity MSE, (feet/second)² | 7.3206 | **7.1815** |
| Average displacement error (ADE), feet | 1.1666 | **1.1309** |
| Final displacement error (FDE), feet | 2.5633 | **2.5098** |

ADE averages the distance between predicted and actual future positions across
the ten future steps; FDE measures that distance at the final step, 1.2 seconds
after the last observed position. Positions are recovered by integrating velocities.
These scores include all ten players and the ball. Epoch 277 improved MSE by
about 1.90%, ADE by 3.06%, and FDE by 2.09% relative to epoch 198.

It had the lowest Validation MSE among the evaluated checkpoints from the three
200-epoch seeds and the longer seed-42 run. The three shorter runs were similar,
which supports repeatability on this split. We extended only seed 42; we have not
established repeatability of the longer-run improvement across seeds.

Training ended at epoch 278 after 15 epochs without an improvement of at least
0.001 over the early-stopping reference. A smaller numerical improvement can
still save a best checkpoint without resetting that patience counter. That is
why epoch 277 was saved even though early stopping followed at 278. The last
epoch is not automatically the best one.

This is our best **observed movement-prediction checkpoint under this selection
rule**, not proof of optimal tactic or language representations. The extension
was a disclosed legacy warm restart from epoch 198, not an exact uninterrupted
continuation. We did not consult Testing again. The original epoch-198 Testing
scores must not be reported as this encoder's results.

## What was saved?

`outputs/checkpoints/encoders/movement-epoch-277-v1/encoder.pt` contains the
learned shared LSTM, role projection, Transformer and role buffer: **173,504 fixed
parameters**. It excludes the future-velocity prediction heads, optimizer state
and training-resume state. All original complete checkpoints remain available.

`outputs/training/frozen_encoder_manifest.json` records the source checkpoint,
epoch, hashes, model configuration, selection scores, input contract and checks.
A companion `encoder.json` beside the weights records export provenance. Weights
are saved locally under a Git-ignored directory; committing source code alone
will not back them up to GitHub.

Input remains `[batch,10,11,2]`: ten observed positions sampled every 0.12 seconds,
five attackers, five defenders and ball, normalized x/y in feet with attack toward
negative x. The existing selection and ordering rules still apply. Neither future
positions nor tactic labels are encoder inputs.

| Output | Shape | Meaning |
|---|---|---|
| `individual` | `[batch,11,64]` | LSTM history features for each object |
| `context` | `[batch,11,96]` | Transformer features incorporating other objects |
| `pooled` | `[batch,288]` | Attacker feature sum + defender feature sum + ball |

The 288 numbers are features, not words or predefined named basketball concepts.
The eventual choice between object features and pooled group features is still
an experiment-design decision; saving both does not choose it automatically.

## What does frozen mean, and why use it?

During movement training the LSTM and Transformer changed together to improve
future prediction. Now we keep those learned weights fixed while a later
**projector** (a trainable mapping to a language representation) learns to use
their outputs. Think of keeping our movement reader stable while teaching a
new translator to connect its numerical features to language.

Freezing preserves the movement representation, reduces gradient storage and
training work, and gives us a consistent starting point for comparing a
movement-only approach with a language-informed approach using the same encoder.
It does not guarantee that language alignment will improve classification.
Fine-tuning the encoder could later be a separate controlled experiment.

A saved `.pt` file does not freeze parameters by itself. Our loader explicitly
sets `requires_grad=False`, keeps the encoder in evaluation mode (dropout off),
and computes its features without constructing a gradient graph. It also keeps
the encoder in evaluation mode when a containing trainable model calls `.train()`.
The later connector must remain outside this no-gradient scope so it can learn.

```python
from src.models.frozen_encoder import load_frozen_encoder

encoder = load_frozen_encoder(
    "outputs/checkpoints/encoders/movement-epoch-277-v1/encoder.pt"
)
features = encoder(history_tensor)  # float32 [batch,10,11,2]
group_features = features["pooled"]  # [batch,288]
# Later: connector(group_features), with gradients enabled for that connector.
```

`src/models/frozen_encoder.py` reuses the existing `MovementModel.encode`
calculation, avoiding a different feature formula during export. Its test verifies
exact feature preservation, frozen weights, dropout staying off and gradients
reaching a dummy connector. The exported real model was also checked against
the source on Training sample `114086:614:h10`: all three outputs matched exactly.
This check performed no weight updates or new Testing evaluation.
