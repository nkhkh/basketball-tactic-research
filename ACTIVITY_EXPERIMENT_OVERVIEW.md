# What we have tested so far

The subsequent bottleneck and label-efficiency investigation is documented in
ACTIVITY_DIAGNOSIS_SEQUENCE.md and notebook41–44. The40-row history below
preserves the earlier experiments; the newer18subset runs and post-hoc controls
are recorded separately rather than overwriting that history.

## Where these experiments fit in the research

First, movement prediction trained the shared LSTM and Transformer on tracking
histories. It learned to forecast future velocities; we selected encoder epoch277
using Validation movement loss. Its Validation trajectory error was1.13feet ADE,
compared with1.67feet for constant observed velocity. This supports learned
movement information, not activity-classification accuracy.

Second, V1 trained a separate MLP to translate per-player movement vectors into
frozen Qwen's input space through automatically calculated movement questions.
That made a usable connector, but factual language performance remained imperfect.
Our Qwen text-only investigation showed that the language model/interface also
struggled with some numerical relationship questions. Text-only reader accuracy
and embedding-based alignment accuracy are different results. V2 has not been
trained, and the larger-model download remains cancelled.

Third, the experiments below test the final **classification** question: can a
classifier distinguish provider-family picks from handoffs using these features?
Qwen produces a hidden vector, not a written activity answer. Direct LLM activity
inference remains a separate unevaluated research question.

## How to read the comparison

A classifier is a small layer mapping features to two activity scores. An encoder
is the LSTM/Transformer turning tracking into features. The MLP translates those
features to Qwen's input space. Frozen means its parameters do not change; it can
still pass gradients back to a component that learns before it.

All activity comparisons use565 Training and184 Validation scenes. **Balanced
accuracy** gives equal weight to each class: (fraction of picks found + fraction
of handoffs found)/2. Always answering pick gives50%, despite73.4% ordinary
Validation accuracy. Scores are percentages; a rise from60% to70% is10percentage
points. Training scores describe already-seen examples; Validation uses other
games. A large gap is evidence of overfitting under this split.

The main notebook tables separate the earlier movement probes and three activity protocol groups. They are a research
history, not one perfectly matched ranking. Original heads used LBFGS with a
fixed penalty. Later diagnostic heads/MLPs used eight fixed Adam epochs. Encoder
fine-tuning uses up to30 epochs and selects on Validation. Ball access, head size,
readout and hardware also differ between movement-only and language methods.
Validation has been consulted repeatedly; new Testing would not make all these
choices independent. No new Testing is run for this comparison.

## What the earlier comparisons established

- The initial movement-only probe scored70.33%, while random encoder probes
  scored70.24–73.30%. Forecasting success did not establish superior tactic
  features. Shuffled-label controls were near chance; they used permuted
  Training fit labels, so their Training scores have a different interpretation.

- Original frozen V1/Qwen features:64.02% Validation balanced accuracy, versus
  70.33% for frozen movement team sums plus ball and78.78% for trajectory geometry.
  The original language path did not beat these baselines.
- With the same eight-epoch activity budget, training the aligned V1 MLP and head
  reached68.47%, versus64.87% when only the matched head learned. This supports
  task adaptation of the connector under that budget.
- Training a fresh, unaligned MLP and head reached59.00%, versus68.47% for the
  aligned start. Prior language alignment helped this specific matched task
  training comparison; it did not establish superiority over movement baselines.
- Regularization, PCA, hidden-layer/pooling readouts, player ordering, adding a
  ball token and token rescaling were investigated separately. The notebook's
  diagnostic table includes every recorded variant, including weaker ones.
  Training-game-selected geometry reached81.19%; this differs from the original
  fixed-penalty78.78% geometry baseline. Do not substitute one protocol's score
  for the other.
- Movement-only encoder/classifier fine-tuning reached76.18%, while training the
  encoder, V1 MLP and classifier jointly through frozen Qwen reached64.95%.
  The language extension did not outperform the movement-only run on this split.

## What the frozen-MLP variant tests

Train the encoder and classifier while keeping the V1 translator and Qwen fixed.
This preserves the translator parameters and lets the encoder adapt through them.
It starts from original encoder277/V1, not earlier activity-trained copies.
It selected epoch6 and stopped at14, scoring**64.95%** Validation balanced
accuracy:112/135 picks and23/49 handoffs. This ties joint training's aggregate
score, with different individual predictions. Training balanced accuracy80.61%
is lower than joint87.28%, but Validation did not improve. Preserving the MLP
reduced fitting of Training examples without demonstrating better transfer.

The strongest current language-path result remains the fixed-eight-epoch
MLP/head adaptation68.47%. Movement-only encoder fine-tuning reaches76.18%.
The original geometry baseline reaches78.78%; its Training-game-selected
regularization variant reaches81.19%. These protocols differ, so this history
does not identify a universal best method. Our present language extension has
not demonstrated classification improvement over these movement/geometry baselines.
This is an informative negative result for the current implementation, not proof
that language alignment can never help. Direct activity generation and strict
low-label comparisons remain untested.

The full JSON overview records source hashes and unrounded Training/Validation
metrics. Historical Testing remains in the original reports only. All later
activity-tuned copies have consumed all565 labels and must not be reused as
label-free starting points for a strict low-label study.
