# Labeled-data fine-tuning: two separate experiments

25 October 2026. The user authorized (1) NETS-style encoder/classifier fine-tuning,
then (2) joint encoder/MLP/classifier fine-tuning with Qwen frozen. Results are
recorded separately. These are task-training experiments, not a new V2
movement-language alignment stage or exact reproductions of the papers.

## Shared data and fixed rules

Use the same 565 Training scenes (450 picks/115 handoffs), 184 Validation scenes
(135/49), six/two disjoint source games and earlier clean one-event-per-possession
selection. No Testing use, new dataset import or expansion to correlated event
windows. The labels are provider families; picks includes pick-and-pop. Input is
ten normalized x/y snapshots spanning 1.08 seconds, with all eleven objects in
the movement encoder. See ACTIVITY_CLASSIFICATION_V1.md for source quality rules.

Both start independently from the original epoch-277 encoder. The joint branch
also starts from the original V1 MLP, not the NETS-updated encoder or an earlier
activity-adapted diagnostic checkpoint. Original weights and reports are preserved.

Maximum 30 epochs, early-stopping patience 8, meaningful Validation balanced-accuracy
improvement >.001. Select the highest Validation balanced accuracy, with exact ties
resolved by lower weighted cross-entropy. Tie-only loss improvements do not reset
primary-metric patience. Use Adam with encoder/MLP learning rate 1e-5, head rate .001,
head L2 .01, batch 8 / micro 4, separately clipped component gradients at 1. Scaling is
fitted on each branch's initial Training features only and held fixed. No scheduler/search.
Encoder dropout .1 is enabled during training and disabled during evaluation.

Validation is now used each epoch for selection. It is previously used development
data; this is not an independent test. These runs have a different protocol from
the earlier fixed eight-epoch comparisons and can use different realized training times.

## 1. NETS-style encoder fine-tuning — complete

Trajectories → trainable LSTM/Transformer → separate team sums + ball → linear
activity classifier. All encoder components and the classifier learn from activity
labels. No MLP connector or Qwen is used. The head has 288 inputs and 2 outputs.
This follows the task-fine-tuning and pooling principles using our existing small
architecture; it is not a reproduction of the original NETS size/data/setup.

Selected epoch 10; stopped at 18 after patience 8; 1,278 optimizer updates.
Runtime 14.8 seconds on CPU. Training balanced accuracy 82.7%, Validation 76.2%,
Validation macro F1 74.8%. Confusion matrix rows actual picks/handoffs:
`[[112,23],[15,34]]`: 112/135 picks and 34/49 handoffs recognized.

Validation game 179612: 84.7% balanced accuracy; game 184439: 66.9%. The original frozen
movement+ball linear probe scored 70.3% on the same Validation scenes. This new
Validation-selected task-training run improves that recorded score, but changes
encoder trainability, optimization, dropout and checkpoint selection; it is not
an isolated causal comparison of one factor.

Report: outputs/classification/activity-finetune-nets-2026-10-25/results.json.
Selected model: ignored outputs/checkpoints/classification/
activity-finetune-nets-2026-10-25/best.pt. Initial/last states and evaluation features
are also saved. Source encoder weights remain unchanged.

## 2. Joint encoder + V1 connector + classifier — complete

Trajectories → trainable LSTM/Transformer → trainable shared V1 MLP → frozen Qwen
→ trainable classifier. Gradients pass through Qwen's computations without
updating Qwen weights. The encoder can now change what it represents to help
activity recognition, rather than remain specialized to forecasting.

Use the same ten separately named player tokens and fixed instruction as earlier
V1 classification. Ball is indirect through encoder context, while NETS-style
pooling has an explicit ball vector. Qwen produces no generated answer/reasoning.
Read the last input token's final hidden state; head 1024 → 2. Run on MPS, whereas
NETS-style runs on CPU. Readouts, direct ball access, parameters and realized compute
differ, so this is a practical method comparison rather than a pure LLM ablation.

This branch is our extension: SensorLLM's official task stage trains its projector
and classifier with its time-series encoder frozen. Here the movement encoder also
learns, as explicitly requested. Do not call it a faithful SensorLLM reproduction.

Selected epoch 6; stopped at 14 after patience 8;994 total optimizer updates. The
selected checkpoint contains the first 426 updates; the later epochs are preserved
in last.pt/history but are not part of the selected model. Runtime 1,011.6 seconds
(16.9 minutes) on MPS. Training balanced accuracy 87.3%, Validation 65.0%, macro F1 65.2%.
Validation confusion `[[112,23],[26,23]]`: 112/135 picks and 23/49 handoffs recognized.
Per-game Validation balanced accuracy 69.3% and 58.8%. Qwen weights remain unchanged;
all 30 encoder parameter tensors, all 4 MLP tensors and both head tensors changed.

Report: outputs/classification/activity-finetune-joint-2026-10-25/results.json.
Selected model: ignored outputs/checkpoints/classification/
activity-finetune-joint-2026-10-25/best.pt. Initial/last checkpoints and evaluation
features are saved separately from the NETS-style run and all previous experiments.

## Implementation and protection against accidental freezing

src/models/activity_finetuning.py provides a separate trainable loader. Simply
setting requires_grad=True on our frozen wrapper would be insufficient because
its forward method has no_grad and its train override forces evaluation mode.
The new loader copies encoder_state without those restrictions; the original
frozen loader is unchanged. Forecast heads are not included or trained.

Tests verify source/copy feature agreement within float32 roundoff, encoder weight
updates without source mutation, encoder/MLP gradients through a tiny frozen Qwen,
checkpoint selection rules and actual MacGPU LSTM backward support. CPU suite:
49 passed / 1 GPU skip; host-specific suite 4/4 passed. Source snapshots/config/data hashes
are saved; every requested trainable parameter must receive a positive finite
first-batch gradient, and selected weights must change. Qwen versions/grad flags
are checked for the joint branch. Checkpoint reload predictions are verified.

Explicit commands:
`.venv/bin/python -m src.training.activity_finetuning --branch nets --train`
then `.venv/bin/python -m src.training.activity_finetuning --branch joint --train`.
Ordinary notebook browsing never executes them. Results belong to separate
folders, and earlier Testing scores must not be attributed to these models.

## Interpretation rules for both experiments

All 565 Training activity labels supervise every trainable component in these
runs. A fine-tuned encoder is therefore no longer an activity-label-free feature
extractor. Future reduced-label comparisons must restart from the original
movement-pretrained encoder and original V1 alignment, not these all-label copies.

The two selected Validation results compare practical pipelines. They do not
isolate a single factor: dimensions, explicit ball access, CPU/MPS execution,
parameter counts and realized training budgets differ. Validation has been used
for many project decisions and now for epoch selection, so these are development
scores, not independently confirmed generalization or significance results.

Fine-tuning is supervised specifically for activity labels. We do not assume it
preserves original forecasting accuracy, movement-QA behavior or direct LLM
activity generation; those are different evaluations and are not run here.
Original forecasting/alignment checkpoints remain available for those purposes.
No automatic new run, Testing evaluation or model promotion follows these scores.

## Both recorded results

| Experiment | Train balanced accuracy | Validation balanced accuracy | Validation macro F1 | Handoffs recognized | Selected / stopped epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| NETS-style encoder + pooled classifier | 82.7% | 76.2% | 74.8% | 34/49 | 10 / 18 |
| Joint encoder + V1 MLP + classifier, Qwen frozen | 87.3% | 65.0% | 65.2% | 23/49 | 6 / 14 |

The NETS-style run scored 11.22 percentage points above the joint route in selected
Validation balanced accuracy. Both recognized 112/135 picks in aggregate; the
NETS-style model recognized 11 more handoffs (34 vs 23). These are class totals, not a
claim that both models chose identical individual pick scenes.

The NETS-style source task run stopped after 18 epochs / 1,278 updates; its selected
checkpoint at 10 contains 710 updates. The joint source run stopped after 14 epochs /
994 updates; its selected checkpoint at 6 contains 426 updates. The same maximum and
patience policy does not imply equal realized compute.

The NETS-style score 76.2% exceeds the earlier frozen pooling reference 70.3%; its
small Training/Validation gap (82.7% vs 76.2%) is more favorable than the joint gap
(87.3% vs 65.0%). Joint fine-tuning did not show an added benefit here. Its score is
also below the earlier fixed eight-epoch frozen-encoder/V1-MLP adaptation 68.5%, but that
uses different dropout, microbatching, optimization/selection and encoder training.
Do not attribute the whole difference to any single component or claim universal
harm from fine-tuning an encoder.

Simple geometry's original 78.8% Validation reference remains higher than both new
models. Different readouts, direct ball access, parameter counts, optimization
and development selection limit causal claims. All scores are on repeatedly used
Validation games; no Testing scores or significance claims are produced here.

### Verification and model preservation

Both initial encoder state dictionaries were compared and match bit-for-bit.
The joint initial connector exactly matches original V1. The frozen originals'
file hashes are unchanged. Initial NETS features matched the cached source exactly;
the joint initial hidden features differed by at most .00103 between CPU-encoder
cached features and native MPS execution, within the declared float32 tolerance.
Every requested component received a nonzero finite first-batch gradient; all
selected trainable parameter tensors changed. Qwen had no parameter gradients or
version changes during the joint run.

Each result folder has its own results.json, history.json, verification.json and
inspected learning_curve.png. The verification replays checkpoint ranking and
patience, checks code/artifact hashes, reconstructs all saved Training/Validation
predictions/metrics without inference or fitting, and verifies unchanged scaling.
A combined index is saved as
outputs/classification/activity-finetuning-comparison-2026-10-25.json; it does not
merge model weights or replace the separate reports.

Notebook sections 37 and 38 show the two experiments independently, with histories,
confusion matrices, per-game results and this explanation. Both training processes
have exited. No automatic extra training, model promotion, V2 alignment, new
Testing evaluation or larger download is queued.
