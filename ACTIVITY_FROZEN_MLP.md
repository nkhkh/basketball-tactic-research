# Activity classification with the original V1 MLP frozen

The user clarified the intended experiment: adapt the movement encoder and the
activity classifier while preserving the learned V1 translation MLP. The earlier
movement-only NETS-style run remains a useful baseline; it was not this variant.

## What learns, and why

Tracking → **trainable LSTM/Transformer encoder** → **frozen V1 MLP** →
**frozen Qwen** → **trainable linear activity classifier**.

The encoder turns ten observed positions per object into contextual movement
vectors. The shared MLP maps each of the ten player vectors from 96 values to
Qwen's 1,024-value input space. Qwen combines the named players with a fixed
instruction; its last input token's hidden state feeds the two-class head.
The ball influences the encoder context but has no separate language token.

For example, the true label might be handoff, while the classifier initially gives
handoff a low score. Weighted cross-entropy measures that error. Backpropagation
calculates how changing the encoder and classifier could reduce it. The signal
passes THROUGH the MLP and Qwen's computations, but their parameters are excluded
from the optimizer and have requires_grad=False. Wrapping this path in no_grad
would incorrectly prevent the encoder from learning. The frozen MLP stays in
evaluation mode throughout; the encoder uses its original dropout during training.

This tests whether an activity-adapted encoder can work better with the preserved
translator. It does not assume that changing the encoder preserves its original
forecasting or movement-question performance; those are not reevaluated here.

## Data and protocol

Independent copies of the ORIGINAL epoch-277 movement encoder and ORIGINAL V1
MLP, not either activity-fine-tuned checkpoint. Same 565 Training scenes
(450 picks/115 handoffs) and 184 Validation scenes (135/49), with disjoint source
games. No Testing evaluation or download. Provider-generated picks/handoffs form
a closed two-class recognition task, not continuous detection or expert ground truth.

Same encoder-fine-tuning policy as the previous joint run: seed42, up to30 epochs,
patience8, batch8/microbatch4, encoder LR1e-5, classifier LR.001, Adam, headL2.01,
separate gradient clipping1. Initial Training-only feature mean/std stay fixed.
The best checkpoint maximizes Validation balanced accuracy, breaking exact ties
with lower weighted cross-entropy. Only improvements greater than.001 reset
patience. An epoch is one pass through all565 Training scenes; it is not a new
set of scenes. One epoch has71 optimizer updates.

Balanced accuracy averages pick recall and handoff recall, giving each class equal
importance despite the imbalance. For example, predicting only picks gives50%,
although ordinary Validation accuracy would be135/184=73.4%. Overfitting means
learning patterns that score well on Training but transfer less well to other games.

This is a controlled change from the joint experiment's component-freezing policy,
using its same initialization, data and settings. Different gradient norms and
selected epochs are expected. It is one seed on repeatedly consulted Validation
games, not an independent significance test. The movement-only baseline also
has different pooling, explicit ball access, head size and device.

## Implementation and saved records

`src/training/activity_frozen_mlp.py --branch frozen-mlp --train` is an explicit
entry point; the notebook never launches it. It reuses the trainable encoder
implementation without modifying the earlier trainer or its recorded source hashes.
The frozen MLP is excluded from Adam, and equality against its original tensors
is checked after loading the selected checkpoint. Qwen freeze/gradient/version
checks and original source-file hashes are also checked.

Separate reports: outputs/classification/activity-finetune-frozen-mlp-2026-10-25/.
Separate ignored checkpoints: outputs/checkpoints/classification/
activity-finetune-frozen-mlp-2026-10-25/{initial,best,last,evaluation}.pt.
The selected checkpoint is a task-specific copy, not a replacement for V1.
All565 activity labels have been used; this is not a low-label result.

Notebook39 explains this run. Notebook40 compares all activity experiments and
separates matched controls from exploratory diagnostics. Original reports retain
historical Testing scores; the overview uses only Training/Validation values so
that old Testing results cannot be assigned to new models.

## Completed result

Selected epoch6; stopped after epoch14 by patience8,
994 total updates, 16.48minutes on MPS.
Validation balanced accuracy64.95%, macroF165.24%, ordinary accuracy73.37%.
Pick recall112/135=82.96%; handoff recall23/49=46.94%.
Confusion rows=true picks/handoffs, columns=predicted picks/handoffs:
[[112,23],[26,23]]. Training balanced accuracy80.61%, ordinary accuracy84.07%.
Trainable parameters:173,504encoder +2,050classifier =175,554; zero MLP/Qwen.

The joint run also scored64.95% with the same aggregate confusion matrix, but
34 individual Validation predictions differ.
Frozen-MLP gets17 cases right that joint misses;
joint gets17 right that frozen-MLP misses.
This is a tie in the primary score, not identical outputs or evidence of superiority.
Per-game frozen-MLP balanced accuracies67.56% and60.06%.
Training score is lower than joint87.28%, reducing the Train/Val gap without
improving Validation. Both remain below movement-only fine-tuning76.18%.

All requested encoder/head parameter tensors changed. The selected MLP state is
bitwise identical to the original copied V1 MLP, its gradients stayed absent,
and Qwen freeze/version/gradient checks passed. Original source artifacts are
unchanged. The selected checkpoint reload reproduced Validation scores. No
forecasting/movement-QA preservation, new Testing or direct generation is claimed.
