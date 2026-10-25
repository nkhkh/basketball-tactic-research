# Focused alignment: one identified player, net x direction

Authorized 24 October2026 after the same-fact diagnostic found accessible movement
information in frozen context embeddings, while the eleven-object Qwen interface
remained near chance on Validation. This experiment simplifies the binding and
task; it does not claim a faithful SensorLLM reproduction.

## What the model receives

The movement encoder still processes all eleven objects over ten observed samples
(0.12 s spacing, 1.08 s first-to-last). We select the queried player's 96-value context
vector from its frozen Transformer output. This vector already contains scene
context. A fresh shared 96→512→1024 projector transforms it into one Qwen input
vector. The prompt names the selected slot A1–A5 or D1–D5 and asks only about its
net x direction. Ball is present in the source scene, but never a question target
in this experiment. No y-direction or pair relationship questions are trained.

The input is name + projected vector + question. It never includes x coordinates,
net displacement, target velocity, future positions, tactic labels or the answer's
calculation. Ordinary name text binds the single vector to the player. No new
special-token embeddings are trained. The original eleven-vector interface is
preserved in its separate module.

An illustrative calculation: x starts at −15 ft and ends at −18 ft; net change = −3 ft.
Attack is negative x, so the answer is `toward`. A change of +4 ft gives `away`. Absolute
change ≤ 0.5 ft gives `unchanged`, meaning small net x change, not no movement or no
y movement. Directional examples require strictly more than 1 ft of change; the
intermediate 0.5–1 ft band including exactly ±1 ft is excluded. These provisional
margins are unchanged from the earlier controlled task, not calibrated uncertainty.

## Selection and evaluation scope

Reuse the existing H10 history exports, six Training games and two Validation
games. No raw audit/repreparation, data download or Testing source access. Choose
20 histories per player per answer for Training:10 × 3 × 20 = 600. Validation uses 5
per player per answer:10 × 3 × 5 = 150. No history is used twice within a partition.
Every player's answer counts are equal, making any constant answer per player
33.33% accurate. Sampling is deterministic seed42 hashing with game rotation.
The same previously used Validation games remain development data; this is not
an untouched final benchmark.

Every Validation scene has a same-player/same-question donor whose known answer
is different. Swaps cycle toward→away→unchanged→toward, preserving the within-class
rank. Every donor is used once, so there is no preference for a few easy donors.

## What trains and what stays frozen

Movement encoder epoch277 and pinned Qwen3-0.6B remain frozen. Qwen's backward
calculation still sends gradients to its input vector and the projector. Only
projector parameters belong to the language-alignment optimizer. Initialization
is fresh, not a continuation of either earlier projector.

Six fixed epochs, batch size 4, and 600 examples/epoch produce 900 AdamW updates. LR 1e-4,
weight decay 0.01, gradient norm clipping 1.0. An epoch is a pass through all600
Training examples; an update uses four questions. Evaluation uses batches of 8.
Full fixed-set Training and Validation token losses are measured at each epoch.
Final sixth-epoch checkpoint is saved with no Validation stopping/model selection.
An earlier lower Validation loss will be disclosed, not silently selected.

Variable answer lengths are padded on the right. Padding has attention0 and
label-100. All question/prefix labels are also-100; only answer tokens and EOS
contribute direct cross-entropy loss. `answer_nll` applies the causal one-position
shift and reports per-example sums/counts, supporting exact sequence scores and
token-weighted losses. Tests compare batched/padded results with individual
sequences and the model's own causal loss, and verify projector-only gradients.

## Same-example direct decoder references

Before Qwen alignment, fit a linear 96→3 decoder and a small 96→32→3 GELU decoder
on these exact 600 Training context vectors. Training-only standardization, same
fixed readout settings as the previous diagnostic:linear LBFGS max 500, L2 0.01;
MLP 500 full-batch epochs, AdamW lr 0.005, weight decay 0.01, seed 42. A shuffled-Training-label
linear control uses the same features and preserves total class counts.
Validation answers never enter optimization or stopping. They are used only for
scoring. Direct readouts explicitly receive the selected object vector, as does
the focused Qwen interface, but the readout predicts three classes rather than
text and uses fitted feature scaling. This is a useful reference, not an exact
matched architecture or proof of a sole failure mechanism.

## Before/after measures

- Answer-token negative log likelihood including EOS: lower is better, but alone
  does not show factual accuracy. Teacher forcing supplies earlier correct tokens.
- Three-option accuracy: rank complete permitted answer sequences by total log
  likelihood, including EOS. Equal class counts give33.33% constant-answer baseline.
- Strict generated-answer accuracy on ALL150 Validation examples: generate from
  only the one-vector/question prefix, up to 8 tokens, no sampling/no thinking.
  Normalize capitalization/whitespace/final period; extra words count wrong.
- Correct-versus-contrasting scenes: keep question/target unchanged, substitute
  the donor vector. Compare accuracy and loss against the ORIGINAL scene's truth.
  A low contrasting score is expected if the model follows the donor's different
  fact; it is not poor accuracy against that donor's own truth.
- Zero features before projection: an artificial input; biases still produce a
  vector. This control is weaker than a contrasting real movement.

Matched and contrasting scores/generation are obtained from the SAME deterministic
predictions: a donor has an identical player name/question/prompt and only its
vector differs, so its saved matched output is exactly the swapped query output.
This avoids duplicate inference. Zero features give the same option scores for
all examples of one player's question, so each of 10 player questions is evaluated
once per answer and mapped back to all 150 records. These are computation reuse,
not fitted or approximated controls.

## Code and saved records

`src/data/alignment_single_object.py` selects x-only player questions and creates
one-to-one contrast donors. The existing balanced selector gains an optional
question-spec list; its previous default behavior remains unchanged.
`src/models/single_object_language.py` contains the one-vector projector wrapper,
chat assembly, padding and causal answer loss. The old11-object projector and
assembly are preserved. `src/training/alignment_single_object.py` performs this
explicit run; `configs/alignment_single_object.json` fixes its settings.

Report/selection/history: `outputs/alignment/alignment-single-object-x-2026-10-24/`.
Local ignored weights/readouts/features: `outputs/checkpoints/alignment/alignment-single-object-x-2026-10-24/`.
Run names cannot be overwritten. Command:
`.venv/bin/python -m src.training.alignment_single_object --train`.
No notebook cell automatically trains. Source hashes, frozen checks, model/data
provenance, all 150 generated answers and decoder predictions are saved.

This experiment changes data volume, task scope, prefix and batch size compared
with earlier pilots; numerical differences are not a causal ablation of object
binding alone. One seed, selected endpoint facts and two development games limit
claims. It cannot establish general language translation, tactical recognition,
pretraining superiority, or transfer to new datasets. No further run is queued.

## Selection checks before training completion

Independent coordinate recomputation verified all 750 labels. Training game
counts are 98, 99, 101, 102, 101 and 99 in the existing sorted six-game order;
Validation has 75 histories per game. Every player/answer has exactly 20 Training
and 5 Validation histories. All histories are unique within partition; all
contrasts preserve identical question text and have a different correct answer;
the donor mapping uses every history once.

Same-example reference Validation scores: linear 109/150 = 72.67%, small MLP
101/150 = 67.33%, shuffled-answer linear 40/150 = 26.67%. These fixed reference
fits precede Qwen training and do not change its settings.

## Completed results — 24 October 2026

Six epochs / 900 updates completed in **888.24 seconds (14.8 minutes)**. The final
sixth-epoch checkpoint was saved and strictly reloaded with 574,976 finite
projector parameters. All four parameter tensors changed. Frozen encoder and
Qwen checks passed. No Testing evaluation or further training occurred.

| Measure | Before training | Final epoch 6 |
|---|---:|---:|
| Training answer-token loss | 2.8355 | 0.2563 |
| Validation correct-scene loss | 2.8165 | 0.3714 |
| Validation contrasting-scene loss | 2.8403 | 0.9872 |
| Validation zero-feature loss | 2.7906 | 1.9610 |
| Training option accuracy | Not measured | 420/600 = 70.0% |
| Validation correct-scene option accuracy | 50/150 = 33.3% | **93/150 = 62.0%** |
| Validation contrasting-scene option accuracy | 50/150 = 33.3% | 32/150 = 21.3% |
| Validation zero-feature option accuracy | 50/150 = 33.3% | 50/150 = 33.3% |
| Validation correct-scene generated accuracy | 50/150 = 33.3% | **93/150 = 62.0%** |
| Validation contrasting-scene generated accuracy | 50/150 = 33.3% | 31/150 = 20.7% |

Accuracy improved by 43 additional correct answers, or **28.7 percentage points**,
on these same selected Validation histories. Of the independently generated
answers, 64 changed from wrong to correct and 21 from correct to wrong, giving
the net gain of 43. The final option and generation accuracies happen to have
the same total; their predictions need not agree on every individual case.

Validation option accuracy by game: **43/75 = 57.3%** and **50/75 = 66.7%**. Per
player (15 cases each): A1 8, A2 10, A3 14, A4 10, A5 10; D1 8, D2 8, D3 9, D4 8,
D5 8 correct. These small counts are descriptive, not evidence of stable player-
or role-specific performance. Full before/after answers are displayed in notebook25.

The same-example direct linear decoder reached **109/150 = 72.7%**, with contrasting
inputs 14/150 = 9.3%; the MLP reached 101/150 = 67.3%. The direct linear decoder's
Training accuracy was 494/600 = 82.3%, MLP 100%, and shuffled-label linear 50.2%.
The shuffled linear Validation result was 40/150 = 26.7%. Our language connection
is therefore still **16 answers / 10.7 percentage points** behind this direct
linear reference on the selected Validation examples.

Validation loss was lowest at epoch2 (0.3601); final epoch6 was0.3714. Training
loss also fluctuated (epoch4 rose), so the history does not demonstrate steady
improvement or convergence. The final model follows the declared selection rule;
no earlier model was selected afterward using these results. We do not have
per-epoch factual accuracies and cannot infer which epoch had the best accuracy.

### What the result supports

**This is positive evidence for a limited, input-dependent movement-to-word mapping.**
A fresh projector trained on movement facts improves separate-game answers above
the balanced constant-answer baseline; contradictory real vectors reduce accuracy
substantially, and zero vectors remain at the baseline. This is more informative
than loss reduction alone. The frozen LLM can use these projected player vectors
for the restricted question: toward / away / unchanged net x movement.

It is not complete trajectory-to-language translation. There are still 57/150
incorrect generated answers. The task has only three words, one movement axis,
one selected object, engineered margins and two development games. One seed and
correlated histories limit conclusions; no statistical significance, independent
final benchmark, tactic recognition or broad semantic understanding is established.
A change in data volume, task mix, prefix and batch size means we cannot attribute
the result specifically to reducing object binding alone. There is no pretrained-
versus-random encoder comparison here.

### Concrete correct answers and remaining errors

For Validation history `179612:106001:h10`, A1 x decreases from -34.721 to -40.754ft
(-6.034ft); the correct answer is `toward`, and the trained model says `toward`.
For `184439:56672:h10`, x increases from -7.367 to -6.054ft (+1.313ft); it now says
the correct `away`. For `179612:66117:h10`, x changes only +0.074ft, requiring
`unchanged`, but the model incorrectly says `away`. Another history,
`184439:32875:h10`, has -2.253ft change requiring `toward`, but gets `unchanged`.
These are the first four stored Validation cases, not selected by prediction score.

A proportionate next discussion is how to improve this focused task or add a
second individual movement question before introducing pair relationships. The
current run does not authorize or queue those experiments. Keep the controlled
checks and the direct decoder reference when evaluating any expansion.

Final focused-run verification:28 unit checks passed; notebook static and complete
HTML execution passed;finalepoch6 checkpoint strictreload/finiteweights passed;
source snapshots verified;figure visually inspected;Git whitespace checks passed.
Notebook25 served manually at localhost:2722. Training process exited;no further
training is running or queued.
