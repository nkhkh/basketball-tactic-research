# First activity classifier using the saved V1 language connection

25 October 2026. User authorized checking existing labeled data and, if adequate,
running the first complete V1 classification experiment. Direct LLM activity
generation and V2 alignment training are separate tasks and are not run here.

## Data readiness

The saved preparation contains activity annotations, unlike the automatically
calculated movement-direction/distance answers used to train alignment.

| Partition | Games | Picks | Handoffs | Total |
| --- | ---: | ---: | ---: | ---: |
| Training | 6 | 450 | 115 | 565 |
| Validation | 2 | 135 | 49 | 184 |
| Testing | 2 | 155 | 23 | 178 |

These counts are sufficient for an initial closed two-class feasibility study.
They are not evidence of broad tactical recognition. Testing has only 23 handoffs,
and histories within a game are correlated. No sample-size guarantee is claimed.

The existing selection excludes combined events and windows containing the other
target event's center. We keep the earliest clean event per possession regardless
of class. Training and Validation selections exactly match the earlier embedding
probe: its 565 Training / 184 Validation activity labels were already consumed in
research. This experiment is not a new low-label result. Picks is the provider's
family, including pick-and-pop; it is not strictly expert-labeled pick-and-roll.
There is no background/other class. Source annotations are provider-model outputs.

We read the saved normalized 51-snapshot windows, verify finite 11-object coordinates,
ten stable player IDs and all ten players in the attacking half. The ball is
complete but may cross midcourt; extrapolated coordinates remain allowed.
Offsets 12, 15, ..., 39 give ten positions, 0.12 seconds apart, spanning 1.08 seconds,
approximately centered on the event. This is retrospective recognition of a
selected activity window, not detection in a continuous unlabeled game. No future
prediction targets, event names, IDs, timing metadata or class labels enter features.
The original two-second preparation is not rebuilt or downloaded.

## What the classifier receives

1. The fixed epoch 277 LSTM/Transformer reads all 11 tracked objects and produces
   one 96-value contextual vector per object.
2. Select the ten player vectors. The exact saved V1 MLP independently maps each
   from 96 to 1,024 values, preserving names A1–A5 and D1–D5. Its weights do not change.
3. Qwen receives those ten named tokens and the SAME short instruction for every
   scene: **Represent the group activity in this basketball scene.** No correct
   activity is placed in the prompt. We use the official non-thinking assistant
   prefix, not the unsuccessful thinking/A-B-C replacement.
4. Read the last input token's final-layer hidden state: one 1,024-value vector.
   Qwen can attend to all preceding player tokens. It generates no answer or
   reasoning. This readout can combine scene information; its usefulness must be
   measured rather than assumed.
5. Train a 1,024 → 2 linear classifier to output pick/handoff scores. A softmax converts
   scores to probabilities. Correct activity labels are separate loss targets.

This follows the final-hidden-state classification pattern in
[SensorLLM §3.3](https://arxiv.org/html/2410.10624v4#S3.SS3), adapted to basketball.
V1 alignment previously presented one/two players, so ten-player input is an
evaluation extension, not a trained whole-group interface. No average/team pooling
occurs before Qwen. Fixed sorted slots do not guarantee player-order invariance.
The ball is not passed as a separate language token because V1 did not explicitly
align it. Ball information still enters all contextual vectors through the
movement encoder. This limitation is important for handoffs.

## Training, explained

Only the small classification layer learns. The encoder, V1 MLP and Qwen remain
frozen/evaluation-mode; their weights and provenance are checked. There is no
language-model fine-tuning, V2 or larger-model download.

**Standardization** subtracts each feature's Training mean and divides by its
Training standard deviation. Those same fitted values transform Validation and
Testing; neither evaluation split fits preprocessing.

**Cross-entropy** penalizes low probability for the correct activity. Class weights
are calculated only from Training counts, giving the rarer handoffs more weight.
**L2 regularization** discourages excessively large classifier weights.

We use the same fixed L2 = .01 as the earlier diagnostic and a full-batch LBFGS optimizer
with a 500-iteration maximum. LBFGS is suitable for this small linear classification
problem; it repeatedly adjusts coefficients using all 565 Training scenes. We
require a reduced finite objective and final maximum absolute gradient ≤ 1e-4.
Its objective evaluations include line-search trials and are not forecasting
epochs. There is no Validation-driven early stopping, hyperparameter search or
best-Validation checkpoint selection. The fitted final coefficients are saved.

The primary score is **balanced accuracy**, the average recall for picks and
handoffs. **Recall** is the fraction of a class correctly recognized. **Macro F1**
averages the two class F1 scores, considering both misses and false alarms. A
confusion matrix shows actual classes by row and predicted classes by column.
Ordinary accuracy alone is misleading: always predicting picks gets 87.1% on Testing
while recognizing none of the handoffs (balanced accuracy 50%).

## Comparisons fixed before fitting

Every learned head uses the same 565 Training activity labels, Training-only scaling,
class weighting and fixed optimizer/regularization. Multiple heads reuse labels;
they do not create additional independent labeled scenes.

- **Qwen+V1:** primary 1,024-value language representation.
- **Qwen+random connector:** same frozen movement encoder and Qwen, same input,
  one fixed random MLP instead of aligned V1. Helps assess alignment's contribution;
  one random seed is not a definitive causal/generalization result.
- **Movement team sums:** 192 features, separate sum of five attackers and defenders,
  before MLP/Qwen. All 11 objects still influenced their contextual vectors.
- **NETS-style movement pooling:** 288 features, adding the explicit ball vector.
  This baseline has extra direct ball access and is labeled accordingly.
- **V1 projected team sums:** 2,048 features before Qwen, testing the projection
  separately from the language backbone.
- **Simple geometry:** 113 coordinate-derived features, including direct ball data,
  using the earlier diagnostic's feature recipe.
- **Shuffled Training labels:** same Qwen+V1 features, randomly permuted Training
  targets, scored against actual labels. One diagnostic seed, not a significance
  test. **Majority:** always predict the Training majority class.

Feature dimensions and representations differ, so these are useful empirical
references rather than perfectly capacity-matched architectures. No baseline is
selected by Testing performance.

## Execution and status

Configuration: `configs/activity_v1.json`.
Data loader: `src/data/activity.py`.
Named group prefix/readout: `src/models/activity.py`.
Feature extraction, Training-only linear fit and evaluation: `src/training/activity.py`.

First explicit action: `.venv/bin/python -m src.training.activity --train`.
This fits all heads and saves Training/Validation metrics and classifier artifacts.
Second explicit action: `.venv/bin/python -m src.training.activity --evaluate-test`.
This requires saved fitted heads and identical code/config/data hashes; it performs
no refitting and refuses a second saved Testing evaluation for this run.

Reports: `outputs/classification/activity-v1-2026-10-25/`.
Local features/heads: `outputs/checkpoints/classification/activity-v1-2026-10-25/`
(ignored by Git). Model bundles include preprocessing, class order, dependency
hashes and the saved coefficients. Reloaded Validation predictions must match.
Notebook opening will only read reports, never extract features or train.

The original movement Testing benchmark was already exposed earlier in this
project. This first activity test is evaluated once after fixed heads are saved;
it should not be described as a wholly untouched research benchmark. Future
choices must disclose its use. Results are recorded below.

## Completed results

Training/Validation completed in 57.9 seconds; the separate fixed-head Testing
pass completed in 14.7 seconds, including feature extraction. No generated-answer
experiment ran. Every linear head converged before its 500-iteration cap; final
maximum absolute gradients ranged from 1.3e-6 to 8.9e-6. The primary head used 88
objective evaluations, including line-search trials. All 565 Training scenes were
used, not a pilot subset. CPU float64 fits support stable small-head optimization;
Qwen feature extraction stayed float32/eager on MPS as configured.

| Representation | Training balanced accuracy | Validation balanced accuracy | Testing balanced accuracy | Testing macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Qwen + V1 (primary) | 100.0% | 64.0% | 60.6% | 59.5% |
| Qwen + random connector | 99.9% | 55.1% | 57.6% | 54.2% |
| Movement team sums (no direct ball) | 89.1% | 68.9% | 62.1% | 58.5% |
| NETS-style movement + ball pooling | 94.7% | 70.3% | 72.7% | 67.4% |
| V1 projected team sums before Qwen | 98.6% | 65.6% | 74.7% | 74.3% |
| Simple geometry, including ball | 89.5% | 78.8% | 82.0% | 74.0% |
| Qwen + V1, shuffled Training targets | 47.6% | 51.4% | 51.0% | 48.8% |
| Always predict picks | 50.0% | 50.0% | 50.0% | 46.5% |

The shuffled-control Training column is scored against the ACTUAL labels. Against
its deliberately shuffled fit labels, that control also achieved 100% Training
accuracy. This shows that high-dimensional features with a fitted head can fit
arbitrary Training labels; Training accuracy alone is not semantic evidence.

### What the primary classifier actually predicts

Validation confusion matrix: `[[115,20],[28,21]]`.
Testing confusion matrix: `[[134,21],[15,8]]`.
Rows are actual picks/handoffs; columns are predicted picks/handoffs.

On Testing it recognizes 134/155 picks (86.5% recall) and 8/23 handoffs (34.8% recall),
missing 15 handoffs and incorrectly calling 21 picks handoffs. Ordinary accuracy is
142/178=79.8%, balanced accuracy 60.6%, macro F1 59.5%. Balanced accuracy is
`(134/155 + 8/23)/2`. It does more than always predict picks, but handoff recognition
is weak. Always-pick accuracy 87.1% is higher while handoff recall is 0%, illustrating
why ordinary accuracy alone is inadequate for this task.

Testing game 188630: 60.7% balanced accuracy, 6/15 handoffs recognized.
Testing game 191313: 58.1%, 2/8 handoffs recognized. These small game counts are not
independent evidence of broad basketball generalization.

### Three actual saved Testing predictions

These are the first three stored Testing examples, not examples chosen by score.
The two probabilities are the fitted classifier's outputs, not generated text
or calibrated guarantees.

| Event | Actual label | Predicted label | Pick probability | Handoff probability |
| --- | --- | --- | ---: | ---: |
| handoff-188630-1-1 | handoffs | picks | 0.942 | 0.058 |
| handoff-188630-1-2 | handoffs | picks | 0.978 | 0.022 |
| pick-188630-1-0 | picks | picks | 0.992 | 0.008 |

Qwen received the movement vectors and fixed instruction. The actual activity
label in this table was used only outside Qwen for supervised fitting/scoring.

### Research interpretation

The first classification pipeline is functioning and saved, but **this version
does not demonstrate a downstream advantage from the LLM stage**. Qwen+V1 is
below movement-only and geometry references on both development and final scores.
The gap between 100% Training and 64.0% Validation / 60.6% Testing is evidence of
limited generalization/overfitting under this protocol; successful optimization
is not the missing achievement.

Qwen+V1 exceeds the single random-connector control by 8.9 percentage points on
Validation and 3.0 on Testing. That is a descriptive observation, not a significance
claim or proof of a general alignment benefit. The projected-V1 representation
BEFORE Qwen scores 74.7% on Testing, but 65.6% on Validation versus 70.3% for movement+ball.
Do not choose a winner or claim a consistent gain by consulting Testing alone.
Different feature dimensions/direct ball access also limit causal comparisons.

The new ten-player prompt, absence of an explicitly aligned ball token, short
history, causal player order, chosen readout, alignment objectives, labels and game
variation are possible contributors. This run does not identify which caused the
weak result, nor show that Qwen destroyed all activity information. The classifier
is a linear readout; other information might not be linearly accessible.

**Status:** first full V1 classification experiment complete. Direct LLM activity
answers are still untested; V2 is still optional and untrained. No automatic
improvement run is queued. The results justify discussing the final-task evidence
before deciding whether/how to revise the alignment methodology.

### Saved model and verification

`outputs/checkpoints/classification/activity-v1-2026-10-25/classifiers.pt` contains
all heads, Training scaling, class order, dependencies and the fixed configuration.
`v1_activity_classifier.pt` is the primary 1,024 → 2 head (2,050 trainable parameters),
exported without choosing by Validation or Testing. It requires the matching
frozen encoder, V1 connector, Qwen and group prompt. A head alone cannot classify
raw coordinates. Original model/connector checkpoints remain preserved.

`report.json` combines the results; `training_results.json` and
`testing_results.json` retain the separate phases. `verification.json` records
21 saved-feature/metric reconstruction checks across seven heads and
three partitions. Those checks performed no new fit or LLM forward pass. Source,
classifier, feature, encoder and connector hashes match; no game is shared across
partitions; all 7 heads converged; primary export coefficients reload exactly.
The original NETS-style/geometry Validation predictions match their earlier probe
confusion matrices. This supports implementation consistency, not LLM superiority.

Notebook section 34 presents counts, all comparisons, confusion matrices, per-game
results and code explanations. It reads saved reports only. No model remains
loaded as a persistent inference service after the commands exit.

Final verification: all40code tests passed before the run, saved-artifact metric
reconstruction passed after the run, primary export reloaded exactly, the summary
figure was visually inspected, and notebook static/fullHTML execution and Git
whitespace checks passed. No further training or inference is queued.
