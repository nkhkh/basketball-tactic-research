# Inspecting what our movement embeddings contain

Completed 22 October 2026 at the user's request. Final results are version 2.
The frozen epoch-277 movement encoder was not updated. No language alignment
or Testing evaluation was performed.

## What question did we test?

An embedding is a vector of learned features. Individual numbers do not have
preassigned meanings such as "screen" or "handoff." To investigate the vector,
we trained a **linear probe**: a small classifier that scores each class using
a weighted sum of its input features. Only those classifier weights learned
from tactic labels; the movement encoder stayed frozen.

The task is to distinguish **provider-labeled picks from handoffs**. Picks is
the broader provider family, including pick-and-pop; it is not a strict
pick-and-roll label. This is a closed two-class, fully labeled diagnostic:
no "other" examples, no unknown tactics and no low-label claim. We use all
565 selected Training labels. We also use 184 Validation labels for evaluation.
Every supervised event ID is recorded in the saved report. These labels must
be counted when reporting total supervision, even though they did not train
the movement encoder. We have now inspected these Validation results.

## What exactly did we feed the encoder?

We reused existing normalized, complete 51-frame two-second event windows from
`data/processed/two_second_v1/`; no raw data were downloaded or reprocessed.
All ten players stay in the attacking half; ball coordinates are complete but
the ball may cross midcourt. Coordinates are x/y in feet, attacking negative x,
with sorted five-attacker/five-defender slots followed by ball.

From each window we take offsets **12,15,18,21,24,27,30,33,36,39**. These give
ten positions spaced 0.12 seconds apart, matching the encoder's input format
`[examples,10,11,2]`. They span 1.08 seconds from first to last, approximately
centered on the provider event center at offset 25. Some positions are after
the event center: this is retrospective recognition, not early prediction.
No future-velocity targets, event participant IDs or event names enter the encoder.
Provider possession information still supplies offense/defense roles, as in
pretraining; that assumption remains part of our method.

This probe needs only the observed positions, so it uses the existing two-second
eligibility rules. It does not require an additional H10 forecasting interval
or apply the movement-pretraining minimum-three-second possession filter.
The event-centered cohort therefore differs from the original forecasting grid.

Before loading coordinates, we remove combined events and windows containing
an opposite-family event center, using saved flags. We then choose the earliest
remaining event per game/possession, regardless of class. This limits correlated
repeats and source-frame overlap between selected examples inside a partition.
The rule can favor earlier picks over later handoffs; it is a disclosed sampling
choice, not a statement that later events are invalid. Whole-game partitions
keep Training and Validation source games/frames/possessions separate.

| Selection | Training | Validation |
|---|---:|---:|
| Existing pick/handoff candidate windows | 1,000 | 349 |
| After ambiguity exclusions | 895 | 330 |
| After one per possession | **565** | **184** |
| Selected picks / handoffs | 450 / 115 | 135 / 49 |

Selected inputs are finite and complete. At the sampled positions the player
detected fractions are 96.8% Training and 98.6% Validation; remaining player
positions are retained extrapolations. Ball detection flags are false throughout,
as previously observed, but coordinates are present. Flags alone do not establish
ball-coordinate accuracy. This is a check of selected exports, not a new audit
of every raw frame or independent verification of provider annotations.

## How did the small classifier learn?

1. Load the saved encoder and extract its **288 pooled features** per example.
   These are the sum of five attacker context vectors, sum of five defender
   context vectors, and the ball context vector, concatenated.
2. Standardize each feature: subtract its Training mean and divide by its
   Training standard deviation. Apply those same values to Validation. Constant
   features are centered without division by zero. This cannot learn Validation
   statistics or change the saved encoder.
3. Fit a two-output linear classifier on Training. **Class-weighted cross-entropy**
   penalizes incorrect class probabilities and gives the less common handoffs
   greater weight. **L2 regularization** penalizes large classifier weights to
   limit overfitting; its fixed coefficient is 0.01.
4. Use **LBFGS**, an optimizer suitable for this small smooth convex problem,
   with a maximum of 500 internal iterations and a line search. It repeatedly
   evaluates the Training objective to choose updates. Validation never selects
   an iteration, regularization strength or decision threshold. Predict the class
   with the larger final score; no threshold tuning is performed.

The actual final fits used 61–77 Training objective evaluations. Their maximum
absolute gradient components were below 0.00003, supporting that the fits settled
near a stationary point. This concerns classifier optimization, not generalization.
The trained-embedding probe has 578 trainable parameters; the 173,504 encoder
parameters remain fixed. No encoder fine-tuning or language model was used.

## Controls and final Validation results

We use the same selected events, split, Training-only standardization, classifier
form, class weighting and fixed optimization settings for every feature method.

| Feature source / control | Balanced accuracy | Macro F1 |
|---|---:|---:|
| Trained epoch-277 pooled embedding | **70.3%** | 69.7% |
| Untrained encoder, seed 42 | 70.6% | 69.5% |
| Untrained encoder, seed 7 | 70.2% | 69.0% |
| Untrained encoder, seed 123 | 73.3% | 71.5% |
| Simple coordinate features | **78.8%** | 75.9% |
| Trained features, shuffled Training labels, seed 42 | 45.8% | 45.7% |
| Trained features, shuffled Training labels, seed 7 | 48.5% | 48.5% |
| Trained features, shuffled Training labels, seed 123 | 47.4% | 47.1% |
| Always predict pick | 50.0% | 42.3% |

**Balanced accuracy** is the average of pick recall and handoff recall. Recall
means the fraction of a class we find correctly. Guessing pick always gives
73.4% ordinary accuracy here, but only 50% balanced accuracy because it finds
zero handoffs. **Precision** asks how many predicted instances of a class are
correct. **F1** combines precision and recall; macro F1 averages the two classes
equally. These percentages are classification scores, not position errors.

Untrained controls use the same architecture and pooling, but randomly initialized
weights that never learned future prediction. Their probes still learn the real
Training labels. Random networks can preserve useful coordinate information;
they are not expected to produce chance-level classification automatically.
Shuffled controls instead randomly reassign Training labels, preserving counts,
and evaluate against the real Validation labels. Their near-chance results show
that the correct movement/label pairing matters; three shuffles are not a formal
permutation significance test or proof that every possible leakage route is absent.

The simple baseline uses **113 calculated coordinate features**: at each of ten
times, attacker/defender centroids, ball position, team spread, nearest player–ball
distances and nearest opposing-player distance; plus three role-average speeds.
It is invariant to player order within each team, as is pooling. It has 228 probe
parameters. It is a practical comparison, not an equal-dimensional ablation:
it includes explicit distance features that may help this specific task.

For the trained embedding, the confusion matrix is:

| Actual class | Predicted pick | Predicted handoff |
|---|---:|---:|
| Actual pick | 110 | 25 |
| Actual handoff | 20 | 29 |

Thus we find 29 of 49 handoffs (59.2% recall), while 25 picks are predicted as
handoffs. Overall accuracy is 75.5%; handoff precision is 53.7%.

The trained-feature probe achieves 94.7% balanced accuracy on Training but 70.3%
on Validation. Per Validation game: **79.2%** on 179612 and **61.0%** on 184439.
The coordinate baseline reaches 79.7% and 76.3%, respectively. This variation and
the Training/Validation gap limit confidence in generalization. We have only two
Validation games; examples are not hundreds of independent games.

## What does nearest-neighbor inspection show?

A nearest neighbor is a Training window with a small distance from a Validation
window in standardized feature space. For each Validation window we retrieve
three Training neighbors; we never retrieve another Validation window or use
labels to choose neighbors. Distance has no feet unit after standardization.

Four figures show one query per Validation game/class, selected as the median
event in time before examining prediction or distance scores. The top row uses
trained embeddings; the bottom uses untrained seed-42 embeddings. In each row
the left plot is the same query and the other three plots are its neighbors.
Blue = attackers; red = defenders; black = ball; circle = first observed position;
cross = last. All plots share court-coordinate axes. They are scene paths, not
future predictions. Each event/frame ID is saved for tracing the source.

Averaging the fraction of matching labels among three neighbors equally across
the two query classes gives **58.8% trained**, **54.8% untrained seed 42**, and
**61.2% coordinate features**. With two classes and neighbors drawn independently
of query labels, that class-balanced reference is 50%. This is a descriptive
retrieval measure, not the classifier score or a significance test. Proximity
can reflect similar court arrangement rather than a shared tactical interaction.
The example handoff query in game 179612 retrieves a similarly arranged handoff
first under both trained and untrained features, followed by picks. Visual
similarity and tactic separation are related but different properties.

## What can we conclude?

The selected data are usable and contain information associated with the provider
labels: a simple coordinate baseline separates the classes reasonably well.
This does not independently validate every annotation or establish general
basketball understanding.

Our frozen pooled embedding also contains label information, but **this probe
does not demonstrate a tactic-recognition benefit from movement pretraining**:
its score is within the untrained controls' range and below the coordinate baseline.
Good future prediction did not automatically create a better linearly readable
tactic representation. We should preserve this result rather than call it success
or tune repeatedly on the same Validation labels until the conclusion changes.

Possible explanations to investigate include loss of local interactions during
team-sum pooling, the short observed interval, a prediction objective dominated
by common motion/geometry, label ambiguity, and game differences. They are
hypotheses, not diagnoses established by this run. A linear probe can also miss
information that a nonlinear classifier could extract.

Object-level versus pooled features and temporal coverage remain useful design
questions for language alignment. Reproducing NETS or running classification
fine-tuning is optional, not a prerequisite: the forecasting evidence is sufficient
to justify an exploratory alignment experiment. Our frozen linear probe differs
from NETS's downstream encoder fine-tuning. NETS section 7 also reports indistinct
activity clusters after prediction pretraining alone, improving after classification
fine-tuning ([paper, sections 6–7](https://arxiv.org/pdf/2209.00451)). We have not
tested that fine-tuning comparison. Alignment is a research hypothesis, not a
guaranteed repair. Keep these baselines for the later comparison; notebook
section 19 records this clarified interpretation and proposed next stage.

## Files and execution

`src/evaluation/embedding_probe.py` selects events, reads saved arrays, extracts
features, fits the probes and saves the report/inspection plots. The configuration
is `configs/embedding_probe.json`. Tests check ambiguity and repeat exclusion,
Training-only scaling/fitting, imbalance metrics and within-team invariance of
the geometry baseline. Ordinary notebook browsing reads saved outputs only.

Final report and four plots: `outputs/training/embedding_probe_v2/`.
Local probe weights, scalers, features, inputs and a source snapshot:
`outputs/checkpoints/probes/embedding-probe-v2/probe_bundle.pt` and
`implementation.py`. These are separate from the unchanged movement checkpoint.

Explicit reproduction entry point:

```bash
.venv/bin/python -m src.evaluation.embedding_probe --allow-probe-training
```

Existing versioned outputs are protected against overwrite. A subsequent run
requires an explicitly updated version/configuration. Version 1 remains saved:
its Adam Training loss oscillated, so we replaced the optimizer with LBFGS based
on the Training objective. Version 2 supersedes it, even though its trained-feature
Validation score is lower. We did not choose the optimizer to maximize Validation
performance. No new dependencies were installed and Testing files were not read.
