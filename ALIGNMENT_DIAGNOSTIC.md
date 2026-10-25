# Can the frozen embeddings expose the alignment facts?

Completed 24 October2026 at the user's explicit request. This is a diagnostic
alongside the SensorLLM-inspired pipeline, not a replacement pipeline or a
required SensorLLM training stage. Qwen was never loaded. The movement encoder
remained frozen and its saved artifact hash is unchanged. No Testing was read.

## What was tested and why

The earlier balanced projector/Qwen run achieved213/288=73.96% Training option
accuracy but33/96=34.38% Validation accuracy. This left open whether the requested
endpoint facts are accessible in the embeddings, or difficult to use through the
projector/LLM interface. We test accessibility with small supervised readouts.

We reuse exactly the previous288 Training and96 Validation histories, question
IDs, targets and six/two-game allocation. No new data selection or raw-data audit.
The three question families are net x direction, net y direction, and pair
separation change. Answers remain balanced per question. All384 labels and their
coordinate evidence were checked again. Recomputed Transformer context vectors
match the inputs used in the alignment run exactly (maximum absolute delta0).
No future coordinates, tactic labels or event metadata are input features.

Each readout is told WHICH object(s) the question concerns. Direction readouts
receive one object's vector; separation readouts receive the two queried object
vectors concatenated in their stated order. Separate readouts handle x,y and
separation, so each always has three meaningful output classes. No text processing
or eleven-object attention/binding needs to be learned. This explicit binding is
an advantage over our Qwen setup, so the comparison cannot isolate the projector
as the sole cause. It does show whether some useful facts can be extracted under
a simpler interface. Within a family the object slots share one readout, rather
than fitting a different model for each of32 questions.

## Representations and decoders

**Context:**96 values per object from the frozen Transformer. Directions use96
features and pair questions192. These are the same features supplied to Qwen.

**Individual:**64 LSTM values per object before relational attention. Directions
use64 values and pairs128. This is a descriptive comparison of encoder layers,
not evidence that movement pretraining beats random encoders; no random encoder
comparison was run in this diagnostic.

**Coordinate control:** a10-value trajectory of the queried x coordinate, queried
y coordinate or queried planar pair distance. Pair distance is explicitly
engineered from positions. This strong task-specific control checks that these
answers are learnable under a direct representation; it is not a fair measure
of encoder quality or a proposed substitute for language alignment. The exact
coordinate rule reproduces384/384 labels by construction, a consistency check,
not a learned generalization result.

**Shuffled context:** same context features, with the Training answers shuffled
within each family using fixed seed42. Validation answers remain correct. This
preserves family class counts while breaking the Training feature-answer link.
It does not preserve each question's answer counts after shuffling. This control
helps distinguish real feature-answer relationships from high-dimensional fitting.

A **linear decoder** maps features directly to three scores, then chooses the
largest. It is multiclass logistic regression trained with LBFGS, a numerical
optimizer, on cross entropy plus L2=.01 on its weights. Maximum500 iterations,
strong-Wolfe line search, tolerance_grad1e-6,tolerance_change1e-9. Zero-initialized
weights. Final objectives took27–73 evaluations with max absolute gradients
below7e-6, supporting Training optimization convergence for these convex fits.

A **small nonlinear decoder** is features→32→3 with GELU between its two layers.
It can learn more complicated combinations but can also overfit. AdamW uses
lr.005,weight decay.01,500 fixed full-batch epochs,seed42. An epoch here is one
update using that family's entire Training set (99 x,99 y,90 separation), not the
288 single-question updates of the Qwen experiment. No Validation stopping or
tuning. Both prespecified decoders are reported, not selected by Validation.

Each feature dimension is standardized using ONLY that family's Training mean
and standard deviation. The saved same scaling is applied to Validation. Fitting
functions receive Validation features for prediction but never Validation labels;
those are used afterward for scoring. All supervised Training sample IDs and
automatically calculated targets are inherited from the saved alignment selection.
No human tactic labels were consumed.

## Measured results

Accuracy is correct categorical answers over the same96 Validation questions.
The table reports the sum across the three separate family readouts. Each family
and each question has equal answer counts, making a constant-answer baseline33.33%.

| Representation | Linear Training | Linear Validation | Small MLP Training | Small MLP Validation |
|---|---:|---:|---:|---:|
| Transformer context | 284/288=98.61% | 57/96=59.38% | 288/288=100% | 55/96=57.29% |
| Earlier LSTM individual | 207/288=71.88% | 51/96=53.13% | 288/288=100% | 49/96=51.04% |
| Engineered coordinate sequence | 250/288=86.81% | 83/96=86.46% | 288/288=100% | 92/96=95.83% |
| Shuffled Training answers/context | 257/288=89.24% | 25/96=26.04% | 288/288=100% | 30/96=31.25% |

Context linear Validation by family: x21/33=63.64%,y20/33=60.61%,separation16/30=53.33%.
Context small MLP: x17/33=51.52%,y20/33=60.61%,separation18/30=60.00%.
Context linear per game totals28/48=58.33% and29/48=60.42%; read per-family/game
counts in the report because individual family answer counts differ between games.
The gap between Training and Validation remains substantial. The shuffled readouts
also fit Training strongly, illustrating why Training accuracy is insufficient.

### Contrasting-scene control

Using the earlier same-question/different-answer swap indices, replace each
Validation history with its donor's history but retain the original answer as
the scoring target. For these question-aware deterministic decoders, this is
exactly the saved prediction for the donor history under the same family/objects.
No extra fitting or inference was needed. `controls.json` states this derivation.

| Readout | Correct scene | Contrasting scene, scored against original answer |
|---|---:|---:|
| Context linear | 57/96=59.38% | 14/96=14.58% |
| Context small MLP | 55/96=57.29% | 14/96=14.58% |
| LSTM linear | 51/96=53.13% | 18/96=18.75% |
| Coordinate small MLP | 92/96=95.83% | 1/96=1.04% |
| Shuffled/context linear | 25/96=26.04% | 35/96=36.46% |

This is deliberately contradictory input, not random-scene accuracy. A low score
against the ORIGINAL target is expected if the decoder responds to the donor's
different movement fact. It is not poor performance on the donor's own truth.
The context linear answer changes on66/96 swaps; both correctness and sensitivity
matter. The earlier Qwen result was33/96 matched versus29/96 contrasting.

## What the result supports

**Some requested movement facts are accessible from the frozen context embeddings.**
The linear readout scores57/96 versus the33.33% baseline; shuffled Training answers
score25/96; substituting contradictory scenes reduces correctness to14/96. This
is stronger evidence of accessible content for these specific facts than a falling
LLM text loss. It is not proof of every input detail being retained, broad semantic
understanding, tactical recognition or pretrained-versus-random superiority.

The projector/Qwen setup is not yet extracting information as effectively as this
explicitly bound readout. That points to alignment/interface/training as an area
to investigate; it does not establish the sole cause. Feature accessibility is
imperfect, the selected sample is small, and object selection plus separate family
heads simplify the decoder's job. One seed and two development games do not
establish statistical significance or generalization beyond this setting.

A proportionate next experiment would simplify language alignment to ONE queried
object and ONE fact family first, closer to learning a basic channel-to-language
mapping. Verify correct-versus-contrasting Validation accuracy before restoring
all11 object bindings and pair relationships. More varied examples may also help.
This is a recommendation, not an implemented or authorized subsequent training.
The diagnostics do not require rebuilding the forecasting encoder or abandoning
the SensorLLM-inspired research direction.

## Code, saved outputs and verification

`src/evaluation/alignment_diagnostic.py`: validate saved selection/provenance,
extract frozen features, select question objects, standardize on Training, fit
readouts, score Validation and save diagnostics. `configs/alignment_diagnostic.json`
records fixed choices. Explicit command:
`.venv/bin/python -m src.evaluation.alignment_diagnostic --fit`.
No automatic run; existing run names cannot be overwritten.

Reports and controls: `outputs/alignment/alignment-fact-diagnostic-2026-10-24/`.
Local readout weights/scalers: ignored `outputs/checkpoints/probes/alignment-fact-diagnostic-2026-10-24/readouts.pt`.
Run took2.23s on CPU (excludes implementation and subsequent report/controls).
Notebook24 reads saved reports without fitting.26 unit checks passed, including
known-answer multiclass fitting, question-to-object binding, coordinate sequences,
Training-only scaling/fit independence from Validation features and explicit opt-in.
Frozen encoder and Qwen weights remain unchanged; Qwen was not loaded.

Final diagnostic verification:26 unit checks passed; notebook static and complete
HTML execution passed;24 saved readouts reloaded strictly with finite weights
and valid scalers;Git whitespace checks passed. Notebook24 is served manually
at localhost:2722. Diagnostic process exited;no training is running.
