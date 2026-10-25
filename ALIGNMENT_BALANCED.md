# Larger balanced factual-alignment pilot

Authorized on 24 October 2026 after the first tiny run reduced loss without showing
correct-scene dependence. This experiment asks a narrower, measurable question:
can the frozen movement features support simple endpoint facts through the trained
projector and frozen Qwen? It does not test full prose translation or tactics.

## Data and question design

Use existing complete H10 histories only. Each has ten observed positions for all
eleven objects, sampled every .12 seconds (1.08 seconds first to last), with attack
normalized toward negative x. No preparation rebuild, future input or tactic label
is used. The six Training games and two Validation games remain separate. Testing
source files are never read. Validation has informed earlier research decisions;
these are development results, not a fresh final benchmark.

There are 32 fixed questions:

- Eleven x-direction questions, one for each A1–A5, D1–D5 and Ball.
- Eleven y-direction questions, one per object.
- Ten separation questions: A1–D1 through A5–D5 and A1–Ball through A5–Ball.

For each question, Training contains three different histories for each of its
three answers: 32 × 3 × 3 = **288 histories/questions**. Validation has one per
answer: 32 × 3 = **96 histories/questions**. Each history appears only once within
this experiment. Sampling is deterministic (seed42 SHA256 ordering), with games
rotated during selection to spread examples across games. Selection uses measured
facts to balance answers, not basketball tactic annotations. The saved selection
lists every source sample, coordinate array, measured fact and contrasting scene.
This deliberately balanced subset does not estimate natural event prevalence.

For x: toward means net x < -1 ft; away means net x > +1 ft; unchanged means
absolute net x ≤ .5 ft. For y: negative/positive use the corresponding y changes.
For separation: subtract initial planar pair distance from final distance;
closer is < -1 ft, farther > +1 ft, unchanged has absolute change ≤ .5 ft.
Changes in the .5–1 ft band, including exactly ±1 ft, are excluded. These fixed
provisional margins select distinct examples; they are not calibrated tracking
uncertainty estimates. 'Unchanged' means small net change, not no movement during
the interval. Pair distance is planar and endpoint-only, not possession or intent.

Questions explicitly define their three permitted answer words. All eleven
context vectors are provided every time. Correct answers are derived from raw
observed x/y only; the model sees features and the question, not those coordinates
or numerical calculations. This is a controlled-vocabulary alignment diagnostic.

## Training and code

`src/data/alignment_balanced.py` defines questions, calculates endpoint facts,
balances each question and selects a different-answer scene for the swap control.
`src/training/alignment_balanced.py` verifies encoder/data provenance, reads only
Training/Validation histories, extracts frozen context features, loads cached Qwen,
and starts a **fresh** seed42 projector. It does not continue the tiny pilot.

The projector is the existing shared 96→512→1024 network, applied separately to
all eleven context vectors. Epoch277 movement encoder and pinned Qwen3-0.6B are
frozen. AdamW changes only the projector, learning rate .0001, weight decay .01,
gradient clipping1.0, one question per optimizer step. Eight fixed epochs mean
2,304 updates. An epoch is one pass through all288 Training questions. No Validation
checkpoint selection, stopping rule or repeated tuning: save the final eighth epoch.
The run saves initial weights, each completed epoch's latest checkpoint, final
features/selection, loss history, predictions and hashes. Weights are local,
ignored by Git. Opening the notebook never trains.

Gradients pass through Qwen to its input vectors even though its own parameters
are frozen. Answer tokens and EOS receive loss; all prefix labels are -100.
Teacher forcing supplies the earlier correct answer words during loss evaluation.
Training weight changes, finite gradients and unchanged frozen parameters/artifact
are verified. Neither the forecast model nor its original forecasting scores
are updated by this experiment.

## Measures and controls

**Loss:** mean negative log likelihood over correct answer tokens including EOS.
Lower means the target answer is less surprising; it does not ensure correct
free generation. Token count weighting is used across records.

**Option accuracy:** calculate the total log likelihood of each of the three
allowed complete answers including EOS and choose the highest. Equal answer counts
within every question make constant/question-only guessing 1/3 (33.3%). This is
forced-choice accuracy, separate from unrestricted next-token generation.

**Free-generation accuracy:** generate up to eight tokens from only the scene and
question prefix; compare lowercased output after trimming whitespace and a final
period to the correct answer word. Additional text is counted wrong even if it
contains a correct word. Every Validation record is generated, not selected good
examples. This strict score measures factual word accuracy and format compliance
together; inspect outputs for the distinction.

**Swapped control:** each question receives a distinct selected history with the
same question but a different correct answer. Targets remain those of the original
history. The substitution changes all eleven scene vectors together; it may cross
games. Matching should outperform this deliberately contradictory input if the
model depends on correct movement content. The question and answer frequencies
cannot explain that advantage alone. Controls do not establish broader semantic
understanding, causality beyond this intervention, or tactic recognition.

**Zero control:** replace all context features with zeros before projection;
projector biases may still produce nonzero vectors. This out-of-distribution
check is weaker than the contrasting real-scene control. Initial/final loss and
option accuracy use matched, swapped and zero scenes. Final generation compares
matched and swapped; initial generation uses matched only.

Losses and accuracy cannot be directly compared as an improvement over the first
pilot: the dataset, questions and answer format changed. One seed, correlated
histories within eight games, engineered margins and a small selected subset
limit conclusions. No significance or generalization-to-new-tactics claim follows.

## Completed results — 24 October 2026

Completed eight epochs /2,304 updates in1,125.97 seconds (18.8 minutes). All four
projector tensors changed; all frozen-backbone checks passed. The final epoch8
checkpoint reloaded successfully with574,976 finite projector parameters.

| Measure | Fresh projector | Final projector |
|---|---:|---:|
| Training answer-token loss | 1.5855 | 0.2604 |
| Validation matched loss | 1.4983 | 0.7663 |
| Validation contrasting-scene loss | 1.6174 | 0.7775 |
| Validation zero-feature loss | 1.4674 | 1.1714 |
| Training three-option accuracy | Not measured | 213/288 =73.96% |
| Validation matched three-option accuracy | 35/96 =36.46% | 33/96 =34.38% |
| Validation contrasting-scene three-option accuracy | 26/96 =27.08% | 29/96 =30.21% |
| Validation zero-feature three-option accuracy | 32/96 =33.33% | 32/96 =33.33% |
| Validation matched strict generated-answer accuracy | 31/96 =32.29% | 33/96 =34.38% |
| Validation contrasting-scene strict generation | Not measured | 29/96 =30.21% |

Training loss fell83.6% and Validation loss48.9%, but held-out option accuracy
did not improve:35 correct initially versus33 finally. Strict generated accuracy
improved by only two examples. The matched/contrasting gap is only four examples,
with matched itself near the balanced33.3% baseline. This does not establish
useful movement-to-language translation. Do not describe it as a successful
semantic alignment or infer significance from the four-example control gap.

Final matched Validation breakdown: x-direction13/33=39.39%,y-direction10/33=30.30%,
separation10/30=33.33%. Per game:21/48=43.75% and12/48=25.00%. Training accuracy
by fact type is82.83% x-direction,69.70% y-direction and68.89% separation.
These development results show considerably better fit to Training than transfer
to these two games. They do not demonstrate a cause for the generalization gap.

Lowest recorded Validation loss was epoch3 (0.5873); final epoch8 was0.7663, while
Training loss continued falling to0.2604. This is consistent with overfitting and
optimization fluctuations. We kept the declared final-epoch selection rule;
earlier Validation loss does not tell us earlier factual accuracy, which was not
measured each epoch. No post-hoc extra training, seed search or Testing evaluation
was performed.

The model often returns a permitted word but the wrong fact. For example, A1's
Validation x change+1.313ft requires `away`, yet the final answer is `toward`.
Another history with x change+0.074ft requires `unchanged` and also gets `toward`.
The same A1 question with change-6.034ft correctly gets `toward`. All three can be
inspected together in notebook23. Correct formatting alone is insufficient.

**Conclusion:** real projector training and Training fitting are confirmed;
useful separate-game factual translation is not demonstrated. The checkpoint is
a diagnostic record, not a ready translator. No change to the frozen encoder or
LLM, no loss of earlier forecasting weights, and no tactic recognition claim.
Before authorizing a substantially longer alignment run, a sensible next diagnostic
is whether these exact facts can be decoded from the frozen object features by a
simple supervised readout, with the same game split and controls. That could help
separate feature accessibility from projector/LLM difficulty. Other explanations
include limited diversity, object binding and optimization; none is established.
No such follow-up diagnostic was run under this request.

## Saved files and verification

Report: `outputs/alignment/alignment-balanced-2026-10-24/results.json`.
Selection/coordinates/facts: `selection.json` in that folder. Curve/control figure:
`learning_and_controls.png`. Initial and final projector checkpoints and cached
selected features: ignored `outputs/checkpoints/alignment/alignment-balanced-2026-10-24/`.
Full eight-epoch history, all96 before/after generated answers, option likelihoods,
per-game/fact-type scores and source hashes are preserved. Notebook23 reads saved
outputs only. The completed training process exited; no continuation is queued.

24 unit checks passed, including measurement margins, balancing, unique histories,
same-question/different-answer swaps and explicit opt-in. All384 selected answers
were independently recomputed with coordinate formulas; balance/game counts and
every swap were checked. A new explicit run name is required to train again:
`.venv/bin/python -m src.training.alignment_balanced --train` refuses overwrite.
Matching numeric slot suffixes (A1/D1) are arbitrary pairs, not defensive assignments.

Final verification:24 unit checks, notebook static check, complete HTML execution
and Git whitespace checks passed. Curve inspected visually; final checkpoint
strict reload passed. Updated notebook served manually at localhost:2722.
