# Incremental alignment: one player, x and y direction

Authorized on 24 October 2026 as the next incremental step after the x-only
projector achieved 62% Validation accuracy. This run adds a second individual
movement question while checking retention on the original x examples. Pair
relationships, ball questions and downstream tactical classification are outside
this run.

## What changes

The same frozen epoch-277 encoder produces eleven context vectors from each
observed history. We select the queried player's 96-value vector and give Qwen
one projected 1,024-value vector, the player's local name, and either an x or a
y question. The shared projector must make information useful for both questions
available to frozen Qwen. The question states which axis is requested.

X answers are `toward`, `away`, `unchanged`. Attack is toward negative x.
Y answers are `negative`, `positive`, `unchanged`, meaning movement toward
decreasing y, increasing y, or little net y change. These are coordinate
conventions, not player intent, sideline names or basketball tactical labels.
For either axis, endpoint change below -1 foot or above +1 foot gives direction;
absolute change at most 0.5 feet gives unchanged. Intermediate changes, including
exactly ±1 foot, are excluded. Unchanged does not mean the player stood still.
For example, y=2→5 feet gives `positive`; y=5→2 gives `negative`; y=2→2.2 gives
`unchanged`. Coordinates generate targets but are not supplied as textual hints.

## Exact replay and new data

All original 600 x Training records and 150 x Validation records are reused in
their original order, including names, questions, target answers, coordinate
histories and contrasting-scene indices. They are validated against the existing
raw-history export and the saved source checkpoint/report hashes. The old x
checkpoint remains untouched.

Add 600 y Training records and 150 y Validation records, excluding histories
already used for x within the partition. Each axis is balanced separately:
20 Training histories and 5 Validation histories per player/answer, across the
ten player slots. Total: 1,200 distinct Training histories/questions and 300
Validation histories/questions. Six Training games and two Validation games stay
separate. No raw audit, preparation rerun, download, future input, tactic labels
or Testing source access. Validation games have informed earlier development;
this is not a fresh final benchmark.

Each contrasting donor has the same player and axis question, a different known
answer, and is used once. Y donor indices are offset into the joint record list;
x donor mappings remain exactly those from the source run. Contrasts never cross
axis or player. Deterministic donor predictions can therefore be reused exactly,
as in the x-only experiment. Zero-feature controls are evaluated for each
player/axis question, without repeated identical inference.

## Incremental training, not an exact resume

Load only projector weights from the completed x-only epoch-6 checkpoint. This
is a warm start for a NEW joint objective. AdamW state, learning schedule and
shuffle state are newly initialized. It is not an exact continuation of the old
optimization run, and joint epoch 4 should not be called epoch 10 of one unchanged
experiment.

Freeze the movement encoder and Qwen as before. One shared 96→512→1024 projector
is updated. Four fixed joint epochs, batch size four, with exactly two x and two
y questions in every batch. Each epoch sees all 1,200 examples once, making
300 updates per epoch and 1,200 updates total. LR is 5e-5, half the previous
1e-4, with weight decay 0.01 and gradient clipping 1.0. These settings are fixed
before viewing results. Equal counts of questions do not guarantee equal numbers
of supervised tokens; the language loss averages answer tokens including EOS.

The final fourth joint epoch is saved without Validation selection or early
stopping. Full fixed-set Training/Validation losses are recorded every epoch,
both overall and by axis. The frozen encoder, frozen Qwen parameter versions
and original x checkpoint hashes are checked after fitting.

## What we measure

Measure the warm-start checkpoint BEFORE any joint updates and again at the end:

- Option accuracy for x and y separately: rank the three allowed answer sequences
  by their complete answer+EOS likelihood. Constant answers score 33.3% because
  each player/axis question is balanced.
- Independently generated answers for every one of the 300 Validation cases.
  Strict word matching permits capitalization/whitespace/a final period. For
  this restricted vocabulary, inspect invalid wording separately from wrong facts.
- Correct-scene versus same-question contrasting-scene accuracy and loss, and
  zero-feature controls. Contrasts are scored against the ORIGINAL target, not
  the donor's different truth. A reduction can support content dependence.
- Exact x retention against the saved x-only Validation cases. Do not hide a
  regression behind improved y or combined accuracy. A single before/after
  difference is descriptive, not a statistical non-inferiority test.
- Separate fixed direct linear, small MLP and shuffled-label linear readouts for
  each axis, trained on the same selected vectors with Training-only scaling.
  Fixed settings match the previous diagnostic. These simpler classifiers are
  references, not extra language training, and do not tune projector settings.

The same shapes, answer-only mask, padding, frozen-gradient flow and question
binding remain covered by interface tests. New checks cover unchanged x replay,
non-overlapping x/y source histories, y target selection, donor offsets and
balanced per-axis training batches. No Qwen or encoder weights are updated.

## Code and saved records

The existing trainer `src/training/alignment_single_object.py` now accepts
`--config configs/alignment_xy.json`. Its default original single-axis behavior
remains available, but existing run names cannot be overwritten. Selection helpers
in `src/data/alignment_single_object.py` add the y axis and exact x replay. Model
and prompt assembly stay in `src/models/single_object_language.py`.

Explicit command:
`.venv/bin/python -m src.training.alignment_single_object --config configs/alignment_xy.json --train`.
Opening the notebook never runs this command or fits readouts.

Reports/selection/history: `outputs/alignment/alignment-single-object-xy-2026-10-24/`.
Local ignored projector/readout weights and features:
`outputs/checkpoints/alignment/alignment-single-object-xy-2026-10-24/`.
Initialization provenance includes the original x checkpoint hash and epoch.
This is a one-seed, selected, two-axis development experiment. No broader language
understanding, relationships, pretraining advantage or tactic-recognition claim
follows from direction accuracy alone. No further experiment is queued.

## Checks and references established before joint updates

All 1,500 coordinate-derived answers were independently recomputed. Original x
records match the source selection verbatim. Training histories are unique across
both axes; Validation histories are also unique. The six Training game totals
are 196, 198, 202, 204, 202 and 198; each Validation game contributes 150 histories.
Every donor preserves the exact player/axis question and changes its true answer.
The warm-start projector's four tensors match the source weights exactly.

Before joint training, Qwen option accuracy is x 93/150 = 62.0%, y 51/150 = 34.0%.
The exact x result reproduces the original saved model on its original cases.

| Fixed direct reference | x Validation | y Validation |
|---|---:|---:|
| Linear decoder | 109/150 = 72.7% | 121/150 = 80.7% |
| Small MLP | 101/150 = 67.3% | 115/150 = 76.7% |
| Shuffled-answer linear | 40/150 = 26.7% | 60/150 = 40.0% |

The actual shuffled y score is 40%, not exactly the constant-answer baseline.
These are single fixed fits on a finite selected development set, with no seed
search or statistical significance claim. Linear readout Training accuracy is
494/600 = 82.3% for x and 519/600 = 86.5% for y. These references were measured
before joint language training and do not determine its hyperparameters.

Equal joint batches do not mean equal lifetime exposure: the source projector
already saw six x-only epochs. This joint run adds 2,400 x and 2,400 y question
presentations. Across the source and joint stages, x has 6,000 presentations and
y has 2,400, drawn from 600 unique Training histories per axis. This is an
incremental retention experiment, not a fresh equally initialized x-versus-y
comparison or a count of manual tactical labels.

X and y evaluation collections deliberately use different histories. The run
checks one connector handling both question families; it does not yet evaluate
a combined two-axis description of the same trajectory or consistency between
two answers about one shared history. Those broader claims would need their
own defined evaluation.

## Completed results — 24 October 2026

Completed four joint epochs / 1,200 updates in **1,466.11 seconds (24.4 minutes)**.
The final joint epoch-4 checkpoint strictly reloads with all expected finite
projector parameters. All four projector tensors changed. Frozen encoder/Qwen
checks and the original x checkpoint hash check passed. No Testing evaluation,
extra epoch, hyperparameter search or subsequent experiment was run.

| Validation measure | x before | x after | y before | y after |
|---|---:|---:|---:|---:|
| Correct-scene option accuracy | 93/150 = 62.0% | **98/150 = 65.3%** | 51/150 = 34.0% | **86/150 = 57.3%** |
| Correct-scene generated accuracy | 62.0% | **65.3%** | 34.0% | **57.3%** |
| Contrasting-scene option accuracy | 32/150 = 21.3% | 22/150 = 14.7% | 52/150 = 34.7% | 35/150 = 23.3% |
| Contrasting-scene generated accuracy | 31/150 = 20.7% | 22/150 = 14.7% | 52/150 = 34.7% | 34/150 = 22.7% |
| Zero-feature option accuracy | 33.3% | 33.3% | 33.3% | 33.3% |
| Same-example direct linear reference | 72.7% | 72.7% | 80.7% | 80.7% |

Combined accuracy improved 144/300 = 48.0% to 184/300 = 61.3%, but the per-axis
results are the primary interpretation: x improved by five answers / 3.3 percentage
points, while y improved by 35 answers / 23.3 points. The direct linear reference
still leads by 11 x answers (7.3 points) and 35 y answers (23.3 points).

Final Training option accuracy is x 486/600 = 81.0%, y 397/600 = 66.2%, overall
883/1,200 = 73.6%. Final Validation option accuracy by game is x 50/75 = 66.7%
and 48/75 = 64.0%; y 46/75 = 61.3% and 40/75 = 53.3%. These are development scores
on two previously used games, not an independent final benchmark.

### Retention is an aggregate result, not unchanged answers

The original 150 x histories were held exactly fixed. Of the 93 initially correct
generated x answers, 76 stayed correct and 17 became wrong. Another 22 initially
wrong answers became correct, producing the net gain of five. Thus x accuracy
was retained and slightly improved on this set, but the model did not preserve
every previously correct answer. No statistical non-inferiority claim is made.
For y, 56 answers became correct and 21 became wrong, giving the net gain of 35.

### Wording versus factual correctness

All 300 final generated answers use exactly the permitted vocabulary for their
axis; initial outputs also did so. There are no rejected paraphrases in these
scores. X final outputs: toward 41, away 45, unchanged 64. Y: negative 39,
positive 73, unchanged 38. Each true class has 50 cases.

Final per-class correct counts are x toward 34/50, away 30/50, unchanged 34/50;
y negative 28/50, positive 36/50, unchanged 22/50. Y shows a bias toward positive
answers and weak performance on small net changes. These are descriptive error
patterns, not a demonstrated cause or an independently selected tuning criterion.
There are still 52 wrong x answers and 64 wrong y answers. The vocabulary is
restricted; these scores do not establish general semantic understanding.

### What the result supports

**The shared projector gained a limited y-direction-to-word capability while
retaining useful aggregate x-direction performance.** Both axes outperform the
balanced constant-answer baseline on the selected separate-game examples, and
contradictory vectors reduce accuracy against the original target. This supports
input dependence for these recorded endpoint facts. It does not show reliable
relationships, combined descriptions, ball movement, tactical recognition or
label-efficiency gains downstream.

Y remains less accurate through Qwen than through the direct readout, despite
the same underlying context features. The experiment does not isolate the reason:
object/axis interpretation, optimization, data coverage and representation access
remain possible factors. One seed, two development games and selected thresholds
limit generalization and significance claims. No random encoder comparison or
pretrained-versus-random superiority is established.

### Losses and checkpoint choice

Training loss by axis changed x 0.2563→0.1806 and y 0.7012→0.3523. Validation x
changed 0.3714→0.3764; accuracy nevertheless improved, illustrating that confidence-
weighted token loss and answer accuracy are different measures. Y Validation loss
changed approximately 0.6909→0.4730. Joint Validation loss was 0.4351, 0.4381,
0.4679 and 0.4214 across epochs 1–4. The final epoch had the lowest recorded joint
Validation loss; the earlier declared final-epoch rule was not changed. No claim
of convergence or best per-axis factual epoch follows; accuracy was measured
before/after, not at every epoch.

### Examples, including mistakes

The first three stored y Validation cases for A1 have coordinate changes
-3.520ft, +2.625ft and +0.251ft. The model correctly generates `negative`, `positive`
and `unchanged`, respectively. The fourth case has -2.053ft change requiring
`negative`, but the model says `unchanged`. These are the first stored cases,
not examples selected by performance; all 300 outputs are in notebook26.

For an existing x example with +1.313ft change, the previous model correctly said
`away`, but the joint model now says `unchanged`. This illustrates the individual
answer regressions that remain despite the aggregate x gain.

## Saved and verified

The result, initialization provenance, per-axis losses, exact selection, all 300
before/after outputs, contrasting scores and readout references are saved under
the run's report folder. The original x weights are preserved. Joint weights,
optimizer state, selected features and source snapshots are local and ignored
by Git. Notebook26 reads saved reports only; no opening/browsing action trains.

Thirty unit checks passed before the run. Independent checks verified all 1,500
labels, exact x replay, source weight equality, balance, unique histories and
one-to-one contrasts. Final checkpoint reload and frozen/source preservation
checks passed. No further training is running or queued.

Final joint-run verification:30 unit checks passed before training; notebook
static and complete HTML execution passed; final joint4 checkpoint strictreload
and finiteweights checks passed; frozen/source hashes and source snapshots
verified; curve visually inspected;Git whitespace checks passed. Notebook26
served manually at localhost:2722. Training process exited;no continuation queued.
