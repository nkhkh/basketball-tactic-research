# Alignment v1 candidate: individual directions and pair separation

Authorized on 25 October 2026. The goal is to train and evaluate our first defined
alignment version: x-direction, y-direction and one relationship fact family.
This is an exploratory candidate, not an assertion that language alignment or the
research hypothesis is already validated. No downstream tactical classifier is
trained in this experiment.

## What this version can be asked

- One identified player's net x-direction: toward / away / unchanged.
- One identified player's net y-direction: negative / positive / unchanged.
- Two identified players' endpoint separation change: closer / farther / unchanged.

The new relationship family covers all 25 attacker–defender slot combinations,
A1–A5 paired with D1–D5. These are local sorted object slots, not basketball
positions or inferred defensive assignments. Ball, attacker–attacker and
defender–defender questions are outside this first candidate's declared scope.
The movement encoder still sees all eleven objects, including the ball.

For separation, calculate planar distance at the first and last observed samples:
`d_start = sqrt((xA_start-xD_start)^2 + (yA_start-yD_start)^2)` and likewise `d_end`.
`delta = d_end - d_start`. Less than -1 foot means closer; greater than +1 foot
means farther; absolute change at most 0.5 feet means unchanged. Intermediate
changes, including exactly ±1 foot, are excluded. These fixed margins match the
earlier fact experiments. Unchanged concerns net endpoint distance, not identical
intermediate paths, possession or a player's intention.

Example: 12→7 feet produces closer; 7→12 produces farther; 8→8.2 produces unchanged.
These are illustrative calculations. Recorded coordinates generate the target
answers; Qwen receives no coordinate values, measured distances, future movement,
label annotations or calculation results as prompt hints.

## Model interface and training mechanism

The frozen epoch-277 LSTM+Transformer encodes each complete 10-sample history
(0.12 s spacing, 1.08 s first-to-last). For direction questions, select one player's
96-value context vector. For relationships, select the two queried players'
96-value context vectors. Each context vector already incorporates scene context.

The SAME 96→512→1024 projector maps each selected vector separately into Qwen's
input size. It does not pool, average or concatenate two players into a single
projected token. Name A1 identifies one projected token; name D1 identifies the
other. Frozen Qwen receives both identified tokens and the relationship question.
The single-player prompt is unchanged for x/y, allowing direct retention checks.

A helper stores up to two vectors per record, with a zero second slot for single-
player records. That padding is not passed to Qwen or direct readouts: the actual
number of queried objects determines the slice. Direct relationship readouts
concatenate both selected context vectors into 192 features; direction references
remain 96 features. This is a diagnostic reference, not pooling in the LLM model.

The model predicts answer tokens. Cross-entropy loss on answer+EOS sends gradients
through frozen Qwen into the projector. Prefix/padding labels are -100; padding
has attention 0. Only projector weights are updated. Frozen Qwen and movement
encoder parameters are checked unchanged. No new special-token weights are trained.

## Data and replay

Replay the entire saved joint x/y selection verbatim: 600 x and 600 y Training
histories, 150 x and 150 y Validation histories. Preserve source order, questions,
targets, coordinates and contrast mappings. Validate replay against saved history
exports and source model/data hashes.

Add 600 new relationship Training histories: 25 pairs × 3 answers × 8 per answer.
Validation adds 150: 25 × 3 × 2. Each added history is distinct from all replay
histories and other additions within that partition. Total: 1,800 distinct
Training histories/questions and 450 Validation histories/questions. The same
six Training games and two Validation games stay separate. These Validation games
are already used development data; no new untouched benchmark is claimed.

Relationship examples use existing audited H10 exports only. No raw audit,
preparation rebuild, download, Testing source file or tactic annotation is read.
All coordinates and answers concern the observed input history. No future target
is used as an alignment feature or answer source.

Every player/axis question and every pair question has equal answer counts.
A constant answer per question therefore scores 33.3%. Contrast donors have the
same exact player(s)/task/question and a different true answer. Each donor is used
once. Original x/y mappings remain intact; relationship indices are offset into
the joint list. Controls are scored against the ORIGINAL target; lower contrast
accuracy can mean that the model follows the donor's different movement fact.

## Fixed training protocol

Warm-start the projector from the saved final joint x/y epoch-4 weights. Initialize
fresh AdamW state; this is a new three-task objective, not an exact optimizer
resume. Old checkpoints remain unchanged. Four fixed epochs, batch size six with
exactly two x, two y and two relationship examples per batch. All 1,800 examples
appear once per epoch: 300 updates/epoch, 1,200 updates total. Learning rate 5e-5,
weight decay 0.01, gradient clipping 1.0, seed 42. Evaluation batch size eight.

Question counts are balanced, but answer lengths can differ. The actual objective
is token-averaged answer+EOS loss, not an explicitly equal weighted sum of three
per-task losses. Record fixed-set Training/Validation loss by task each epoch.
Save final epoch four without Validation checkpoint selection, early stopping,
seed search or additional tuning runs. Do not infer factual accuracy at earlier
epochs from their losses; categorical accuracy is measured before and after.

Lifetime exposure differs: x already had six x-only plus four x/y epochs; y had
four x/y epochs. This run adds four passes through 600 examples for each task,
not equal lifetime learning histories or new manual tactical supervision.

## Evaluation of the first candidate

Before and after training, evaluate all three tasks separately on the exact saved
Validation cases. Do not hide direction regressions behind a combined score.

1. Three-option accuracy from full answer+EOS likelihoods.
2. Independent greedy answer generation for all 450 cases, no answer in the prefix.
   Exact normalized word scoring permits capitalization, whitespace and a final
   period. Inspect outputs outside the requested vocabulary separately to distinguish
   wording issues from wrong factual categories.
3. Same-question contradictory real-vector controls and zero-feature controls.
   Deterministic donor outputs are reused exactly; zero scores are reused for each
   identical player/task or pair/task prompt. Neither control involves refitting.
4. Training-only-scaled direct linear, small MLP and shuffled-label linear references
   for each task on these same examples, with settings fixed from earlier diagnostics.
   They indicate feature accessibility; they are not the research's tactical classifier.
5. Per-task/per-game scores, class confusions, paired before/after x/y changes, and
   saved correct AND incorrect examples. Report the gap to direct decoder references.

A matched score above the balanced baseline and above contrasting input is
preliminary evidence for that restricted capability, not a significance test.
Preservation is assessed by the actual x/y before/after scores and individual
answer changes, not a guarantee that all previous answers remain correct. An
underperforming relationship task will be reported as such; saving a candidate
will not turn a weak result into a completed validated alignment system.

This v1 scope does not cover rich prose, full-scene object selection, all pair
types, semantic understanding in general, tactical recognition or label-efficiency
improvements. Those require further defined experiments. No Testing evaluation
or downstream training is scheduled by this request.

## Code and saved artifacts

`src/data/alignment_relationship.py`: all 25 pair specifications, exact direction
replay, balanced new histories and one-to-one contrasting donors.
`src/models/relationship_language.py`: one/two-object projector wrapper (same MLP
parameters) and explicit two-vector prompt assembly.
`src/training/alignment_single_object.py`: existing staged trainer extended for
variable query object counts and task-specific readouts; old one-player paths
remain. `configs/alignment_v1.json` fixes this candidate.

Explicit command:
`.venv/bin/python -m src.training.alignment_single_object --config configs/alignment_v1.json --train`.
Existing run names cannot be overwritten. Ordinary notebook display never trains.

Reports/selection/history: `outputs/alignment/alignment-v1-relationships-2026-10-25/`.
Ignored weights, optimizer, selected features and readouts:
`outputs/checkpoints/alignment/alignment-v1-relationships-2026-10-25/`.
The original x and joint x/y checkpoints are preserved. Source/data/model hashes
and warm-start provenance accompany the results.

## Pre-update checks and measured references

All 2,250 target answers were independently recomputed from observed positions.
The entire x/y replay collection matches its source verbatim. Histories are unique
within partition, task/answer counts match the design, and every donor preserves
the exact question while changing the true answer. Training game totals are
296, 299, 303, 304, 301 and 297; each Validation game contributes 225 histories.

Before any new updates, option accuracy reproduces x 98/150 = 65.3% and y 86/150
= 57.3%; separation starts at 52/150 = 34.7%. The warm start therefore retains the
source model's measured direction performance before relationship learning.

Fixed direct relationship references score linear 67/150 = 44.7%, MLP 82/150 =
54.7%, shuffled linear 54/150 = 36.0%. X references remain 72.7% / 67.3% / 26.7%,
and y 80.7% / 76.7% / 40.0% for linear / MLP / shuffled linear. These are fixed,
single-seed diagnostic fits; the settings are not changed based on these scores.

Thirty-two unit checks passed before real training, including two separate vector
bindings, gradients at both vector positions through frozen Qwen, mixed one/two-
vector padding and causal-loss equivalence, source replay, all 25 pair specs,
bijective donor offsets, and balanced three-task batches.

The whole-scene contrasting control replaces both relationship vectors together.
It tests dependence on the supplied content, not that BOTH tokens are necessary
or that Qwen performs an exact distance calculation. Each frozen context vector
already contains full-scene information. Stronger mechanistic or compositional
claims would require other controls, which are outside this first candidate.

## Loading the saved connector later

After evaluation/export, `alignment_v1_manifest.json` gives the exact projector
path and hash, matching frozen encoder and Qwen revision, task scope, measured
capability checks and limitations. `connector.pt` contains projector state and
metadata, with no optimizer or duplicated backbone weights. It remains an
**evaluated candidate**, not automatically a validated deployment model.

For example, from the project root (illustrative loading code, never run by
opening this document):

```python
from pathlib import Path
import json
import torch
from src.models.relationship_language import IdentifiedObjectProjector

root = Path.cwd()
manifest = json.loads((root / "outputs/alignment/alignment-v1-relationships-2026-10-25/alignment_v1_manifest.json").read_text())
weights = torch.load(root / manifest["projector_weights"], map_location="cpu", weights_only=True)
shape = weights["architecture"]
projector = IdentifiedObjectProjector(
    output_dim=shape["output_dim"], input_dim=shape["input_dim"],
    hidden_dim=shape["hidden_dim"],
)
projector.load_state_dict(weights["projector_state"], strict=True)
projector.eval().requires_grad_(False)
```

This loads the small connector only; it does not download/load Qwen, start a
service or train anything. Full inference also needs the matching frozen movement
encoder, tokenizer/backbone and one/two-vector prompt assembly described above.
When using MPS, move the connector and selected features to that device before
assembling a prompt for the MPS language backbone. Notebook27 reads saved reports
and the exported example; it does not run this loading sketch or a training loop.

## Completed results — 25 October 2026

Four fixed epochs / 1,200 updates completed in **2,184.40 seconds (36.4 minutes)**.
All four projector tensors changed; the frozen encoder, frozen Qwen and source
x/y checkpoint checks passed. Final epoch four strictly reloads with 574,976
finite parameters. No Testing, extra run, seed search or post-hoc checkpoint
selection occurred.

### Primary factual results

| Validation task | Before generated answers | After generated answers | After three-option accuracy |
|---|---:|---:|---:|
| X direction | 98/150 = 65.3% | **97/150 = 64.7%** | 97/150 = 64.7% |
| Y direction | 86/150 = 57.3% | **105/150 = 70.0%** | 105/150 = 70.0% |
| Pair separation | 51/150 = 34.0% | **63/150 = 42.0%** | 64/150 = 42.7% |

Initial three-option relationship accuracy was 52/150 = 34.7%, differing by one
case from generated accuracy. Complete answer likelihood ranking and greedy
first-token generation are different procedures; report them separately.
Combined option accuracy increased 236/450 = 52.4% to 266/450 = 59.1%; generated
accuracy increased 235/450 = 52.2% to 265/450 = 58.9%. Per-task performance matters
more than the combined figure.

X declined by one correct answer (0.7 percentage points), while y gained 19
(12.7 points). Relationship generation gained 12 (8.0 points). This is useful
y progress and broadly similar aggregate x performance, but not a strict
no-regression result. Of the 98 previously correct x answers, 87 remained correct,
11 became wrong and 10 old errors were corrected. For y, 76 remained correct,
10 became wrong and 29 old errors were corrected. No statistical non-inferiority
claim follows from this single before/after comparison.

### Content controls and references

| Final condition | X | Y | Separation |
|---|---:|---:|---:|
| Correct input, option accuracy | 64.7% | 70.0% | 42.7% |
| Contrasting input, option accuracy | 23/150 = 15.3% | 16/150 = 10.7% | 45/150 = 30.0% |
| Contrasting input, generated accuracy | 15.3% | 10.7% | 46/150 = 30.7% |
| Zero input, option accuracy | 33.3% | 33.3% | 33.3% |
| Direct linear reference | 72.7% | 80.7% | 44.7% |
| Direct small MLP reference | 67.3% | 76.7% | 54.7% |
| Shuffled-label linear reference | 26.7% | 40.0% | 36.0% |

Separation is above the balanced constant-answer baseline, and contrasting input
reduces correctness against the original target. However, the gain is modest:
64 correct versus 50 for a constant answer, with 19 fewer correct after a contrast.
It remains below both direct references (67 and 82 correct). **This does not
establish reliable relationship interpretation.** The stronger direction results
must not conceal the weak relationship result. One seed, two development games,
selected examples and correlated histories do not establish significance or
broad generalization. No individual-vector ablation proves both tokens necessary.

### Word matching and class errors

All 450 final generated answers use the requested vocabulary for their task.
There are no paraphrases rejected by the exact-word metric in this run. Thus the
remaining errors are wrong categories, not merely different phrasing. Confusions
and paired changes are saved in `evaluation_details.json` and notebook27.

Relationship generated recall: closer 25/50 = 50%, farther 16/50 = 32%, unchanged
22/50 = 44%. The model generated closer 65 times, farther 37 and unchanged 48;
true classes each occur 50 times. In 22 of 50 genuinely farther cases, it said
closer. This polarity confusion is materially important. Option ranking gives
23/50 for unchanged instead of 22/50; other class counts match generation.

For the first stored Validation pair, A1–D1 distance changes 11.174→6.316ft; the
model correctly says closer. The next changes 3.589→8.591ft but incorrectly gets
closer. The third changes 9.983→10.420ft and correctly gets unchanged. These are
the first three stored cases, not score-selected successes. All 450 cases are
available for inspection.

Final option accuracy by game: x 47/75 = 62.7% and 50/75 = 66.7%; y 56/75 = 74.7%
and 49/75 = 65.3%; separation 30/75 = 40.0% and 34/75 = 45.3%. There are only six
Validation examples per pair, so per-pair conclusions would be especially unstable.

### Training fit and loss history

Training option accuracy is x 505/600 = 84.2%, y 472/600 = 78.7%, separation
386/600 = 64.3%; total 1,363/1,800 = 75.7%. The relationship Training/Validation
gap remains substantial. A lower Training loss does not solve generalization.

Joint Validation NLL across epochs 1–4: 0.4045, 0.3901, 0.3803, 0.3831. The final
epoch was not the lowest numeric loss; it follows the declared final-epoch rule.
There are no per-epoch factual accuracy measurements and no convergence claim.
Final per-task Validation losses: x 0.3666, y 0.3503, separation 0.4234. Initial
relationship Training NLL was 1.1265 and final 0.2845; most loss reduction alone
would have overstated the factual result.

## What v1 means now

**The first defined training/evaluation cycle is complete, and an evaluated v1
candidate is saved. It is not a validated completed alignment system.** It
supports useful but imperfect individual-direction mappings. Relationship learning
has improved modestly but is still weak, particularly farther-versus-closer.
It is suitable as an honestly documented experimental candidate, not proof that
language alignment improves tactical labeling.

No broader semantic understanding, full-scene description, same-team or ball
relationship competence, pretrained-encoder superiority or low-label activity
recognition benefit is established. Deciding whether to study this candidate
as-is downstream or improve relationship alignment is a subsequent research
choice. No further training or downstream classifier is started under this run.

## Export and verification

Local projector-only inference bundle: `connector.pt` beside the full checkpoint.
Its manifest `alignment_v1_manifest.json` is in the report folder, with hashes,
backbone dependencies, task scope, measured metrics and limitations. The status
is deliberately `evaluated_candidate`. Simple above-baseline/contrast booleans
are descriptive checks, not significance tests or readiness certification.

Exported projection outputs match the source checkpoint exactly on real selected
one- and two-object inputs after round-trip loading. Verified source snapshots
are archived with the ignored checkpoint. The exported `example.json` contains
the actual first Training relationship record, ten positions/distances, two
96-value context vectors and projected-vector previews. It illustrates training
input and calculated target, not a claimed Training prediction.

Thirty-two unit checks passed before real training. All 2,250 labels, exact replay,
counts, unique histories and donor mappings were independently checked. Frozen
and source preservation, final checkpoint reload, source snapshot hashes and
connector round-trip checks passed. All earlier checkpoints are preserved.

Final v1 verification:32 unit checks passed before real training; notebook static
and complete HTML execution passed; finalcheckpoint strictreload/finiteweights,
frozen/source preservation,connector1/2-vector real-input roundtrip and source
snapshot hashes passed;curve inspected after layout repair;Git whitespace checks
passed. Notebook27 opened manually at localhost:2722. Trainingprocess ended;
no further training,Testing evaluation or downstream classifier queued.

## Research sequence clarified — 25 October 2026

V1's completed training cycle makes it an available experimental reference, not
proof of completed alignment. The recommended next priority is to evaluate its
use for direct group-activity prediction and classification from Qwen hidden
representations before optional V2 alignment training. Better direction/distance
answers are intermediate outcomes; downstream benefit is still a hypothesis.

V2 MAY be trained later for the new Qwen configuration and answer interface;
it has not been trained or queued. The stopped interface-only comparison does
not test that training proposal. Read IMPLEMENTATION_PLAN.md for the proposed
controls, group-input interface decision, supervision accounting, and separate
interpretation of direct inference versus classifier results. No downstream
experiment was launched by this documentation update.
