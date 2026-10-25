# Relationship investigation — 25 October 2026

We inspected the saved alignment-v1 answers and coordinates without training,
loading Qwen, fitting another decoder or reading Testing. Results are in notebook
section 28 and `outputs/alignment/alignment-v1-relationships-2026-10-25/investigation/`.
Reproduce with `.venv/bin/python -m src.evaluation.relationship_investigation`.
This script reads three saved JSON reports, checks calculations, groups errors
and draws paths. It does not modify model checkpoints or the dataset.

The strongest finding is a weakness in recognizing **increasing distance**.
The available evidence does not identify a single player pair, faulty target
formula or wording error as the cause. Both the language bridge and the direct
embedding decoder remain imperfect.

## Which relationships are we actually teaching?

All 25 combinations of A1–A5 with D1–D5, not just A1–D1 or matching indices.
These names are local slots sorted by player ID, not basketball positions or
defensive assignments. A1 in different windows need not identify the same athlete.
There are 600 Training and 150 Validation histories: each pair has 8 Training and
2 Validation cases for EACH of three answers (24/6 total per pair).

We do not yet train teammate–teammate, defender–defender or player–ball questions.
Nor do we ask who is guarding whom, who sets a screen, or whether a tactic occurs.
The frozen encoder sees the full eleven-object scene, but Qwen receives only the
two queried context vectors, separately projected and explicitly named.

The exact example question is:

> Compare the planar distance between A1 and D1 at the end versus the start of this observed window. Answer only closer, farther, or unchanged: closer means a decrease of more than 1 foot; farther means an increase of more than 1 foot; unchanged means the absolute change is at most 0.5 feet.

The other questions replace the two names. The answer measures **net endpoint
distance change over 1.08 seconds**, not whether the players always approach or
separate during that time. Planar means court x/y distance, ignoring height.

## Target and question checks

Independently recomputed all **600 Training + 150 Validation** distance targets
using `math.dist` on the saved observed coordinates. All targets and saved numerical
evidence agree. No future position is used. This checks our calculations, not the
provider tracking accuracy. Rotation of both players preserves their distance.

All 150 generated relationship answers use the permitted words. These errors are
incorrect categories, not valid paraphrases rejected by word matching.
Each pair question has equal counts of the three targets, so a fixed answer per
question gets 33.3%; pair names alone cannot predict its balanced answers.

The wording is explicit, but its scope is limited. Of 50 Validation cases labeled
unchanged, **12 have an intermediate distance span exceeding 1 foot**. For example,
A1–D1 changes 9.98 → 8.76 → 10.42 ft: net change +0.44 ft, so unchanged is correct
for our question even though the players first approach then separate. Qwen gets
this example right; the direct MLP says closer. “Unchanged” must not be interpreted
as “no movement” or “no interaction.”

The numeric margins also ask a compressed representation to support fairly precise
geometry. A correct x-direction answer for each player does not determine whether
their Euclidean separation increases: starting relative positions and both x/y
changes matter. That explains why this is a different task, but does not establish
which component caused our errors. No prompt paraphrase or coordinate-text Qwen
comparison was run; wording as a cause remains untested.

## What fails?

| True relationship | Qwen generated correct | Direct MLP correct |
|---|---:|---:|
| Closer | 25/50 = 50% | 31/50 = 62% |
| Farther | **16/50 = 32%** | **33/50 = 66%** |
| Unchanged | 22/50 = 44% | 18/50 = 36% |
| All | 63/150 = 42% | 82/150 = 54.7% |

Qwen says closer in 22 of the 50 genuinely farther cases. **24 of its 34 farther
errors have strictly increasing sampled distances**. Reversals or an ambiguous
temporal pattern therefore cannot explain all farther failures.

Case-by-case comparison: both correct 40; direct MLP alone correct 42; Qwen alone
correct 23; both wrong 45. The MLP correctly decodes facts that the Qwen route misses
on 42 cases. This supports investigating the language interface/training, but
does not prove the encoder preserves every relationship or that the projector is
the sole bottleneck. These are two different trained interfaces, not a causal
ablation. The direct MLP fits all 600 Training answers, yet reaches only 54.7% on
Validation; its own generalization is limited. Qwen Training option accuracy was
64.3%, versus Validation option accuracy 42.7% (generated 42.0%).

Two clear failures illustrate different situations:

- A1–D2, history `179612:98919:h10`: distance rises steadily **20.17 → 27.04 ft**.
  Qwen says closer; the direct MLP correctly says farther.
- A1–D1, `184439:46169:h10`: distance rises steadily **3.59 → 8.59 ft**.
  Both models incorrectly say closer. Coordinates support the farther target.

These plots are saved in `investigation/paths.png`. Cases are the first stored
example in each declared outcome category, plus the first farther→closer error
and unchanged case with >1 ft intermediate span. Rules can select the same history
twice; these panels are illustrations, not independent evidence or representative
population estimates. All 150 records remain available in the notebook table.

## Small versus large changes

| Absolute net distance change | Cases | Qwen correct | Direct MLP correct |
|---|---:|---:|---:|
| 1–2 ft | 27 | 8 = 29.6% | 14 = 51.9% |
| 2–4 ft | 33 | 12 = 36.4% | 19 = 57.6% |
| >4 ft | 40 | 21 = 52.5% | 31 = 77.5% |

Larger changes are easier descriptively, but even large changes frequently fail.
Class-conditioned tables are saved because the groups have different class mixes;
these rates are not evidence that increasing a threshold will solve alignment.
The unchanged class is reported separately rather than mixed into this table.

Pairs beginning ≤6 ft apart: Qwen 7/22 = 31.8%, MLP 10/22 = 45.5%.
Pairs beginning >24 ft apart: Qwen 24/46 = 52.2%, MLP 29/46 = 63.0%.
The latter group has more closer cases, so these aggregate rates do not isolate
distance as a cause. There are **97/150 pairs starting >12 ft apart**, versus
380/600 in Training. Arbitrary-pair sampling measures general geometry rather
than selecting tactical engagements. Distance cutoffs here are descriptive bins,
not validated definitions of guarding or a proposed replacement selection rule.

## Is one player pair responsible?

Qwen generated correct counts out of six cases per pair:

| | D1 | D2 | D3 | D4 | D5 |
|---|---:|---:|---:|---:|---:|
| A1 | 4 | 1 | 3 | 4 | 5 |
| A2 | 2 | 2 | 2 | 2 | 1 |
| A3 | 3 | 1 | 5 | 1 | 1 |
| A4 | 4 | 2 | 2 | 3 | 2 |
| A5 | 1 | 3 | 4 | 3 | 2 |

Failures are spread across slots. With only six cases per pair, a single answer
changes its accuracy by 16.7 percentage points. A1–D5 or A3–D3 scoring 5/6 does
not establish a special learned relationship. Slot-level rates also compare
different histories and athletes; they do not demonstrate player identity bias.
Both games are weak: Qwen generated 30/75 and 33/75; direct MLP 42/75 and 40/75.
The weakness is not restricted to one Validation game.

## Recommendation after this investigation

Keep v1 as the recorded baseline. Do not call its relationship capability complete,
and do not discard the movement encoder based on these results.

Before another long training run, the next useful **proposed** check is to isolate
question/interface difficulty: on Training examples, verify that frozen Qwen can
answer this endpoint-distance question when the two calculated endpoint distances
are supplied as ordinary text, and compare the original wording with a simpler
“distance decreased / increased / stayed similar” formulation. This would test
word/threshold interpretation under explicit evidence, not embedding alignment.
If that works, it strengthens the case for one controlled bridge-training
refinement; it still would not identify the sole cause or prove that prompt changes
alone help the learned connector. Changing prompt wording at inference on an adapter
trained with another wording is a separate distribution change.

Do not change question semantics, pair selection, connector architecture and training
duration together and then attribute any improvement to one of them. Any revised
target should explicitly retain endpoint semantics or deliberately label temporal
patterns separately. Closer/farther alone is an elementary fact, not a tactical label.
No such new inference/training experiment or downstream classifier is started here.
The current investigation is post-hoc development-set analysis with one seed and
two previously used games; it does not establish significance or generalization.

Verification: report assertions passed for all 750 targets, matched sample ordering,
the saved direct-MLP confusion matrix and original report hashes. Both figures
were visually inspected. Marimo static check and complete HTML execution passed;
Git whitespace check passed. Updated notebook served manually at localhost:2722.
