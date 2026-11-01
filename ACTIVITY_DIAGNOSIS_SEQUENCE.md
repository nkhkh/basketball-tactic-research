# Where the language pipeline falls short: diagnostic sequence

Started 25 October 2026; completed 26 October 2026. User authorized the sequence:
locate the representation bottleneck, inspect disagreements, evaluate nested
reduced-label aligned/fresh training, then recommend a targeted V2 change.
This does not launch V2, a larger model, new Testing or direct activity generation.

## What we are investigating

We have evidence that prior V1 alignment can help relative to a fresh connector
under a particular full-label activity-training budget. We do not have evidence
that our language pipeline beats movement or geometry baselines. Forecasting,
movement-language questions, classifier accuracy and generated activity answers
are separate outcomes. These tests address classification, not generated labels.

## 1. Find where activity information becomes harder to recover

We use the original frozen movement encoder 277, original frozen V1 MLP and frozen
Qwen 0.6B, not activity-tuned versions. All layers see the same histories. Each
player has a vector; for the main comparison, sum five attacker vectors and sum
five defender vectors at each stage, then concatenate the two sums. Direct ball
input is excluded consistently from those three readouts; the encoder context
can already carry indirect ball information. Qwen receives the same 10 namedplayers.

A linear classifier maps each feature set to pick/handoff scores. We select its
L2 penalty from.01/.1/1/10 using leave-one-Training-game-out evaluation across six
Training games. This means hold out one Training game, fit using the other five,
repeat for each game, then choose the penalty with highest mean game score.
L2 discourages large classifier weights; it can reduce fitting of incidental
Training details. Validation is evaluated after that selection. This cross-validation tests the
classifier on frozen features; movement/language pretraining already used
unlabeled histories from the six Training games. Scaling is fitted separately inside
each fold; there is no Validation fitting or Testing. A lower score means these
activity distinctions are less accessible to this classifier, not that all
information has been mathematically destroyed.

We also use PCA to compress every representation to 32 features. PCA chooses
high-variance directions without labels; it is fitted only on the fitting portion
inside each fold. Equal dimensions reduce one confound but do not make the
representations identical in information or inductive bias. A separate last-token
Qwen readout matches the original classification interface.

| Frozen representation | Original dimensions, Validation BACC | PCA32, Validation BACC |
| --- | ---: | ---: |
| Encoder player team sums | 69.41% | 68.95% |
| MLP player team sums | 71.36% | 67.75% |
| Qwen player team sums | 62.74% | 60.15% |
| Qwen last input token | 60.33% | 59.95% |

The same degradation appears in the selected Training-game cross-validation:
MLP72.3% versus Qwen team sums 64.6%. This suggests a difficulty in the Qwen
transformation/readout under the current interface, not an obvious MLP-only
collapse. PCA does not remove the gap. Causal attention, ordering, different
contextualization and linear separability remain possible contributors; these
probes do not identify one mechanism or rule out useful nonlinear readouts.

A geometry comparison uses the same classifier procedure and histories:
- With ball coordinates, player–ball proximity and ball speed:81.19% Validation.
- Without any direct ball features:66.64% Validation.
- With PCA32:79.06% versus 67.93%, respectively.

The 14.55 percentage-point raw gap supports the importance of direct ball-derived
information in this representation family. It does not prove a learned ball token
will recover the gap. Removing ball features changes dimensions and geometry;
our earlier unaligned ball-append control failed, and is a different experiment.

## 2. Inspect disagreements rather than invent a single explanation

Compare the geometry-with-ball and Qwen-last classifiers from the SAME probe
procedure. All 184Validation scenes belong to one of four groups:

| Group | Scenes | Picks | Handoffs |
| --- | ---: | ---: | ---: |
| Geometry correct, Qwen wrong | 46 | 27 | 19 |
| Qwen correct, geometry wrong | 16 | 12 | 4 |
| Both wrong | 19 | 14 | 5 |
| Both correct | 103 | 82 | 21 |

Select up to 3 examples of each class/group by a fixed SHA256 ordering of window IDs
(24 total). This is a disclosed deterministic selection, not a search for the most
persuasive pictures. Each plot shows all 11 trajectories and five attacker–ball
planar distances across the actual 10 observations, spanning 1.08 seconds.
The notebook lets you browse every saved example and its calculated statistics.

Visual review of cases 57,128,156 and 158:
- Case 57, geometry-correct/Qwen-wrong provider handoff: A2 initially lies nearest
  the ball; A4 approaches and becomes nearest around 0.4 s. The temporal transition
  is more specific than simply saying one player moves left or two players approach.
- Case 128, same error group/provider handoff: the nearest attacker changes twice;
  A4 moves away and A5 ends nearest. Multiple switches show why nearest-player
  identity is a coordinate proxy rather than reliable possession annotation.
- Case 156, provider pick: A4 remains nearest the ball while both move. A rule based
  only on switching nearest players would miss distinctions between many scenes.
- Case 158, both-wrong provider handoff: the short history and changing distances
  do not establish event semantics. We cannot declare the provider label wrong
  from this tracking visualization. Longer context/video may be needed for review.

Average ball path length is approximately 10.02 feet in BOTH disagreement directions.
The fraction with at least one nearest-attacker switch is 41.3% versus 37.5%.
These aggregate summaries do not identify a clear universal error rule. Local
ball/player relationships are plausible missing cues; expert possession, actual
passes/screens and label errors were not established. Do not call these examples
proof of what Qwen understood or ignored.

### Tracking-quality check of these same histories

Player detected fractions average 96.8–99.0% across agreement groups. Every selected
Validation ball sample has detected=false. The imported dataset dictionary defines
isDetected 0 as extrapolated. We verified all 1,840 corresponding raw ball flags and
exact x/y equality with the prepared histories, without modifying either source.
This flag has no variation here and cannot distinguish the error groups.
Provider-estimated ball predError averages 1.52 feet for geometry-right/Qwen-wrong,
1.78 for reverse,1.71 forboth-wrong and 1.56 forboth-right. These are provider uncertainty
estimates, not measured errors. There is no obvious elevated uncertainty specific
to geometry-right/Qwen-wrong cases, so we cannot blame that group on visibly worse
tracking. Proximity changes remain noisy coordinate proxies, not verified
possession; future descriptive targets should avoid pretending high decimal
precision establishes physical certainty. No sample exclusions/preparation changes
were introduced. Raw/processed quality reports are saved separately.

## 3. Test label efficiency with paired activity training

For each Training game and activity class, create a seeded permutation; take its
first 10%,25% or 50%, rounding stratum counts and retaining at least one example.
This produces 58(46 picks/12 handoffs),140(112/28)and 281(224/57)labels.
The subsets are nested within each seed. Seeds 42/7/123 change WHICH scenes are
selected; model initialization is fixed. These are three label-subset replicates,
not three independently initialized networks or independent datasets.

For each subset, compare two starts:
1. Original V1 movement-language-aligned MLP + fresh classifier.
2. Fresh seed 42MLP, without movement-language alignment + the identical classifier.

The original movement encoder and Qwen remain frozen in both branches. Correct
activity labels never enter Qwen's prompt; they are separate classifier-loss targets. The MLP
and head learn only from the selected activity labels. Each branch fits its own
initial feature mean/std on SELECTED Training histories only. Class weights also
use selected labels. Identical local batch orders, optimizer, eight epochs,
learning rates and clipping make aligned/fresh pairs comparable. No Validation
is used to stop, choose checkpoints or tune settings. Save the final eighth epoch.

An epoch means one pass over that label subset. Eight epochs give 64/144/288 updates
for the three sizes, versus 568 at 100%. Therefore this is a fixed-epoch learning
curve, not equal compute or a guarantee of convergence. Training data may have
been used earlier WITHOUT activity labels for movement/language pretraining.
No activity-tuned checkpoint trained on all 565 labels is used as a start.

We also fit fixed-penalty geometry and frozen movement+ball classifier controls
on the exact same subsets. Their fitting procedure differs from the neural
MLP/head training, so only aligned/fresh pairs isolate connector initialization.
The existing 100% eight-epoch aligned/fresh runs are reused, not duplicated.

This is a RETROSPECTIVE label-efficiency diagnostic: the architecture and settings
were developed using earlier full-label results. Validation games were consulted
repeatedly. Do not present it as an untouched low-label benchmark, a significance
claim, or evidence of transfer to unseen tactics. Three subset replicates do not
measure weight-initialization uncertainty. The 100% point has just one existing pair.

### Completed label-efficiency results

The 18 new MLP/head runs finished in 46.79 minutes. Values below are Validation
balanced accuracy, averaged across three LABEL SUBSET seeds; ± is sample standard
deviation across those subsets, not a confidence interval or variation across
network initializations.100% reuses one earlier matched pair.

| Activity labels | Scenes | Aligned MLP + head | Fresh MLP + head | Geometry, fixed head procedure | Frozen movement + ball |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10% | 58 | 52.24 ± 0.67% | 48.79 ± 7.63% | 68.51% | 57.16% |
| 25% | 140 | 54.68 ± 3.99% | 51.40 ± 1.23% | 72.83% | 57.81% |
| 50% | 281 | 52.05 ± 0.09% | 53.29 ± 3.09% | 77.50% | 65.41% |
| 100%, reused | 565 | 68.47% | 59.00% | 78.78% | 70.33% |

Aligned selected-Training balanced accuracy averages 100%,100% and 99.05% at the
three reduced budgets. The discrepancy with Validation is substantial overfitting.
The full-label advantage does not establish useful low-label performance under
this fixed-eight-epoch MLP-adaptation protocol. The 50% average slightly favors fresh
initialization on balanced accuracy; do not hide that reversal.

A post-hoc ranking diagnostic uses existing saved logits, without changing any
threshold/prediction or choosing models. Handoff ROC AUC is the probability a
random handoff receives a higher handoff-minus-pick score than a random pick;
ties count half and 0.5 is chance. Mean aligned/fresh AUC is.607/.497 at 10%,
.628/.525 at 25%,.625/.580 at 50%,and.708/.680 for the reused 100% pair.
Thus near-chance hard classification does not mean absolutely no ranking signal.
AUC does not establish calibrated probabilities, good decisions or semantic
understanding, and it does not replace our primary balanced-accuracy result.

### Important post-hoc control: freeze the MLP on scarce labels

After observing nearly perfect Training fits, run 18 bounded head-only controls on
cached ORIGINAL Qwen features. Same selected examples, original random head,
branch-specific selected-Training scaling, class weights, batches, eight epochs,
head Adam/L2/clipping. **Encoder, MLP and Qwen ALL stay fixed.** This differs from
section 39, which trained the encoder while freezing the MLP. Only the classifier
learns here. No new LLM inference is needed.

| Activity labels | Aligned V1, head only | Fresh frozen MLP, head only | Aligned V1, MLP + head |
| --- | ---: | ---: | ---: |
| 10% | 58.23% | 47.57% | 52.24% |
| 25% | 63.42% | 46.64% | 54.68% |
| 50% | 60.70% | 49.95% | 52.05% |

Aligned head-only features outperform fresh head-only features in all 9 paired
subset cases, with mean advantages 10.66/16.78/10.75 percentagepoints at the three
budgets. Updating the aligned MLP instead lowers the mean by 5.99/8.74/8.66 points.
This is evidence that low-label supervised MLP adaptation can erase useful
activity accessibility in our protocol; V1 alignment is not useless. At 100%, the
older matched experiment favored MLP adaptation 68.47% over head-only 64.87%, so
the sensible adaptation policy depends on label availability.

The head-only controls were CPU float32. A bounded MPS replay of six cases
(seed 42, all budgets/both initial representations) reproduced EVERY Training and
Validation prediction, with maximum head parameter difference below 0.00000004. This
makes a CPU/GPU arithmetic explanation for these representative gains unlikely.
No frozen backbone weights were updated. These controls were chosen AFTER
observing overfitting and are exploratory, not independent confirmation.
They still do not beat the geometry baseline or establish that Qwen is necessary:
a low-label before/after-Qwen comparison would be needed for that stronger claim.

## Saved records, code and recovery

Config: configs/activity_diagnosis_sequence.json. Explicit stages:
- src/evaluation/activity_sequence.py: extract, probe, inspect.
- src/training/activity_label_efficiency.py:18 paired-subset runs with --train.
- src/evaluation/activity_sequence_report.py: saved-artifact verification/assembly;
  this reconstructs classifier predictions without new backbone inference or task
  optimization. Deterministic baseline verification refits are a separate command.

Reports: outputs/classification/activity-diagnosis-sequence-2026-10-25/.
Local ignored features, classifiers and independent run checkpoints:
outputs/checkpoints/classification/activity-diagnosis-sequence-2026-10-25/.
Original checkpoints and all earlier results remain preserved.

The first reduced-label launch was interrupted by a session change after epoch 2
of its first run. No reduced-label result completed. Both partial directories
were preserved as label_efficiency_interrupted_2026_10_26; recovery.json records
restarting from original weights. It is not an exact continuation or extra
completed replicate. Probe/inspection results were preserved. A plotting-only
integer window-ID formatting fix occurred after probing; the exact earlier code
is archived and its hash verified. No learned features or fitted probes changed.

Three synthetic tests check nested stratified sampling, direct-ball exclusion and
team-pooling permutation invariance. Saved-artifact verification reconstructs
all probe predictions and replays Training-only regularization selection.
All 18 neural runs, 18 post-hoc head-only controls, six backend replays and saved-output
verification completed. Original backbones stayed unchanged. No further experiment
is queued. The 18 geometry/movement baseline heads were independently refitted on
CPU to export/verify their coefficients; those are duplicate verification fits,
not extra independent experiments. All originals and partial recovery artifacts
remain preserved.

## What the completed diagnostic components support

| Possible cause | What we measured | Strength and limit |
| --- | --- | --- |
| Qwen interface/readout makes activity distinctions harder to recover | Same-procedure MLP team sums 71.36% vs Qwen 62.74%; PCA32 gap also persists | Measured linear-accessibility weakness; not proof of irreversible information loss or a fundamental Qwen ceiling |
| Missing direct ball/interaction information | Geometry 81.19% with ball vs 66.64% without;24 visible examples and disagreement counts | Strong clue for this feature family; does not prove appending/training a ball token fixes the language path |
| Supervised MLP/head overfitting on small label sets | Several subsets nearly 100% Training while Validation is near 50% | Actual generalization failure under this fixed schedule; not evidence more epochs or a bigger MLP are needed |
| Alignment targets emphasize insufficient details | V1 describes individual displacement and pair-distance change; some observed distinctions involve who is near the ball over time | Plausible objective mismatch; current investigation does not causally test new alignment targets |
| Poor tracking or incorrect activity labels | Ball flags/uncertainty checked; no particular disagreement group shows clearly worse provider uncertainty | Ball is modeled/extrapolated here, but this does not explain the language gap; no independent label verification or measured ground-truth error |
| Arbitrary player order | Earlier unchanged-classifier control flipped 46 of 184 predictions | Established sensitivity, not isolated sole cause; no new order-augmentation training was run |

A larger LLM was not downloaded or tested. These results do not establish that
model size, lack of thinking mode or longer forecasting is the required solution.
Raw coordinates are not missing; the current pipeline may be using them poorly.

## Targeted next candidate, proposed only

First, preserve the frozen-encoder/frozen-MLP head-only protocol as the
low-label V1 reference: this investigation showed that adapting the MLP can hurt.
Do not assume a V2 alignment run is needed to obtain that protocol improvement.

For the remaining representation gap, the most grounded V2 candidate is
**ball- and interaction-aware alignment**, rather
than simply more training on the same direction/distance questions. Keep the
original movement encoder as the label-free start and train the connector on
coordinate-derived descriptions that include the Ball token and temporal
player–ball relations alongside the existing player movement questions.

For example, a target may describe: “The nearest tracked attacker to the ball
changes from A2 near the start to A4 near the end.” This is more relevant to an
exchange than “A4 moves left,” while avoiding an unsupported claim that a handoff
or a pass occurred. Ambiguous nearest-player changes should be described cautiously
or omitted using a disclosed coordinate/uncertainty rule. No provider activity
name/participant metadata should become a synthetic answer or input feature.
Retain original player questions so that learning ball facts does not simply
replace the earlier movement alignment.

First verify that frozen Qwen can answer the proposed explicit-text questions;
then use an aligned/fresh or V1/V2 control with the SAME ball-aware interface,
activity-label subsets and downstream optimizer. Compare both before and after
Qwen. Otherwise a gain could come from adding ball inputs rather than improved
alignment. Player-order augmentation is a separate candidate; do not change it
in the same first comparison if we want to learn which change helps.

This is a recommendation, not a trained V2 or guaranteed remedy. A successful
movement-language QA score must still translate into better downstream results.
Direct generated activity prediction remains a separate untested research task.
