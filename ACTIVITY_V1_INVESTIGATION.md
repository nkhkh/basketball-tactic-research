# Why V1 did not improve activity classification

25 October 2026. User authorized a review of NETS and SensorLLM and the needed
investigations. This is an exploratory Training/Validation investigation. The
original V1 weights and classification reports remain unchanged. No new Testing
evaluation, larger model download or direct activity-answer generation is run.

## The main correction to our interpretation

Our first classifier run was a **frozen-feature test**: fixed movement encoder,
fixed V1 MLP, fixed Qwen, trainable linear classification layer. It completed that
experiment; it did not complete the same task-adaptation procedure as SensorLLM.
Calling it evidence against the entire combined methodology would be premature.

NETS fine-tunes its movement network for group activity recognition after
forecasting pretraining. Its classification head separately sums attackers and
defenders and retains the ball. Its analysis describes player-index clusters
without team pooling. These are different training conditions from our frozen
encoder probe. Data, class definitions and split descriptions also differ, so
paper scores are not a directly comparable target. See
[NETS sections 3.3, 6–7](https://arxiv.org/html/2209.00451v1).

SensorLLM aligns individual sensor channels, then combines channels for activity
classification. Its last-input-token readout resembles ours, but its official
task-training also updates the projector. It uses channel boundary tokens and
computed statistical text. Thus moving from separate-player alignment to a group
input is not inherently a mistake: separate-to-combined input is also part of its
design, with a supervised adaptation stage. See
[SensorLLM sections 3.2–3.3](https://arxiv.org/html/2410.10624v4).

The official code confirms the important training difference. At pinned commit
`ddd17fecb508fcfa5ae156dbd37902e3ddbf652a`,
[train.py](https://github.com/cruiseresearchgroup/SensorLLM/blob/ddd17fecb508fcfa5ae156dbd37902e3ddbf652a/sensorllm/train/train.py#L219-L265)
re-enables projector gradients, defaults its tuning flag to true, and enables
classifier gradients. The
[classification command](https://github.com/cruiseresearchgroup/SensorLLM/blob/ddd17fecb508fcfa5ae156dbd37902e3ddbf652a/readme.md#L120-L161)
freezes the LLM and time-series encoder without disabling projector tuning.
Our earlier decision to freeze V1 was a valid controlled first test, but a more
restricted test. It should not be presented as a faithful full SensorLLM run.

The source defaults to a last-token time-series embedding, so we should not
invent a claim that it always retains every raw time step as a separate LLM token.
Reference versions, relevant source lines and blob hashes are in `references.json`.

## Questions investigated and controls

1. **Was there a feature-extraction or labeling mismatch?** Recompute original
   Qwen features from the same prepared Training/Validation scenes. Check matching
   scene IDs, frozen artifact hashes, actual readout positions and saved features.
2. **Is the classifier simply too flexible?** Choose regularization using six
   leave-one-Training-game-out folds. Also test 32-dimensional PCA for Qwen.
   Fit scaling/PCA inside each fold, not on held-out games. Validation is examined
   after Training-only selection; Testing is never used.
3. **Did we choose the wrong Qwen readout?** Use a fixed list of earlier layers,
   player-token means, separate team sums, last player and all-token mean. Each
   uses the same original linear-head settings; no search beyond that list.
4. **Does arbitrary player ordering change predictions?** Reverse named lines
   within each team, preserving each name/vector pair and the physical scene.
   Apply the original saved classifier without refitting.
5. **Does simply including the ball fix it?** Append a shared-MLP-projected Ball
   token. This is an unaligned ball-input control, not a trained ball-aware model.
6. **Does input-vector magnitude explain the gap?** After observing a large
   projected-token versus vocabulary-token norm difference, test one common scale
   factor derived from Training/model statistics, with no labels or Validation
   used to pick it. This is explicitly a post-hoc control.
7. **Does the missing supervised adaptation step matter?** Run one matched,
   fixed eight-epoch comparison: copied V1 MLP plus new head versus frozen V1 plus
   an identically initialized head. Keep encoder/Qwen frozen, input format,
   scenes, scaling and batches matched. Evaluate Validation only after training.
   This is a diagnostic task-adaptation branch, not a new language-alignment V2.

All original heads/models remain available. Additional heads reuse the same
565 Training activity labels; these are not new independent labeled examples.
Validation has already been used repeatedly in this project. These development
diagnostics do not constitute independent confirmation or statistical significance.

## Results from saved features and frozen readouts

The original Qwen features recomputed **exactly**: maximum absolute difference
zero. The last input token is a real token, not padding. Original label selection,
class order and source artifacts match. This found no evidence of those specific
implementation mistakes; it is not a claim that every possible bug is excluded.

Training-game cross-validation chose stronger regularization for Qwen. Its
Training balanced accuracy fell from 100% to 71.2%, while Validation was 60.3%,
below the original 64.0%. PCA with 32 components scored 60.0% on Validation.
This reduces apparent fitting of Training examples without recovering the missing
activity performance. It does not prove all regularizers/dimensions would fail.

Using the same Training-only selection procedure, geometry reached 81.2% and
projected team sums before Qwen 71.4%. Combining Qwen features with geometry
reached 74.0%, below geometry alone. These values are exploratory Validation
results, not replacements for the original fixed-run Testing scores.

Other Qwen hidden layers/readouts ranged from 52.5% to 60.2% Validation balanced
accuracy; the original final-state readout was 64.0%. Appending the unaligned ball
token scored 63.7%. **There is no simple readout or ball-append fix in this set.**
This does not mean the ball is irrelevant or that a properly trained ball-aware
representation could not help.

Reversing the named lines changed **46/184 Validation predictions (25%)** and
reduced the unchanged classifier's balanced accuracy from 64.0% to 55.9%.
It also changed 123/565 Training predictions and reduced Training balanced
accuracy from 100% to 62.4%. Refitting on reversed-order features yielded 63.7%
Validation, so merely choosing that other fixed order is not a fix either.

This establishes order sensitivity, not that ordering alone caused the whole
generalization gap. Summing player representations **after** a causal LLM is not
automatically permutation invariant: each token representation already depends
on the preceding token order. Our tested final-layer team sums scored only 52.5%.

An important domain distinction is that wearable channels can have fixed meanings
(sensor type/axis/location), while our A1–A5/D1–D5 slots are sorted IDs, not fixed
basketball roles. Treating arbitrary player slots as stable semantic channels may
introduce nuisance information. This is our methodological inference, supported
by the ordering control, not a demonstrated single cause.

## Task-adaptation comparison

The fixed diagnostic run completed in 545 seconds. Both branches start with the same fresh linear
head. They use the same eight epochs, batch order, head Adam learning rate .001,
head L2 .01, and original Training feature normalization. Only the adapted branch
updates a copied V1 MLP at learning rate 1e-5. Head and projector gradients are
clipped separately at 1. Microbatches use the full batch's class-weight denominator
so accumulation matches the intended weighted cross-entropy.

No Validation loss/score is used during updates, stopping or epoch selection.
The final eighth epoch is the declared result. It is one bounded test, not a
claim of convergence or a complete SensorLLM reproduction. A negative result
cannot rule out better task-aware optimization; a positive result still requires
careful evaluation and does not prove direct generated activity labels work.

### Measured task-adaptation result

| Branch | Training balanced accuracy | Validation balanced accuracy | Validation macro F1 |
| --- | ---: | ---: | ---: |
| Matched frozen connector + head | 86.1% | 64.9% | 63.1% |
| Copied V1 connector + head, both task-trained | 97.7% | 68.5% | 69.1% |

The copied connector plus head gained **3.6 percentage points** over the matched
frozen-connector branch on Validation. Its confusion matrix is
`[[116,19],[24,25]]`: 116/135 picks and 25/49 handoffs recognized. All 565 Training
scenes were used for 8 epochs / 568 updates per branch. The original first-run convex
linear fit remains 64.0% Validation; the new matched Adam control is 64.9%.

This supports task adaptation as a useful candidate under this bounded schedule,
not a confirmed general improvement. The adapted result 68.5% remains below the
original movement+ball 70.3% and geometry 78.8% (or 81.2% with Training-only CV).
It still has a large Training/Validation gap. Thus freezing the connector was an
important methodological restriction, but correcting it did not by itself close
the gap. One seed, eight fixed epochs and repeatedly used Validation games do not
establish convergence, significance, or a final best architecture.

The gain is uneven: game 179612 rises from 66.1% to 72.1% balanced accuracy,
while game 184439 changes 61.7% to 62.0%. Against the matched control, aggregate
handoff recall falls from 28/49 to 25/49; the overall gain comes from better pick
recognition (98/135 to 116/135) and fewer false handoff predictions. This is not
an established solution to the handoff weakness. Per-game results were computed
from saved features, without a new fit or model forward pass.

This also does NOT isolate the value of prior language alignment: a future matched
random-connector task-training control would be needed for that stronger claim.
No new Testing score exists for this copied model. It is not promoted over V1.
A classifier improvement does not establish direct generated activity labels or
preservation of earlier movement-QA abilities.

## Input-scale control

The V1 projected-token median norm on Training is 10.50, versus 0.94 for the fixed
vocabulary reference sample. We tested exactly one factor, 0.0891, calculated
without activity labels or Validation: multiply all projected vectors by the
reference norm divided by the Training norm. The resulting fixed-setting classifier
scored 52.9% Validation balanced accuracy, below 64.0% original.

This failed control is useful: **the norm difference is not evidence of a simple
normalization bug that can be fixed by matching text-token magnitudes.** Continuous
prefixes can use different scales. It does not rule out every calibration method.
The original model weights were not changed by this check.

## What these findings do and do not support

The strongest established methodological difference is that V1 classification
initially did not adapt its projector for the supervised group task. A second
measured weakness is player-order sensitivity. The automatic alignment targets
also cover endpoint directions and attacker–defender distance changes, not ball
transfer, attacker–attacker cooperation or complete tactical sequences. Whether
changing those targets helps is a separate, untested hypothesis.

There are other differences from the papers: domain, data volume, backbone size,
alignment targets and channel markers/statistical prompts. These are not proof
that any one explains our score. The 0.6B model's text-answer arithmetic failures
do not establish a ceiling on hidden-state activity classification. No larger
model is required or downloaded by this investigation.

The data are sufficient to reveal differences between methods in a first study;
geometry's stronger scores on the same labels argue against blaming only the
existence or quantity of labels. Nevertheless, a few Training games, provider
labels, class imbalance and narrow temporal coverage limit conclusions for every
method. Better forecasting/alignment fact scores alone cannot establish better
activity classification.

Original Testing is left untouched by all these diagnostics. Its previously
reported scores must not be assigned to new diagnostic heads or connector copies.

## Files and reproducibility

Configs: `configs/activity_investigation.json`, `configs/activity_task_diagnostic.json`.
Explicit commands: `python -m src.evaluation.activity_diagnostics --run`,
`python -m src.evaluation.activity_readouts --run`,
`python -m src.training.activity_adaptation --run`,
`python -m src.evaluation.activity_scale --run` inside the project environment.
These have explicit run guards; notebook opening never invokes them.

Reports: `outputs/classification/activity-v1-investigation-2026-10-25/`.
Features and the diagnostic copied connector/head are under the matching ignored
`outputs/checkpoints/classification/` directory. The original V1 classification
artifacts remain in their original directory. Reference hashes and per-condition
results are retained so later sessions need not rerun the investigation to explain it.

## Completion and interpretation for the research

The strongest measured findings are: original feature extraction is reproducible;
classifier regularization/PCA and the specified readout/ball/scale controls do not
recover the gap; the saved classifier is sensitive to irrelevant named-line order;
a bounded task-aware connector update improves over its matched frozen control
but remains below the stronger movement/geometry references.

We should not conclude that separate-player alignment is fundamentally wrong,
that more forecasting epochs must fix classification, that the LLM destroyed all
information, or that a larger LLM is necessary. Nor should we claim V2 is complete.
The evidence supports a narrower statement: the first frozen pipeline lacks a
paper-style task-adaptation step and robust group representation, and the tested
partial correction offers modest development improvement, not a demonstrated
language advantage over simpler classifiers.

Before a new final model, define a fair task-aware comparison: aligned versus
randomly initialized connector with the same supervised adaptation, comparable
Training-only model selection, and a baseline allowed its appropriate task
training. Address arbitrary player ordering deliberately. Richer role/ball
alignment or a new V2 should target the measured group-task limitations, rather
than assume better endpoint-QA scores guarantee better activity classification.
These are recommendations, not automatically queued experiments.

All GPU processes finished. Original encoder, V1 connector and first classifier
artifacts are preserved. The diagnostic copied connector is stored separately.
`analysis.json` consolidates the reports; source references are pinned. Final
verification reconstructs saved task-branch metrics on CPU without new inference
or fitting and checks Training-fold means/source artifacts. Notebook section 35
reads the evidence and explanations only. No Testing score is assigned to any
new diagnostic model.
