# Does the language-alignment stage help activity recognition?

25 October 2026. The user authorized the missing task-only control after the
V1 classification investigation. The fixed run and saved-artifact verification are complete.

## The comparison

Both versions use our **already-trained movement encoder** and frozen Qwen3-0.6B.
They differ in the MLP's starting point:

| Component | With alignment | Without alignment |
| --- | --- | --- |
| LSTM/Transformer | Same trained epoch-277 encoder, frozen | Same trained epoch-277 encoder, frozen |
| Initial connector | Saved V1, trained through movement-language questions | Fresh seed-42 MLP, no language-alignment training |
| Initial classifier | Fresh seed-42 head | Exactly the same saved initial random head |
| Activity training | Update connector and classifier | Update connector and classifier |
| Activity labels | Same 565 Training scenes | Same 565 Training scenes |
| Evaluation | Same 184 Validation scenes | Same 184 Validation scenes |

The comparison does **not** remove movement pretraining. It asks whether the
additional movement-to-language alignment provides a useful starting point for
the activity task. Activity labels never appear inside Qwen's prompt; they are
separate loss targets. The ten separately named player tokens and fixed instruction
are the same in both branches. Ball information remains in movement context,
without an explicit ball language token, matching the earlier diagnostic.

The aligned task-training result already exists: 68.47% Validation balanced
accuracy. It is preserved and not rerun. The new branch fills the missing control.
Its result must not be compared with the old **frozen random connector** as if that
were the same experiment: this fresh connector is actually trained on activities.

## What is held fixed

Eight epochs, 568 optimizer updates, batch size8/microbatch size2, seed 42 batch
order, connector learning rate1e-5, head learning rate.001, head L2.01 and separate
gradient clipping1. The same 565 Training scenes appear in every epoch. The
encoder and Qwen remain in evaluation mode with fixed weights. No Validation
metrics are used during updates, stopping or checkpoint selection. The declared
result is the final eighth epoch, not the best observed Validation epoch.

**Preprocessing must use the same rule, not borrowed V1-specific values.**
For each branch, calculate the mean and population standard deviation of its
initial Qwen features using Training only, with constant dimensions handled safely.
Hold those values fixed during activity training and evaluation. The fresh
connector produces different initial features, so reusing V1's numeric mean/std
could unfairly distort it. No Validation features or activity labels fit scaling.

The fresh connector's first batch is checked against the earlier cached seed-42
random-connector features. Its initial classifier weights are replayed exactly
from the aligned diagnostic's saved random initialization. Original trained V1
connector weights are not used to initialize this new connector.

## What a result would mean

- If the aligned start performs better, that supports an advantage from prior
  alignment under this activity-training budget.
- If the scores are similar, this run would not demonstrate an alignment benefit.
- If the task-only branch performs better, the current alignment may be an
  unhelpful starting point under these conditions. That would not show that every
  alignment objective or longer activity-training schedule must behave the same.

This is one initialization/schedule on repeatedly used development games, not a
multi-seed significance study. The aligned branch also had earlier alignment
compute; the matched budget here is the subsequent **activity-training** budget.
Neither eight-epoch branch is assumed to have reached its final attainable score.
Keep classification and direct generated activity answers as separate outcomes.

## Scope of the research conclusion

Both branches use all 565 selected Training activity labels. This does not yet
answer whether alignment helps when only a small fraction of activity labels is
available. Any future reduced-label comparison must restart from the original
movement-language V1 checkpoint and a fresh connector, rather than from a copy
already task-trained on all 565 labels. Earlier supervision and development
choices must remain disclosed.

This comparison measures classification usefulness. It does not test whether
alignment helps Qwen generate activity names directly or explain movements.
An activity classifier can learn a useful decision boundary without demonstrating
those language abilities.

## Code, saved results and notebook

Config: `configs/activity_no_alignment.json`, reusing the frozen settings in
`configs/activity_task_diagnostic.json`.
Explicit execution: `.venv/bin/python -m src.training.activity_no_alignment --run`.
Verification/comparison: `.venv/bin/python -m src.evaluation.activity_alignment_comparison`.
The latter reconstructs metrics from saved features without training or inference.

Reports: `outputs/classification/activity-no-alignment-2026-10-25/`.
Local initial/final weights and features: the matching ignored
`outputs/checkpoints/classification/` directory. `initial.pt` proves the random
starting state; `final.pt` stores learned connector/head, preprocessing, labels,
features, selections and all batch orders. Original V1 and previous diagnostic
artifacts are preserved. No new Testing evaluation, model download or V2
language-alignment run is included. Notebook section 36 will read saved results only.

## Completed result: initial benefit from alignment under this budget

The task-only run completed all eight epochs / 568 updates using all 565 selected
Training scenes, then evaluated the 184 Validation scenes once. Runtime including
feature extraction/final evaluation was 541.2 seconds. Original V1, its task-adapted
comparison and the original classification artifacts are unchanged.

| Starting point before activity training | Training balanced accuracy | Validation balanced accuracy | Validation macro F1 | Pick recall | Handoff recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 movement-language alignment | 97.7% | 68.5% | 69.1% | 85.9% | 51.0% |
| Fresh connector, no alignment | 80.0% | 59.0% | 59.4% | 95.6% | 22.4% |

The aligned start is **9.47 percentage points higher in Validation balanced
accuracy**. Its confusion matrix is `[[116,19],[24,25]]`; the task-only matrix is
`[[129,6],[38,11]]`. Rows are actual picks/handoffs, columns predicted picks/handoffs.
Alignment recognizes 25/49 handoffs versus 11/49 without it, while recognizing fewer
picks (116/135 versus 129/135). Balanced accuracy gives both classes equal weight.

Ordinary accuracy is almost identical: 76.6% aligned versus 76.1% task-only, a difference
of one correct scene. Paired outcomes: 122 both correct, 25 both wrong, 19 correct only
with alignment and 18 correct only without it. We must not describe the balanced
accuracy gain as a large ordinary-accuracy improvement.

A threshold-free check also favors the aligned start, but more modestly: handoff
ROC AUC is 0.708 aligned versus 0.680 task-only. AUC measures how often a handoff is
ranked above a pick, regardless of the final decision threshold; 0.5 is random
ranking and 1.0 perfect ranking. These values are derived from saved logits, with
no new inference, fitting or threshold selection. They are not significance tests.

### Does the advantage appear in both Validation games?

| Validation game | With alignment balanced accuracy | Without alignment balanced accuracy |
| --- | ---: | ---: |
| 179612 | 72.1% | 65.1% |
| 184439 | 62.0% | 51.0% |

Both games favor the aligned start in this run. There are still only two games,
and they have been used for development before. No confidence/significance or
broad generalization claim follows from these two numbers.

### What this supports for our research

**Prior movement-language alignment provided a useful starting point for balanced
activity recognition under this fixed eight-epoch/full-label protocol.** This is
more informative about alignment's downstream usefulness than a direction-QA score.
It is the first task-trained comparison with the alignment stage actually removed.

It does not establish that alignment has a better final attainable score. The
unaligned branch fits Training less well (80.0% balanced accuracy versus 97.7%),
so alignment may help optimization/learning speed within this budget. The curves
and final states do not establish convergence. Another seed or longer fixed
activity schedule could change the gap. Each branch used its own initial Training
normalization numbers under the same rule, which is part of this comparison.

There are two separate research claims:

1. **Does alignment help this LLM-based classifier compared with skipping it?**
   This run gives initial positive evidence at the declared activity budget.
2. **Does the complete language route beat simpler movement/geometry classifiers?**
   Still not demonstrated: aligned 68.5% remains below movement+ball 70.3% and
   geometry 78.8% on the same Validation scenes. These references use their original
   fixed fitting procedure, not the matched eight-epoch Adam comparison.

Direct generated activity answers and reduced-label usefulness remain separate,
untested outcomes. A classifier improvement is not proof of broad language
understanding. Neither branch is promoted to replace V1 automatically. No further
training, seed sweep, Testing evaluation or model download is queued.

### Verification and saved artifacts

`comparison.json` records exact fresh-connector recreation, identical starting
classifier weights, matching numeric activity settings, both Training-fitted
normalization rules, replay of all eight batch permutations and usage of all 565
Training scenes each epoch. Four saved branch/partition metric reconstructions,
per-game metrics and paired outcomes matched without new fitting or LLM inference.
The initial seed 42 Qwen features also matched cached features exactly (max delta 0).
Source/config/checkpoint hashes are recorded and original artifacts remain intact.

Initial/final connector and classifier states plus features/preprocessing are
saved locally as `initial.pt` / `final.pt` under the ignored checkpoint directory.
Reports, histories and the verified comparison are under the report folder.
Notebook section 36 shows the completed result and this explanation read-only.

Final checks:46tests passed, saved-artifact comparison verification passed, notebook
static/fullHTML execution passed, and whitespace checks passed. Notebook server
refreshed at localhost:2722. GPU training process exited; no further run queued.
