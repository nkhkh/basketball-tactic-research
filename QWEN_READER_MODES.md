# Thinking and conditional model-size check — 25 October 2026

## Completed small-model results

Both authorized small-model modes finished in835.8seconds. All150 Training histories
were scored; three synthetic illustrations remain separate. Frozen checks passed;
no encoder/projector, updates, Validation or Testing evaluation occurred.

| Mode | Correct /150 | Accuracy | Cases without final answers at token cap |
|---|---:|---:|---:|
| Recommended non-thinking sampling | 47 | 31.3% | 0 |
| Recommended thinking sampling | 75 | 50.0% | 47 |

Thinking correct counts: closer25/50,farther24/50,unchanged26/50. Capped cases:
12closer,14farther,21unchanged. Among103 cases producing final answers,75correct
means72.8%; this selected-subset score is NOT overall accuracy and does not predict
what the remaining cases would achieve at a longer budget. Incorrect completed
answers remain even when the model finishes. Settings change both the thinking
switch and recommended sampling parameters; this is not a controlled estimate
of the thinking switch alone. One sampled pass, not a reliability estimate.

The result supports investigating output budget and task interpretation separately.
It does not establish that model size is the cause, that another prompt solves
alignment, or that the movement embeddings are sufficient. The user has requested
an explanation/diagnostic plan before further action. No additional experiment
or larger-model download is authorized by that discussion.

**User update:** the user requested stopping the larger-model download. Its process
was terminated (exit143). No larger model was evaluated. Do not restart the download
or larger-model stage without renewed authorization. Partial cache files remain.
The small-Qwen check remains authorized. The conditional larger-stage protocol below
is historical and no longer authorizes that download.

The user authorized a cheap language-reader check: try thinking on the existing
Qwen, then one larger model if needed. This is text-only inference, not connector
training, a model migration or a tactical-classification experiment. Results are
displayed in notebook section 30; ordinary notebook opening never loads a model.

## Protocol fixed before the run

Reuse the exact **original-question text** and numerical evidence from the previous
test: 150 Training histories, all 25 attacker–defender pairs, two examples per pair
and answer, with 50 closer/50 farther/50 unchanged. Three synthetic illustrative
cases are separate from these scores. Do not introduce new selected histories,
Validation or Testing examples, future trajectories or tactical labels.

The earlier simpler wording and supplied-delta conditions are not repeated here:
the primary comparison is the original question across reader settings. These
are repeated evaluations of the same development sanity set, not an untouched
benchmark or an independent generalization result.

The [official Qwen model guidance](https://huggingface.co/Qwen/Qwen3-0.6B#best-practices)
warns against greedy decoding in thinking mode. It recommends temperature 0.6,
top-p 0.95 and top-k 20 for thinking, and 0.7/0.8/20 for non-thinking. Use these
settings, min-p zero and explicit sampling instead of inherited generation defaults.
The earlier greedy results remain preserved, rather than silently replaced.

Both modes use float32/eager attention, frozen weights, official chat templates
and ordinary text token IDs on MPS. Batch size four; seed 42000 plus batch start
index, reset for each mode. This is a single sampled pass, not a multi-seed
reliability estimate. Thinking and recommended sampling parameters change together,
so the comparison does not isolate the causal effect of the thinking switch alone.

Allow 16 output tokens without thinking and **512 with thinking**. This is a bounded
cheap check, substantially below the model card's generous general output budget.
Record incomplete/capped responses rather than treating them as a wrong geometric
category or proof of inability at longer budgets. Only final text after `</think>`
is scored; a missing final response counts as incorrect in total task success.
Do not infer the answer from intermediate reasoning. Reasoning text is neither
saved nor displayed; save final text, completion length, completion hash and status.

A declared development gate is at least 90% overall and at least 80% in every
class. This is a practical screening heuristic, not a validated reliability
standard. If neither small-model mode passes, check **one** larger candidate,
[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B). Pin its revision and save a
separate config; preserve the original 0.6B config and all connectors. Load models
sequentially to limit memory. Check larger non-thinking first; if it passes, skip
larger thinking. Otherwise test the same bounded thinking mode. No additional
model search or automatic alignment training is authorized by this run.

## Interpretation boundaries

This checks whether a reader can follow the task with privileged numerical text.
A pass does not establish that it can recover those numbers from movement tokens,
that alignment will succeed, or that language improves tactical label efficiency.
An incomplete thinking response is a budget failure, not proof of wrong reasoning.
Changing model size or thinking mode can affect latency, memory and the future
alignment protocol. In particular, an open thinking prefix cannot simply be
combined with the old immediate answer-only training target without deciding how
to handle its final-answer boundary. That adaptation is not implemented here.

Code: `src/evaluation/qwen_reader_modes.py`. Reports and recoverable final answers:
`outputs/alignment/qwen-reader-modes-2026-10-25/`. Explicit commands use `small`,
then conditionally `larger --download`. Existing run folders cannot be overwritten.
No optimizer, encoder or connector is loaded; source hashes and frozen-parameter
checks accompany each completed report. Result interpretation follows below once
the authorized checks finish.
