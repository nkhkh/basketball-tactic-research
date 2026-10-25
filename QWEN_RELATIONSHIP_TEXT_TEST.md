# Frozen Qwen relationship text check — 25 October 2026

**Result: the current Qwen3-0.6B setup struggles even when explicit endpoint
distances are supplied as ordinary text.** We should not assume all relationship
errors come from the learned connector. This check does not identify every cause
of the alignment errors, establish a performance ceiling, or test another model.

## What was tested

Pinned Qwen/Qwen3-0.6B, revision
`c1899de289a04d12100db370d81485cdf75e47ca`, frozen float32/eager, deterministic
greedy generation with thinking disabled, matching the alignment setting.
No movement encoder or projector was loaded. There was no training, optimizer,
gradient computation, download or Validation/Testing evaluation. Processes exited
after inference; the LLM is not kept resident by the notebook.

Selected the first two stored **Training** histories per pair/answer without using
model scores: 25 attacker–defender pairs × 3 answers × 2 = 150 histories, 50 per
class, from the existing six Training games. Selection JSON also contains Validation
data, but no Validation record was selected/evaluated. Endpoint distances printed
to six decimals; independently verified that rounding preserves every target.

Three conditions were declared before inference and use the SAME 150 histories:

1. Starting and ending distances as text, followed by the **exact original question**.
2. Same evidence, with simpler question wording and unchanged thresholds/answer words.
3. Original question plus explicit **end minus start distance**, eliminating subtraction.

There are 450 answers about 150 histories, not 450 independent samples. Three
illustrative cases (increasing, decreasing, unchanged) are separate from accuracy.
The primary run generated 459 answers in 30.3 seconds including local model load.
Batch size eight, max eight new tokens, official chat template, no sampling, no
inherited generation defaults. All inputs are ordinary text passed through Qwen's
own embedding table, with no learned movement tokens. The system instruction keeps
the requested-word restriction and local-slot description; it omits the original
sentence about continuous vectors because none are present.

## Measured results

| Condition | Correct /150 | Accuracy | Output pattern |
|---|---:|---:|---|
| Original question + distances | 50 | **33.3%** | 149 unchanged, 1 closer |
| Simpler wording + distances | 49 | **32.7%** | 149 closer, 1 decrease |
| Original question + distances + calculated change | 50 | **33.3%** | 150 unchanged |

The balanced constant-answer baseline is 33.3%. Original wording gets 0/50 closer,
0/50 farther and 50/50 unchanged. The simpler wording gets 49/50 closer, 0/50 farther,
0/50 unchanged under strict allowed-word scoring. Its one output `decrease` occurs
on a closer case; accepting it as a semantic paraphrase would change that score to
50/150 (33.3%), not rescue the result. Outputs ended with EOS, so insufficient
generation length did not truncate the primary responses.

For the user's illustrative **20.17 → 27.04 ft**, the correct answer is farther.
Original wording produces **unchanged**, simpler wording **closer**, and original
wording with supplied +6.87 ft change **unchanged**. Reversing the two distances
still produces unchanged under the original wording. These are separate illustrative
checks, not observations used to tune the primary selection.

## Did an execution detail cause the result?

After seeing the primary failure, ran 16 individual generations across ten prompts
as disclosed post-hoc controls. Original three illustrative prompts were repeated
using GPU ordinary token IDs, GPU embedding inputs and CPU ordinary token IDs.
All reproduced their original batched answers exactly. Raising the individual
generation allowance to 16 tokens did not alter those outputs. Therefore batching,
the embedding-input path and GPU execution do not explain these three failures.
This is a small execution check, not an exhaustive verification of all software.

Additional individual ordinary-token checks:

- “A distance changes from 20.17 … to 27.04 … increase or decrease?” → increase (correct).
- Reversing that change → increase (incorrect).
- Short closer/farther question with 20.17→27.04 → closer (incorrect).
- Same short question with integer distances 20→27 → closer (incorrect).
- Explicit “distance … increased,” then closer/farther → closer (incorrect).
- “Reply with exactly the word farther.” → farther (correct).
- Original question with two rather than six decimals → unchanged (incorrect).

These cases show it can emit farther, but does not reliably apply these meanings
under the tested instructions. They do not establish that it can never solve the
task. We did not search prompts, choose a winning prompt or evaluate thinking mode,
few-shot demonstrations, another precision or a larger checkpoint.

## Implication for our research

Our earlier 42% relationship score is not a clean measurement of the connector
alone: it combines how well the projector communicates and how Qwen interprets
the question/answer mapping. These text failures invalidate the assumption that
the frozen backbone is already a reliable reader of the explicit task. They do
not prove the connector is correct, the encoder preserves every needed fact, or
that Qwen caused every embedding error. The text check uses Training examples and
privileged numerical evidence, whereas 42% is a Validation embedding score; do
not treat their difference as an improvement or a fair model comparison.

Recommendation: **verify a reliable text-only task interface before spending more
time on connector training**. A bounded comparison could test thinking mode on
the current checkpoint or one larger local model, starting on a small Training
sanity set, then freezing the protocol before evaluating a broader set. Preserve
this negative result. Success on text would be a prerequisite check for that
interface, not proof of alignment or better tactical classification. No further
model download, experiment or connector training is started here.

## Code, notebook and provenance

`src/evaluation/qwen_relationship_text.py` performs the predeclared 150-history check.
`src/evaluation/qwen_relationship_text_controls.py` runs the post-hoc execution controls.
Reports with every exact prompt, output and token ID are under
`outputs/alignment/qwen-relationship-text-2026-10-25/` (`results.json`,
`execution_controls.json`). Notebook **section 29** displays the saved reports only.
Frozen parameter versions and absent parameter gradients were checked in both runs;
source selection SHA remained unchanged. No weights/checkpoints were saved or altered.
