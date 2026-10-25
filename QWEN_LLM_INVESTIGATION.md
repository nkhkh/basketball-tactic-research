# Small-Qwen-only investigation — 25 October 2026

**Completed finding:** the small checkpoint has a promising configuration for this
limited text task. Matched non-thinking scored47/150,thinking512 scored75/150, and
extending unfinished original answers to2048 gave114/150. A/B/C answers with
thinking2048 scored22/24 on screening and28/30 on fresh Training confirmation.
This supports addressing the operating interface before assuming a larger model
is necessary. It does not establish successful movement-embedding alignment.

The user authorized completing this investigation autonomously. Its scope is the
existing frozen Qwen3-0.6B model and its text interface. No larger model is downloaded
or evaluated; the earlier larger-model download remains stopped. No movement
encoder, connector, classifier, optimizer, Validation or Testing evaluation is used.

The question is whether failures exist in the language reader before movement
embeddings enter the system. Finding such failures does not prove that the movement
embeddings or connector are sufficient, nor identify model size as the cause.

## What was tested

1. **Matched decoding:** reuse the exact original-question strings for150 Training
   histories and three separate illustrations. Run non-thinking with the same
   temperature0.6,top-p0.95,top-k20,max512tokens,batch4 and seed rule as the previous
   thinking run. The thinking template is the changed setting. This comparison
   improves on the earlier check that changed sampling parameters as well.
2. **Task decomposition:** ten predefined task families,24 trials each. Copy the
   requested answer word; copy a number; compare numbers; identify increase/decrease;
   interpret relationship vocabulary; apply a supplied signed change; answer the
   original relationship question; use shorter wording; use neutral A/B/C labels;
   or add three demonstrations. Use fixed selected Training cases. Numeric comparison
   and increase/decrease have12 cases per answer; relationship tasks have8 per class.
3. **Thinking on failed task families:** repeat families with non-thinking accuracy
   below90% using512tokens, keeping sampling settings and batch seeds fixed. Copying
   answer words passed and is not repeated. The90% threshold is an operational
   screening rule, not a validated reliability standard.
4. **Output-budget replay:** rerun original batches containing the47 previously
   capped Training cases with2048tokens. Keep original texts/order/seeds. Check the
   hash of the first512 generated tokens against the earlier completion hash. Analyze
   the47 capped cases separately from other batch members replayed for consistency.
5. **System instructions and answer order:** additional CPU controls change the
   system message to neutral instructions or remove it. Separate cyclic answer-order
   trials inspect response sensitivity. System comparisons share seeds/batches;
   answer-order groups use different seed offsets, so their differences are descriptive
   rather than a clean paired estimate of answer-order causality.
6. **Loading, precision and backend:** verify cached weight integrity, all stored
   tensors against loaded state, missing/unexpected keys and input/output weight tying.
   Compare CPUFP32/eager,CPUFP32/SDPA and nativeBF16/SDPA on54 prompts.

These are development/synthetic diagnostics, not an independent benchmark. Some
word-only controls repeat just three exact prompt strings across24 sampled trials.
Counts of asks must not be presented as counts of independent semantic examples.
Other families use24 distinct numeric prompts. The larger-budget cases are selected
because they were previously capped, not representative of all histories.

## How answers are scored

A **token** is a piece of generated text, not a tracking frame. Thinking mode can
consume hundreds of tokens before its final answer. Only the text after the official
closing thinking marker is scored. No answer is inferred from intermediate text;
intermediate reasoning text/tokens are not saved. Missing finals count as unsuccessful
task completion and are reported separately from incorrect completed answers.

Word scoring normalizes capitalization, whitespace and a final period, then checks
the requested category. Number-copy scoring compares numeric values using Decimal,
so equivalent spellings such as20.170000 and20.17 agree. Rounding to a different
numeric value fails the primary exact-value check; a post-hoc0.005ft tolerance check
separately identifies harmless rounding. Long explanatory answers can fail the
requested format without being semantically wrong; those require separate inspection.
In particular, removing the system instruction changes output-format compliance.

## Completed implementation and non-thinking checks

- The cached model-weight SHA256 matches its original setup receipt and its
  SHA256-addressed Hugging Face cache filename. All311 stored tensors exactly match
  the loaded FP32 state after dtype conversion. No missing, unexpected or mismatched
  keys were reported. Input/output embedding weights are correctly tied; the two
  checkpoint copies are identical. This rules out these specific loading/corruption
  explanations, not every conceivable software issue.
- Original relationship questions score8/24 for each tested CPU precision/backend:
  FP32/eager,FP32/SDPA,BF16/SDPA. Relationship-vocabulary controls also score8/24 in
  each. Changing these implementation choices did not fix the checked failures.
- With the domain system instruction, numerical comparison says yes24/24 times
  (12/24correct). Increase/decrease says increase24/24 times (12/24correct). These
  balanced controls reveal an answer preference rather than reliable discrimination.
- Word copying succeeds24/24. This does not establish semantic understanding, but
  demonstrates that all three required answer words can be emitted.
- Non-thinking original, shorter, supplied-change, A/B/C and three-demonstration
  relationship variants each score8/24 on their screening subset. No such variant
  passes the declared confirmation gate, so no variant is promoted based on those
  scores. Failed shorter/A/B/C variants do not prove every possible prompt fails.
- Replacing the system instruction with a neutral one does not resolve original
  relationship failures (8/24); removing it also scores8/24. Vocabulary controls
  remain weak. No-system strict-word scores partly penalize added prose, so they
  must not be treated as pure measures of semantic correctness.
- Six single general-language checks are illustrative, not a benchmark. Some
  ordinary requests succeed (e.g. Paris, copying farther), while tested non-thinking
  arithmetic prompts can copy an input number instead of computing the answer.

## Why this is relevant to alignment

Our non-thinking connector must communicate through a frozen reader that is not
reliably applying the explicit text task. This is an observed component-level issue
that exists without the encoder/MLP. It prevents attributing all42% relationship
Validation errors to the connector. It does not prove the connector is correct,
the encoder conserves every required relationship, or that language alignment is
impossible. The selected text diagnostics and embedding Validation score use
different inputs and samples; do not compare them as a fair performance ranking.

Thinking may expose useful capabilities while adding latency and completion-budget
constraints. Even perfect recovery of all47 earlier capped cases would leave the
28 earlier incorrect completed answers unchanged under an identical-prefix replay:
the maximum combined score would be122/150=81.3%. Extra output budget alone therefore
cannot make that particular sampled run meet our90% screening threshold. This is
not a fundamental model ceiling, since another prompt/draw/protocol can differ.

Before moving any alignment training to thinking mode, its prompt boundary and
answer-only supervision would need deliberate adaptation. The existing connector
was trained with an immediate answer under non-thinking mode; turning on thinking
is not automatically an equivalent training procedure. No such adaptation occurs
in this investigation. No larger-model superiority claim is supported, since none
has been evaluated.

## Code and records

- `src/evaluation/qwen_llm_investigation.py`: matched decoding, skills, thinking,
  capped-case replay and conditional confirmation logic; inference only.
- `src/evaluation/qwen_instruction_controls.py`: CPU system/order/general controls.
- `src/evaluation/qwen_precision_controls.py`: loading/precision/backend controls.
- `src/evaluation/qwen_llm_report.py`: report assembly from saved outputs; no inference.
- `outputs/alignment/qwen-llm-investigation-2026-10-25/`: protocol, answers, completed
  reports and provenance. No model weights are copied into this report folder.
- Notebook **section31** presents the saved findings and all final answers. It does
  not start a model, run another experiment or train anything on open.

## Completed elementary-skill screen

| Task | Non-thinking correct /24 | Thinking correct /24 | Thinking unfinished at512tokens |
|---|---:|---:|---:|
| Copy requested answer word | 24 | Not repeated after pass | — |
| Copy requested number exactly | 20 | 21 | 2 |
| Compare ending versus starting number | 12 | 21 | 0 |
| Identify increase versus decrease | 12 | 23 | 1 |
| Interpret relationship vocabulary | 8 | 21 | 0 |
| Apply supplied signed change and rule | 8 | 15 | 2 |
| Original relationship question | 8 | 12 | 6 |
| Shorter rule-based wording | 8 | 4 | 20 |
| Neutral A/B/C labels | 8 | 7 | 17 |
| Original question plus three examples | 8 | 16 | 3 |

The A/B/C and shorter variants have low total success largely because they do not
finish. All seven completed A/B/C answers are correct; all four completed shorter
answers are correct. These selected-subset observations do not establish reliability,
but motivate a post-hoc2048-token check of the A/B/C variant. This is a single selected
follow-up, not an open-ended prompt search. Its protocol is saved separately; only
if it passes its screen is it checked on30 fresh Training histories selected by
fixed hash, excluding all earlier150 explicit-text histories. No other pipeline
stage or larger model is involved.

Number-copy errors need care: the non-thinking outputs include correctly rounded
versions of the supplied numbers. The exact-value score should not be mistaken for
proof of inability to read the evidence. The separate tolerance audit reports this.

The matched150-case mode comparison gives47/150 non-thinking versus75/150 thinking,
with the same sampling parameters,512-token allowance, texts, batch/order and seed
rule. This supports an effect of the thinking switch in this fixed protocol. One
sampled run is not a population effect estimate or a guarantee across seeds.

Examples below are the first stored completed error in each selected thinking task,
chosen by a fixed first-error rule; they are illustrations, not independent new tests:

- Start5.984970,end1.887158; “Is the ending distance greater?” → **yes**, expected no.
- “The distance between two players increased” → **closer**, expected farther.
- Given end-minus-start change−4.097812ft and the explicit rule → **farther**, expected closer.
- Original relationship question for5.984970→1.887158ft → **unchanged**, expected closer.

Several illustrated errors concern the same history. They demonstrate completed
factual/class errors, not merely rejected paraphrases. Other format failures remain
separately recorded and should not be conflated with wrong factual categories.

## Final output-budget result

All47 previously capped cases were replayed with2048tokens. Their first512-token
hashes match the original run in every case, so this is an exact-prefix extension
of those sampled outputs rather than a new lucky draw. Results:39correct final
answers,7incorrect final answers and1still unfinished. All47 had been empty/incorrect
at512, so there is no double counting of old correct answers.

Retaining the earlier103 completed answers and extending only the47 capped cases
gives **114/150correct=76.0%**, with149/150 reaching a final answer. This is an adaptive
512→2048 budget result, not a uniform2048-token reevaluation of all150. By class:
closer36/50,farther37/50,unchanged41/50. It is a **text-only Training sanity score**,
not a new score for the saved movement-to-language connector. Original movement
and alignment scores remain unchanged.

This confirms that the512-token output budget concealed many correct answers.
It also confirms that output budget alone does not eliminate the original task's
errors. These budgets are experiment choices, not the model's maximum context.

## A promising small-model interface, with fresh confirmation

The post-hoc A/B/C follow-up uses the same distance thresholds:
**A=closer, B=farther, C=unchanged**. These are answer labels, not player slots.
Thinking remains enabled, with temperature0.6,top-p0.95,top-k20 and up to2048tokens.
No demonstration answers are supplied in this format.

| A/B/C check | Correct | Final answers | Unfinished |
|---|---:|---:|---:|
| Original24-case screening set | **22/24=91.7%** | 22 | 2 |
| Fresh numerical confirmation set | **28/30=93.3%** | 30 | 0 |

All17 originally capped screening prefixes match exactly at512tokens;15 recover
correct answers and2 remain capped at2048. The seven earlier completed answers
remain correct. Thus this screen had no incorrect completed answers, but it still
had a completion-budget problem.

Because the screen met the predeclared90%overall/80%perclass heuristic, the script
automatically evaluated30 fresh Training histories,10/class, selected by a fixed
hash without looking at model outcomes. All30 are disjoint from the earlier150
explicit-text histories. Confirmation results: closer8/10,farther10/10,unchanged10/10.
Both errors were completed wrong categories (A→C and A→B), not missing answers or
rejected paraphrases. The fresh result passes the same heuristic, while retaining
the weakest-class result and its small denominator.

This is a **promising task-specific reader configuration**, not proof of broad
reliability. It was selected after inspecting development results and checked on
only30 fresh examples from the same Training games, with one sampled pass. No
Validation/Testing game or alignment/classification experiment was evaluated.
The label format also changes wording; the different format/seeds/subsets do not
provide a clean numerical estimate of an A/B/C-label-only causal effect. A pass on
these questions does not establish object binding, tactical understanding or the
ability to read learned movement tokens.

## What we can conclude, and what we cannot blame

**The initial non-thinking setup is unreliable for this relationship question.**
Thinking and output budget are confirmed operating factors in matched/replayed
checks. A controlled label format with a larger thinking allowance also performs
well on the limited fresh numerical check. The smaller checkpoint therefore has
useful capability for this task under an appropriate interface; its early failure
does not establish that a larger model is required.

We found no explanation in accidental weight/tokenizer changes, partial weight
loading, the checked precision/backend alternatives, or a simple system-message
replacement. That narrows the practical diagnosis but does not prove every software
path correct or identify an internal neural mechanism.

We **cannot allocate the saved connector's42% Validation errors** between encoder,
projector and LLM using these text-only scores. No trained connector was reevaluated
in thinking mode, and raw numerical text is privileged evidence unavailable as a
hint in embedding alignment. The new93.3% is not a replacement for its42% result.

Recommended next research decision: preserve the existing small-model baseline
and use the successful text configuration as a positive control when designing
the next alignment experiment. Do not replace/retrain the movement encoder because
of these reader checks. A larger model remains an optional controlled comparison,
especially for speed/short-answer quality, rather than a proven requirement. Its
download remains stopped.

Integrating thinking/A/B/C into alignment would require a new declared prompt,
answer-boundary and supervision design. This investigation does not choose letters
as the final language representation, train a connector or change existing defaults.
There is sufficient LLM-side evidence to end this investigation without proceeding
to later encoder/projector diagnostics under the current request.

## Completion and provenance

The main GPU investigation took2350.3seconds; the A/B/C screen plus confirmation
took801.0seconds. CPU instruction and precision controls ran separately. These
produced1253 generated responses across repeated/controlled questions, not1253
independent movements. Both GPU processes and CPU controls exited; weights remained
frozen, with no optimizer or new checkpoint saved.

`analysis.json` assembles the evidence without inference. `clean_results.json`
clarifies inherited source metadata: old baseline token IDs/normalization are named
`source_baseline_*`, while current answers/normalization refer to the new response.
Original raw reports are retained; no answers, correctness or scores are changed.
Runtime thinking overrides are recorded separately from the unchanged default
language-model config. Sources, package versions and report hashes are recorded.

Verification completed: independent coordinate calculations confirm all30 fresh
targets and their disjointness from the earlier150 histories; all1253 responses,
47original/17neutral prefix checks, frozen flags and executed source hashes agree.
Raw/clean response scores are identical. Report hashes, marimo static check,
complete HTML execution and Git whitespace check passed. Notebook server refreshed
at localhost:2722 with section31. Only the notebook server remains; inference
processes finished and no further experiment is queued.
