# Local language-model setup

Setup authorized on 22 October 2026. We use **Qwen/Qwen3-0.6B**, pinned to
repository revision `c1899de289a04d12100db370d81485cdf75e47ca`. This small model
is our first integration candidate, not a selected final research backbone.
See the saved GPU check in `outputs/llm/setup_verification.json` and movement
notebook section21. This original setup check did not train models. Subsequent
projector pilots are in sections22–23; section24 shows the direct fact-readout
diagnostic. Section25 now records the focused one-player alignment result; see
ALIGNMENT_SINGLE_OBJECT.md for that stage; ALIGNMENT_XY.md and section26 record
the later joint x/y step. ALIGNMENT_V1.md and section27 document the subsequent
three-task candidate and its weak relationship result.

## What is installed and where?

Existing Python 3.11 and PyTorch 2.14.1 remain in `.venv`. Added and pinned:

- `transformers==4.57.6`: loads the model/tokenizer and exposes its PyTorch interfaces.
- `huggingface_hub==0.36.2`: downloads and caches the chosen public revision.
- `safetensors==0.8.0`: reads model weights; tokenizer and HTTP dependencies are
  captured in `requirements.lock.txt` as well. `accelerate` is not needed for this
  explicit single-device load. No serving process or external chat API is used.

The official model files are under ignored `outputs/checkpoints/llm/`. Configuration
and the small verification report can be versioned in Git; the approximately
1.2-GB download is not committed. The model card specifies Apache-2.0 licensing.
No Hugging Face account/token was used for the public download, and custom remote
Python code is disabled. `configs/language_model.json` records the exact revision,
relative local snapshot, precision, attention setting and projector dimensions.

Loading uses `local_files_only=True`. Opening the notebook cannot download a model
silently. If the local cache is absent, explicit restoration is:

```bash
.venv/bin/python -m src.evaluation.language_setup --download-only
```

It fetches the already-pinned revision, not a moving latest model. An ordinary
verification run needs no network:

```bash
.venv/bin/python -m src.evaluation.language_setup --device mps
```

## What does access to the embedding space mean?

A **tokenizer** turns text into token IDs. The LLM's input embedding table converts
each ID into a vector. This model expects **1,024 values per input vector**.
We can obtain ordinary text vectors using:

```python
text_vectors = model.get_input_embeddings()(token_ids)
```

We can also pass a prepared vector sequence directly:

```python
outputs = model(inputs_embeds=combined_vectors,
                attention_mask=mask, labels=answer_labels, use_cache=False)
```

That interface lets us insert movement vectors alongside text. It does not mean
arbitrary vectors are already meaningful to the model. Only a subsequent alignment
experiment can teach the connection.

The eleven separate movement vectors have shape `[batch,11,96]`. Our proposed
shared **projector** is `Linear(96,512) → GELU → Linear(512,1024)`, containing
574,976 parameters. A linear layer learns a weighted combination; GELU is a smooth
nonlinear operation. The same mapping acts on each object. It produces
`[batch,11,1024]` without team pooling. Text markers A1–A5, D1–D5 and Ball bind
the vectors to anonymous within-window object names. Markers add text tokens;
there are eleven movement vectors, not only eleven total prompt positions.

The projector used in setup is **random and disposable**. We calculated its
gradients but did not create an optimizer or update/save its weights. It is not
a trained translator. The existing epoch-277 movement encoder stays unchanged.

## What did we check?

1. **Text generation through input embeddings.** The model receives the official
   chat format with thinking disabled and produces short text. Greedy decoding
   is explicit (`do_sample=False`, `use_model_defaults=False`); otherwise the
   installed Transformers version can substitute model sampling defaults.
2. **Token IDs versus direct vectors.** We compare model logits from ordinary
   IDs with logits from their embedding-table vectors. The saved report gives
   the maximum difference. This checks that our direct-input route preserves
   the normal text route before introducing movement.
3. **One real eleven-object input.** We reuse Training history `114086:614:h10`,
   using observed x/y only. The frozen movement encoder runs on CPU, then its
   context features and the disposable projector feed the LLM on MPS.
4. **Answer-only supervision.** We assemble explicit named object vectors,
   the question and the coordinate-derived answer. Labels for the prefix are
   `-100`, which excludes them from the language loss; answer tokens and the
   end-of-answer token are supervised. Causal language modeling uses preceding
   answer tokens during this check, not future answer tokens. The first answer
   token is predicted from the scene/question prefix.
5. **Gradient flow with frozen backbones.** One forward/backward pass confirms
   finite, nonzero gradients in all projector parameters and all eleven projected
   vectors. Both backbones have `requires_grad=False` and no parameter gradients.
   LLM parameter versions, projector values and the movement artifact are checked
   for changes. There are **zero optimizer updates**.

**Frozen weights do not remove the need to backpropagate through the LLM.** Its
forward pass during connector learning must remain outside `no_grad()` and
`inference_mode()`, even while the LLM itself stays in evaluation mode. Otherwise
the projector cannot receive gradients. Ordinary text preview instead uses
`no_grad()` because no connector is being trained or checked there.

## Hardware and limits

The actual setup check uses the Apple M4 Pro GPU (`mps:0`), **float32** weights
and eager attention. These conservative initial settings prioritize a clear
correctness check over speed. They are not final precision or batch-size choices.
Sandboxed processes can report MPS unavailable; the host check succeeded outside
that restriction. The loader raises an explanation rather than silently starting
a large CPU run. CPU remains an explicit option for troubleshooting.

The report records load/generation/forward-backward timings and end-of-check MPS
allocated/driver memory. That is not a measured peak or proof that a large batch,
longer target, larger model or full alignment training will fit. Frozen LLM weights
still require memory for the computations that carry gradients back to the projector.

The base model's response quality is also limited: in our setup it answered
`What is 2 + 2? Answer with only the number.` with `2`, while spelled-out
`What is two plus two?` produced `Two plus two is four.` CPU/GPU and token/vector
diagnostics agreed on the numeric-prompt failure. Other short responses worked.
We retain this failure in the report. The tiny model is suitable for checking
the pipeline; this does not establish reliable numerical reasoning or select
it as the final research model. Basic substring checks are not a quality benchmark.

In a follow-up requested by the user, the same model/revision, MPS device and
greedy decoding settings produced:

| Exact prompt | Actual response |
|---|---|
| What is 2 + 2? Answer with only the number. | `2` |
| What is 2 + 2? Answer only with the sum of the numbers. | `The sum of 2 + 2 is 4.` |

The second wording gets the arithmetic right but does not obey the requested
answer-only format. The original question was also valid. This is observed
wording sensitivity, not evidence that the GPU/embedding interface was faulty
or that changing wording guarantees reliability. The follow-up is recorded in
`outputs/llm/prompt_wording_check.json`; the original setup report is preserved.

## What the notebook does

Section 21 reads the saved verification report and explanations without loading
the LLM. An explicit **Run text-only LLM preview** button loads the cached model
for the entered question. The device selector defaults to MPS; CPU must be chosen
explicitly if needed. Loading/generation use memory and time but make no updates.
The preview does not see any basketball coordinates or movement embeddings and
must not be interpreted as an aligned movement interpreter.

Each preview is one standalone question with its fixed system instruction;
previous questions and answers are not passed back as conversation history.
To access it, open `http://localhost:2722/`, go to section 21, enter a question,
select Apple GPU (MPS), and click the preview button.

**The LLM is not a continuously running background service.** Weights remain on
disk. The gated cell loads the cached weights for a request, then deletes its
model reference, runs Python garbage collection and clears unused MPS allocator
cache. This requests memory release; it is not a guarantee that every byte of
framework/driver memory immediately disappears from Activity Monitor. The marimo
server and notebook kernel can remain running independently. Closing a browser
tab does not necessarily stop those processes. Stop the server terminal with
Control+C when finished. No login item or automatic boot service was configured.

Section 20 still generates calculated movement-text examples. Section 21 confirms
the separate language backbone and the proposed gradient interface. A balanced
QA collection, reviewed text rules, trained alignment connector and downstream
language-informed evaluation remain future work requiring explicit authorization.

Code: `src/models/language.py` contains loading, projection and prompt assembly;
`src/evaluation/language_setup.py` performs the manual readiness checks. A tiny
random CPU Qwen model in `tests/test_language_interface.py` checks object binding,
label masking and gradients without downloading or changing research weights.

Official references: [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B),
[Transformers Qwen3 interface](https://huggingface.co/docs/transformers/model_doc/qwen3).


## Worked training-record explanation (24 October 2026)

Notebook section20 view I now walks through concise individual and relationship
targets from the observed coordinates, a complete eleven-object prefix, actual
local-tokenizer token IDs and labels, teacher forcing, causal shifting and an
annotated training-step sketch. It does not load LLM weights or execute the
training code. Candidate wording tolerances are marked as illustrative and
uncalibrated. The three draft records share one scene; they are not a generated
alignment dataset or finalized method. See the notebook before deciding corpus
rules and authorizing alignment training.


## Quick alignment pilot — 24 October 2026

Notebook section22 now displays a completed three-epoch projector-only pilot.
Read ALIGNMENT_PILOT.md for data, code, saved weights and interpretation. Training
and Validation losses fell, but swapped-scene controls and incorrect generation
mean meaningful movement-to-language translation is not yet demonstrated. The
LLM/encoder remained frozen; only the projector trained. Opening the notebook
reads saved results and never trains. Earlier setup-only statements above refer
to the pre-pilot stage. No full alignment or further training is queued.


## Larger balanced alignment pilot — 24 October 2026

Notebook23 reads the completed eight-epoch,288-Training/96-Validation factual
alignment diagnostic. See ALIGNMENT_BALANCED.md. Only the projector trained;
frozen encoder/Qwen unchanged. Training option accuracy73.96%,Validation34.38%
versus33.33% constant baseline,contrasting inputs30.21%. Loss fell but held-out
factual translation was not demonstrated. Full scores,all96 generated answers,
controls,curve and source provenance are saved. This is a diagnostic checkpoint,
not a ready translator. No further training is running or queued. Notebook open
never trains; the gated text preview in21 still uses text only,not this connector.


## Direct fact-readout diagnostic — 24 October2026

Section24 explains the completed diagnostic on the same288/96 alignment histories.
Context linear decoder59.4% Validation versus33.3% constant baseline and34.4%
projector/Qwen. Contrasting scenes14.6%;shuffled-answer linear26.0%. Some movement
facts are accessible with explicit object binding;the full LLM interface still
needs investigation. This does not prove a sole cause or broad semantic ability.
Read ALIGNMENT_DIAGNOSTIC.md. No Qwen loading or encoder/LLM updates;readout fitting
is a separate explicit CLI action. Notebook displays saved results only. No new
alignment training queued.


## Focused single-player alignment — 24 October 2026

Notebook25 shows the completed six-epoch run on600 Training/150 Validation
histories,one selected player context vector and net-x question per example.
Qwen option/generated accuracy improved33.3%→62.0%;contrasting vectors21.3%
option accuracy,zero33.3%;direct linear readout72.7%. This supports a restricted
input-dependent movement-to-word mapping,not complete translation or tactics.
Read ALIGNMENT_SINGLE_OBJECT.md. Finalepoch6 projector saved locally;encoder and
LLM stayed frozen. No Testing use or queued training. Notebook reads saved
results;section21 text preview still does not load this connector.


## Joint x/y alignment — 24 October 2026

Notebook26 shows the completed incremental run: shared projector warm-started
from x-only weights, four fixed joint epochs, exact x replay and new y data.
Validation x62.0%→65.3%, y34.0%→57.3%; contrasts14.7%/23.3%,zero33.3%.
Generated accuracy matches these overall per-axis scores;all words permitted.
Aggregate x improved,but17previouscorrect answers regressed and22errors improved.
Read ALIGNMENT_XY.md for precise results and limitations. This is restricted
individual direction mapping,not relationships or tactics. Oldx andnewjoint
checkpoints both preserved locally. Notebookonlyreads reports;no auto-training,
Testing use or queued continuation.


## Alignment-v1 candidate — 25 October 2026

Notebook27 displays the completed first three-task candidate. Generated Validation
x64.7%,y70.0%,separation42.0% (option42.7%). X declinedonecase,yimproved;
relationshipstillweakversus directMLP54.7%. All finalwordsarepermitted;errorsare
factualclasses. Read ALIGNMENT_V1.md. Projector-onlyconnector.pt and manifest
exported with matchingencoder/Qwen dependencies,sourcehashes andlimitations.
This is an evaluatedcandidate,not validated completedalignment or a tacticmodel.
Notebookreads results only;no training or LLM service starts onopen. No Testing,
queued continuation or downstreamclassifier.
