# Saved connector with the improved Qwen interface

25 October 2026. User authorized an inference-only comparison before any new MLP
training. The broader training draft is not executed by this test.

## What stays the same

The pipeline remains trajectories → frozen LSTM/Transformer encoder → saved MLP
connector → frozen Qwen3-0.6B → answer. The epoch-277 encoder, v1 connector and
Qwen weights stay unchanged. This test does not create an optimizer, train a model,
download a model, or evaluate Testing.

## What changes

The former interface asked for `closer`, `farther` or `unchanged` without thinking,
using greedy decoding. The candidate interface enables thinking, allows up to
2,048 new tokens, uses sampling (temperature .6, top_p .95, top_k 20), and asks
for A/B/C. A means closer, B farther, C approximately unchanged. These letters
are answer categories, separate from player names such as A1.

The plan included all 150 original relationship Validation examples: 50 per category,
six per attacker–defender pair across all 25 pairs, from the same two Validation
games. The historical score on precisely these examples was 63/150 = 42%.
This is a comparison of the complete interface and decoding configuration;
it cannot isolate the effect of thinking, wording, labels, sampling or budget.

## Example and calculations

For a question about A1 and D1, the frozen encoder supplies their two contextual
96-value vectors. The same saved MLP separately maps each to a 1,024-value token.
The prompt identifies which token belongs to A1 and which belongs to D1, then
asks whether their distance decreased, increased or stayed approximately constant.
There is no pooling and no retraining.

For scoring only, the program uses the stored input coordinates to calculate:

`distance(t) = sqrt((x_A(t) - x_D(t))² + (y_A(t) - y_D(t))²)`

`change = distance(last observed snapshot) - distance(first observed snapshot)`

- A / closer: change < −1 foot.
- B / farther: change > +1 foot.
- C / unchanged: |change| ≤ 0.5 feet.

The existing selection excludes the threshold gaps. The ten observed snapshots
span 1.08 seconds. These are endpoint-distance categories, not tactical labels.
Actual coordinates, calculated distances, correct letters and event labels are
never put in Qwen's prompt. They are used outside Qwen to verify and score cases.

Three actual A1–D1 examples from the saved Validation selection illustrate the
calculation (display values rounded; scoring uses full coordinate precision):

| History | Start distance (ft) | End distance (ft) | Change (ft) | Correct final answer |
| --- | ---: | ---: | ---: | --- |
| 179612:136750:h10 | 11.1743 | 6.3159 | −4.8584 | A / closer |
| 184439:46169:h10 | 3.5893 | 8.5908 | +5.0016 | B / farther |
| 179612:6280:h10 | 9.9830 | 10.4198 | +0.4368 | C / unchanged |

These are an explanation of the target calculation, not distance-text prompts
sent to Qwen. Each actual prompt receives the pair's two projected movement
vectors instead of these numbers.

Only the final response after the closing thinking marker is scored. Internal
reasoning is discarded and is not a training target. Missing final answers and
answers outside A/B/C count as wrong; a missing answer does not shrink the
denominator. The stopped run reports all 28 evaluated examples in its denominator; 122 were not evaluated.

## Implementation and evidence

Run explicitly with `.venv/bin/python -m src.evaluation.connector_interface --evaluate`.
`src/evaluation/connector_interface.py` verifies the saved source artifacts,
recomputes cached features with the frozen encoder, checks coordinate-derived
targets, loads the existing connector and local Qwen, and generates batches of
four. Batch seeds are fixed before generation. `src/models/thinking_alignment.py`
builds the two named vector positions using Qwen's chat template.

The evaluator contains no optimizer or training call. The full-run code includes connector tensor equality and Qwen parameter version
checks after inference; these end-of-run checks were not reached because the
process was terminated early. Encoder and connector disk hashes were separately
rechecked after stopping and are unchanged. Loading set both models frozen,
and all generation ran inside inference mode. No optimizer exists in the evaluator. Final answers, provenance and metrics are
saved under `outputs/alignment/connector-interface-2026-10-25/`.

## Result: stopped by user; not good enough to adopt

The user requested stopping after poor early results. The exact GPU process
terminated with SIGTERM, exit143. It is no longer running; no training is queued.

| Interface on the SAME 28 cases | Correct | Accuracy |
| --- | ---: | ---: |
| Historical original interface | 15/28 | 53.6% |
| Candidate thinking/A-B-C interface | 8/28 | 28.6% |

The candidate lost 25 percentage points on these completed cases. Seven old
errors became correct, but fourteen old correct answers became wrong. It answered
A zero times, B four times, C twenty-four times. Targets were A10/B9/C9. All28
final answers were valid letters and none hit the token cap, so unfinished answers
do not explain this result. Both Validation games contributed14histories; the
ordered partial set covers5of25pairs. The 122remaining cases were not evaluated.

**Decision:** this improved text-only interface is not good enough as a drop-in
replacement for the saved MLP. The earlier explicit-distance text result28/30
was a different experiment; it did not automatically transfer to movement vectors.
No weights or general pipeline architecture changed. This does not show that
retraining the connector for a new interface cannot help. Such training was not
run and is not queued.

This was one sampled pass, stopped after viewing poor scores, on an ordered,
previously used Validation subset. It is not a completed150-case estimate,
a statistical generalization result, or proof of tactical understanding/failure.
The historical full150baseline remains63/150=42%; the same28-case baseline above
is the appropriate direct comparison. No zero-vector or swapped-vector controls
were part of this first comparison. Intermediate reasoning was discarded.
