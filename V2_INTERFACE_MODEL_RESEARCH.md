# V2 research: interface changes versus a larger language backbone

27 October 2026. Literature/code review only. This does not change the cumulative old-interface V1 plan for 28 October. No model download, inference, alignment training or classification run was launched for this review.

## Findings relevant to this project

SensorLLM's activity classifier consumes the final input hidden state, rather than a generated reasoning trace. It reports a competitive 3B variant slightly below its 8B version, and its input markers/statistical prompts also affect performance. These results motivate testing capacity and input design; they do not establish model size as the cause of our gap. [SensorLLM, sections 3 and 5](https://arxiv.org/html/2410.10624v4)

Our `src/models/activity.py` likewise calls `model.model(...).last_hidden_state` and returns the final prefix state. It does not generate reasoning. Therefore longer reasoning generation is not automatically a feature-improvement step for the present classifier. Changing the prompt/template can change features; consuming a generated reasoning sequence would require an explicitly different readout/training procedure. The earlier failed thinking-interface result was a QA comparison, not a classification experiment.

Our own numerical-text results show that the 0.6B backbone can answer the two basic tasks with thinking (23/24 and27/30), while the tested non-thinking procedure was weak. This does not identify the only alignment/classification bottleneck, and successful text reasoning does not establish useful embedding representations.

## Recommendation for later V2

Prioritize a bounded larger-model **text screening** over committing to another thinking-only alignment curriculum. Retain consistent interfaces as a requirement in either branch.

1. First screen Qwen3-1.7B as the modest same-family capacity step. Compare exact Training-only numerical facts/questions with0.6B under a declared short-answer protocol, alongside the existing0.6B thinking reference. Follow documented decoding guidance and distinguish recommended sampling from the legacy greedy baseline. Score answer meaning, per-class accuracy, completion, latency and peak memory. Use fixed screening and separate Training confirmation, without Testing.
2. If1.7B does not provide reliable efficient answers, Qwen3-4B-Instruct-2507 is a practical second candidate. Its official card identifies it as non-thinking only. This changes post-training as well as size: it is not a pure parameter-count ablation. No claim is made that it will solve our questions until tested.
3. Select the smallest reliable and feasible reader before investing in model-specific alignment. Then compare QA and downstream activity performance using matched data, label budgets, ball access and head procedures, including before/after-LLM probes. Better text answers alone are insufficient.

If an interface change is tested for classification, compare input templates/readouts with the same fitting protocol. Do not repeat a long generation sweep and assume its QA result determines classification quality.

## The existing MLP cannot simply be transferred unchanged

The official hidden widths are1024 for Qwen3-0.6B,2048 for1.7B, and2560 for4B-Instruct-2507. The target embedding space is model-specific even beyond its width. Keep the original movement encoder, but define a new/reconfigured projector and explicit initialization policy for a larger backbone. A partial first-layer warm start could be a later control; loading the full V1 connector unchanged is not valid. The LLM can remain frozen, while gradients through it train its model-specific projector.

Check actual input-gradient memory feasibility: fitting frozen weights for inference does not establish that projector training fits. No quantization backend or training-memory promise is assumed.

## Primary sources

- [SensorLLM paper](https://arxiv.org/html/2410.10624v4)
- [Official implementation](https://github.com/cruiseresearchgroup/SensorLLM)
- [Qwen3-0.6B guidance](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Qwen3-1.7B card](https://huggingface.co/Qwen/Qwen3-1.7B)
- [Qwen3-4B-Instruct-2507 card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- [0.6B configuration](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json)
- [1.7B configuration](https://huggingface.co/Qwen/Qwen3-1.7B/raw/main/config.json)
- [4B-Instruct configuration](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/raw/main/config.json)

This is a recommendation for choosing a future V2 experiment, not authorization or an automatic queue. Tomorrow's current plan remains `V1_BALL_CONTINUATION_PLAN.md`.

## Follow-up decision

The user requested a separate V2 plan after V1 review: `V2_TRAINING_PLAN.md`. Its primary MLP is newly and independently initialized; partial learned V1-layer reuse is deferred. Model selection and training have not started.
