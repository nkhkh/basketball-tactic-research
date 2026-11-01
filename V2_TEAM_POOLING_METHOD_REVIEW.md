# NETS / SensorLLM reread and proposed team-pooling retry

**Later agreed plan:** V2_TEMPORAL_TEAM_TOMORROW_PLAN.md, prepared for29October, incorporates consecutive windows, richer descriptions and warm mixed/warm group-only/fresh group-only arms. The static/fresh-only recommendation below is historical. This review's methodological findings remain relevant.

Research and design only. Completed V2 artifacts remain the reference. No new inference, optimizer steps, download, Testing evaluation or thinking run launched by this review.

## What V2 actually classified

All 27 classifier fits solve the same two-class problem: provider `picks` versus `handoffs`. The `picks` family includes pick-and-roll/pick-and-pop; these provider-model annotations are not independently expert-verified pick-and-roll labels. There is no `other` class. These are clean event-selected windows, one per possession, rather than continuous-game detection. The three reported scopes describe the alignment curriculum/checkpoint, not three different activity tasks.

V2 uses 140 selected Training labels per subset, seeds42/7/123, and184 Validation scenes (135 picks,49 handoffs). Three checkpoints × three readouts × three label subsets =27 head fits. Frozen encoder/MLP/Qwen,8fixed epochs,144head updates each. Primary full-scope mean Validation balanced accuracy60.71%, subset SD8.03%; V1 matched58.17%. Exact unrounded difference rounds to+2.53pp. No new Testing result.

Local evidence: configs/activity_v1.json; src/data/activity.py; ACTIVITY_CLASSIFICATION_V1.md; src/evaluation/activity_v2_cumulative.py; saved classification results under outputs/classification/alignment-v2-cumulative-qwen1.7b-nonthinking-2026-10-28/.

## NETS: relevant methodological differences

NETS pools context-aware object embeddings after its interaction transformer: concatenate Ball, summed offense, summed defense. This provides within-team permutation invariance. Its pipeline uses trajectory pretraining, weak-label tuning and manual-label tuning, with pick-and-roll/handoff/other classes. Our movement encoder is a smaller NETS-style model (96width,2transformer layers), not the paper architecture (256width,8layers). Current V2 is a frozen representation/head comparison rather than reproduction of NETS's whole training pipeline. Earlier local activity adaptation experiments exist and should not be conflated with current V2.

Our encoder already returns contextual player/Ball vectors and a288-wide team-pooled representation. We have tested sums of separately projected vectors before Qwen as a direct classifier feature, and sums of Qwen player hidden states after Qwen. Neither is training Qwen to interpret pooled team inputs. Pooling after a causal, position-sensitive Qwen does not restore a guarantee of within-team permutation invariance. Pooling contextual encoder vectors before projection is also different from summing MLP outputs: MLP(sum(z)) is generally not sum(MLP(z)).

## SensorLLM: relevant methodological differences

The paper aligns variable-length, time-resolved Chronos embeddings with descriptive trend analysis/summary targets. It adds learned channel boundaries and includes mean/variance text in downstream inputs. Our alignment compresses a full observed history into one96-dimensional vector per object, with mostly one-word endpoint-change supervision and ordinary name text. A path that approaches then retreats can receive the same endpoint label as a stationary path. These are plausible limits of supervision, not demonstrated causes of our gap.

Important code-level correction: official train.py defaults tune_mm_mlp_adapter=True, re-enables ts_proj when fix_llm=True, and only freezes it if the adapter flag is False. The documented Task-Aware Tuning command freezes the LLM and TS encoder and enables the classifier, without disabling the projector. Thus their published command tunes projector+head, while current V2 trains head only. Earlier statements treating our exact freezing policy as an exact SensorLLM reproduction were too broad. Our prior0.6B low-label projector adaptation overfit; task-aware adaptation remains a separate controlled arm, not an assumed fix.

The official sequence-classification implementation uses a linear class head on the final non-padding input position; generated thinking is not required. A thinking branch is therefore not the first missing component to reproduce.

## Recommended next experiment: V2 team-pooling branch, non-thinking

Keep the installed1.7B backbone and original encoder frozen to isolate representation design before changing reasoning mode or model size again. Preserve all existing checkpoints. Initialize a separate seed42 projector with the same96→512→2048 architecture; do not assume an individually aligned projector automatically understands team sums.

Define encoder-context groups:

- u_A = sum of five contextual offensive vectors (96dimensions).
- u_D = sum of five contextual defensive vectors (96dimensions).
- u_B = contextual Ball vector (96dimensions).

The concatenation is the288-dimensional NETS-style scene representation. Preserve its three semantic blocks when feeding Qwen rather than merging all objects into one unlabeled sum:

    Offense team: <projected u_A>
    Defense team: <projected u_D>
    Ball:         <projected u_B>
    Represent the observed basketball scene.

These denote continuous embeddings, not numeric vectors printed as text. A shared fresh MLP maps each96-dimensional block into the same2048-dimensional Qwen space. The ordering [Offense,Defense,Ball] is fixed. Check magnitudes/gradient paths and within-team permutation invariance before any optimizer run. Keep ordinary role text initially; learned boundary tokens are a separate possible ablation.

Align the representation with targets matching its scope: team-centroid movement, team spread change, Ball movement, Ball distance to team centroids, and coarse early/late observed-window trend descriptions. All targets come only from encoder-observed coordinates, with explicit tie/uncertainty rules. Team summaries cannot establish possession or a handoff; nearest-player changes remain proxies. Avoid tactic names in alignment targets.

Retain earlier individual QA on individual-token inputs while introducing pooled-team QA on group-token inputs through the same new projector. Do not ask a named-player question using only pooled team tokens. This allows an incremental curriculum with complete old-question replay while explicitly teaching the group interface. Build/audit real examples and lock the full question inventory and cumulative budgets before training; no separate optimizer pilot is proposed here.

Separate two changes experimentally:

1. Representation comparison: individual-token versus three-group-token inputs, under the same newly aligned projector/scene exposure/head protocol, plus the preserved completed-V2 anchor. Keep text-statistics additions off initially.
2. Additional statistical-text comparison: then toggle concise observed-window statistics, including a statistics-only classifier control. Numeric statistics are an extra input pathway and can directly reveal supervised trend targets; they cannot count as proof the continuous embeddings learned those targets.

Evaluate pick-family versus handoff using the exact existing140-label subsets,184Validation scenes, explicit Ball access and frozen-head protocol first. Report BACC, macroF1, class recalls, per-game scores, seed variability and before/after-Qwen controls. Compare sum-context direct heads as well as Qwen outputs. Group pooling may lose the few-player identity/geometry needed for a screen or transfer, so benefit is a hypothesis. If useful, compare a hybrid individual+group input in a later separately declared arm. Task-aware projector+head tuning and multiple fresh alignment seeds are separate follow-ups; do not silently add them to the representation comparison.

No full retry budget is locked or launched by this design. Thinking remains deferred; it need not be the immediate next experiment.

## Primary sources reread

- NETS paper, sections3–6: https://arxiv.org/pdf/2209.00451
- SensorLLM paper, sections3,5 and AppendixA.2: https://arxiv.org/html/2410.10624v4
- Official SensorLLM training defaults/freezing: https://github.com/cruiseresearchgroup/SensorLLM/blob/main/sensorllm/train/train.py
- Official Task-Aware Tuning command: https://github.com/cruiseresearchgroup/SensorLLM#task-aware-tuning
- Official classifier implementation: https://github.com/cruiseresearchgroup/SensorLLM/blob/main/sensorllm/model/stage2_sensorllm.py

Official repository main was inspected during this review; its URLs are mutable. Code behavior above describes inspected defaults and command, not every possible run configuration or a verified reproduction of their original released checkpoints.
