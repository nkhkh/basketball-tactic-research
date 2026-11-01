# V2 supervised activity fine-tuning

**COMPLETE, 29 October.** User resumed joint from update20; session65876 exited0. All four branches and saved-only audit are complete. Head-only68.96%, MLP+head66.25%, encoder+head67.83%, joint62.35% Validation BACC. See V2_SUPERVISED_FINETUNING_RESULTS.md and notebook54. Pause/running details below are historical.

User authorized running the V1-style supervised adaptation experiments on current V2 before sleep. Separate study from tomorrow's temporal/team alignment. Qwen is frozen in every branch. No Testing, downloads, thinking, original overwrite or automatic model promotion.

NETS first predicts future velocities from past observed positions to pretrain its encoder. It then fine-tunes the shared encoder for activity labels with weak supervision and manual supervision. Future velocities are pretraining targets, not additional activity-classifier inputs. Our small NETS-style encoder is not a faithful reproduction of its full architecture/data pipeline. Paper: https://arxiv.org/pdf/2209.00451.

Run: activity-v2-supervised-finetuning-2026-10-28. Config: configs/activity_v2_finetuning.json. Runner: src/training/activity_v2_finetuning.py. Host session76048 started with caffeinate -i to inhibit idle sleep only during this command.

Four independent original-epoch277-encoder / completed-V2-stage5-MLP starts:

| Branch | Learns | Stays fixed |
|---|---|---|
| head_only | classifier | encoder,MLP,Qwen |
| mlp_head | MLP,classifier | encoder,Qwen |
| encoder_head | encoder,classifier | MLP,Qwen |
| joint | encoder,MLP,classifier | Qwen |

All use current V2's eleven named objects, same final-layer last-input readout. All565Training labels (450picks/115handoffs),184Validation scenes (135/49), six/two games. Provider picks includes pick-and-pop; no other class. These are full-label, Validation-selected development scores, not the previous140label result60.71%.

Matched prior V1 supervised fine-tuning policy: Adam, encoder/MLP LR1e-5,head LR.001,headL2.01,clip each active component1,effectivebatch8/micro4,up to30epochs/patience8. BestValidationBACC wins; exact ties lower weightedCE; patience resets only on improvement>.001. Fresh identical seed42 normal(.01)/bias0 heads; fixed common initial565Training-only normalization. Encoder dropout.1 only when trainable. No gradients are blocked through a frozen MLP or frozen Qwen when the encoder must learn.

CPU unit check covers all four freezing policies; real1.7B MPS preflight confirmed finite nonzero gradients in every joint trainable tensor without optimizer steps or parameter mutation. Original-feature reconstruction checked against completed V2 cache; micro4memory preflight passed. Saved allocation is a sampled value, not a continuous peak.

Checkpoint recovery contains model states,Adam states,CPU/MPS RNG,shuffle/order/position,epoch/counters,patience/history and initial scaling, every10updates. Every completed branch is skipped on resume. Source/config/data hashes are verified. After confirmed interruption, verify source/checkpoint hashes, then run on host:

    caffeinate -i .venv/bin/python -m src.training.activity_v2_finetuning --train --resume

Never start a duplicate process or fresh restart over partial artifacts. Do not edit hashed runner/config dependencies while active. Results and source snapshots: outputs/classification/activity-v2-supervised-finetuning-2026-10-28/. Ignored model/optimizer files: outputs/checkpoints/classification/activity-v2-supervised-finetuning-2026-10-28/. Saved-only report command:

    .venv/bin/python -m src.training.activity_v2_finetuning --report

The main driver automatically generates V2_SUPERVISED_FINETUNING_RESULTS.md and verifies predictions/selection/patience after all branches. Ordinary notebook browsing reads saved reports only.

Reuse the completed movement-only NETS-style supervised baseline76.18% rather than train it again: it has no V2-dependent component. Historical V1 encoder+frozenMLP/head and joint results both64.95%, but old V1 used ten-player Qwen input without direct Ball and1024wide features. Current V2 uses explicit Ball/2048features. Different readouts,capacity and realized stopping lengths prevent a pure model-size causal claim. Earlier V1 MLP-only fixed8epoch results also use a different schedule.

These all-label task-tuned copies must NOT initialize tomorrow's temporal alignment or future low-label experiments. Preserve the original encoder and the completed alignment-only V2 MLP for those starts. No preservation of forecasting or movement-QA after task fine-tuning is assumed. Three supervised adaptation policies are tested once each, not independent alignment repetitions.
