# V2 supervised activity fine-tuning

Independent original-encoder/completed-V2-stage5 MLP starts. Qwen3-1.7B frozen, non-thinking, eleven explicitly named objects. All565Training labels and184Validation scenes. This is a full-label Validation-selected experiment, not the prior140label60.71% comparison.

Same prior V1 policy: max30epochs,patience8,encoder/MLP LR1e-5,head LR.001,Adam,headL2.01,clip1,effectivebatch8. Head initialization normal(.01)/bias0 and common initial full-Training scaling are fixed. Highest Validation BACC selects the checkpoint; ties lower weighted CE. Reused Validation is development data.

| Branch | What learns | Selected / stopped epoch | Training BACC | Validation BACC | Macro F1 |
|---|---|---|---:|---:|---:|
| head_only | head | 5 / 13 | 84.73% | 68.96% | 64.09% |
| mlp_head | projector, head | 1 / 9 | 66.79% | 66.25% | 66.14% |
| encoder_head | encoder, head | 5 / 13 | 76.33% | 67.83% | 66.87% |
| joint | encoder, projector, head | 1 / 9 | 65.47% | 62.35% | 63.12% |

## Historical references

Existing V1 NETS-style encoder+pooled-head fine-tuning:76.18% Validation BACC. It has no alignment MLP/Qwen and is reused rather than retrained. Existing V1 encoder+head with frozen MLP:64.95%; joint encoder+MLP+head:64.95%. V1 uses ten-player Qwen input and1024head width, while current V2 has explicit Ball and2048width. These historical comparisons do not isolate model size. Earlier V1 MLP-only fixed8epoch results have a different schedule.

One seed, provider picks (includes pick-and-pop) versus handoffs, no other class, event-selected retrospective windows. Activity fine-tuning may change forecasting/QA behavior; neither preservation is assumed or evaluated. Each branch starts from original encoder/V2 alignment, never another task-tuned branch. Originals and tomorrow temporal-alignment plan remain untouched. No Testing, downloads, Qwen updates, thinking or automatic promotion.

## Interpretation and class behavior

All scores below use the full565Training labels and Validation-selected epochs; they must not be interpreted as improvements over the earlier140label60.71% result. The same initialization and optimization/selection policy are matched within V2, but stopping times and device/encoder-dropout behavior differ.

| Branch | Difference vs head-only BACC | Pick recall | Handoff recall | Handoff precision | Selected / total updates |
|---|---:|---:|---:|---:|---:|
| head_only | +0.00pp | 64.44% | 73.47% | 42.86% | 355 / 923 |
| mlp_head | -2.71pp | 81.48% | 51.02% | 50.00% | 71 / 639 |
| encoder_head | -1.13pp | 78.52% | 57.14% | 49.12% | 355 / 923 |
| joint | -6.61pp | 85.93% | 38.78% | 50.00% | 71 / 639 |

None of the three adaptation branches exceeded the fixed-backbone head-only control in selected Validation balanced accuracy.
This describes this one-seed protocol; it does not establish that adaptation or a larger model always helps or hurts. MacroF1 and class recalls can rank models differently from the primary balanced-accuracy metric. Large epoch-to-epoch swings make the checkpoint-selection policy important; do not report selected scores as stable convergence.

![Validation learning curves](outputs/classification/activity-v2-supervised-finetuning-2026-10-28/learning_curves.png)

The temporal/team-alignment plan remains unlaunched. Its starts stay the original motion encoder and alignment-only V2 checkpoint, not these task-adapted copies. No movement-QA/forecasting preservation or independent Testing benefit is claimed.
