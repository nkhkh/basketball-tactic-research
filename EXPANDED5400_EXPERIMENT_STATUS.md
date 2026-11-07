# Expanded5400QA experiment — 2 November 2026

Authorized today: four-epoch B alignment on prepared5400QA, followed automatically by all15 joint classification fits, locked Testing inference and independent audits. The prior15threeBall/30NETS-single fits are complete and preserved references.

The detached orchestrator is `src.training.expanded_study`, protected by a process lock. Durable log and persistent deadline are under `outputs/experiments/expanded5400-2026-11-02/`. Alignment driver/config are separate from all completed runners: `src.training.alignment_expanded5400`, `configs/alignment_expanded5400.json`. Classification follows `src.training.activity_expanded5400_joint` with generated locked config after alignment; audits/report are `src.evaluation.alignment_expanded5400_audit` and `src.evaluation.activity_expanded5400_report`.

Measured preflight passed18new families,5old families, all9vector gradients, frozen/unchanged parameters, prefix/EOS masking, and short-generation batch parity. Expanded sampler/data/deadline3CPU checks and inherited2threeBall tests passed. No pytest installed; checks ran via Python/unittest, without package downloads.

Measured conservative remaining-time projection39840seconds (11.07hours), available42868seconds, PASS. Training-only5400 alignment projection3.41hours includes20%margin; classification6.78hours includes35%FBmargin/evaluation reserve; QANLL/generation0.63hours; audit0.25hours. These are estimates, not a guarantee. The immutable deadline is 2026-11-03 01:34:09UTC / 03:34:09Beirut; phase checks stop work5minutes earlier. Resume never resets it.

Protocol:5400unique histories,1800/group and300/family, same750ValidationQA; same original pre-groupV2warmMLP/encoder277/frozen1.7BQwen;4epochs,3600updates,21600exposures, batch6=2/group, micro1. Initial+everyepoch750new/750oldValidationNLL and final750greedy responses max256. All15matched classifier fits,28/58/140/281/565labels × seeds42/7/123; same6144threeBallhead and joint optimizer/selection. All15Val-selected checkpoints locked before178development-informedTesting scenes; source/ref/checkpoint/prediction audits and all class metrics retained.

Primary comparison: expanded versus smallQA **same threeBall model**, then contextual NETS-style benchmark. More questions, unique histories and exposures change together: not a compute-matched dataset-only causal test. A negative downstream effect is reported alongside any QA improvement. No new thinking/downloads/control/promotion/push/publication.

Consult live.json / console.log for actual progress; preflight and baseline evaluation do not imply optimizer updates. If failed, inspect exact exception and locks before resuming; never launch duplicate. If time gate/deadline stops the job, mark remaining work incomplete; don't reduce checks or silently extend.

Launch verified: epoch1/update25,150QA processed. All MLP parameters changed from exact pre-groupwarmstart; all weights/Adamstates finite, all Adam counters25, CPU/MPSRNG stored and protocol hash matches. Receipt: outputs/alignment/alignment-v2-temporal-team-expanded5400-2026-11-02/launch_verification.json. Initial all750new+750oldValidation NLL saved. Current counters must be read from live.json, not this snapshot. Original NETS/single locks and15smallQA selected checkpoints independently rechecked unchanged.
