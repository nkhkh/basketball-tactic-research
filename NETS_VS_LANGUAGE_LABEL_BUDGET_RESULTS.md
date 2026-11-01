# NETS-style versus B language alignment: labeled-data learning curves

Two independently task-adapted pipelines, same encoder277 starts,17observedtimestamps/threeH10windows, paired game/class-stratified nested Training subsets. NETS-style learns encoder+nonlinear864→512ReLU→2classifier; ours learns encoder+B96→512→2048projector+linear2048→2classifier with frozenQwen3-1.7B. No generated answers/thinking. No activity-tuned full-label starts. Different model capacity, external language pretraining and runtime are disclosed; this is a pipeline comparison, not an isolated alignment-loss ablation.

| Nominal Training budget | Scenes | Picks | Handoffs | Validation | Testing |
|---|---:|---:|---:|---:|---:|
| 5% | 28 | 22 | 6 | 184 | 178 |
| 10% | 58 | 46 | 12 | 184 | 178 |
| 25% | 140 | 112 | 28 | 184 | 178 |
| 50% | 281 | 224 | 57 | 184 | 178 |
| 100% | 565 | 450 | 115 | 184 | 178 |

Training uses sixgames; Validation two separate games; Testing two further games. The same184Validationlabels select checkpoints at everybudget, so percentages refer toTraininglabels only. Held-back Training activity labels do not enter gradients, classweights or normalization. Three paired seeds42/7/123 vary subset/head/shuffle/dropout; B alignment itself is fixed, not repeated three times. All30Validationselected checkpoints are locked before anynewTestinginference in this study. Testing was previously disclosed and is development-informed.

Completed training fits: **5/30**. Completed Testing fits: **0/30**.

Latest saved progress: `{"status":"training","fit_id":"ours-seed42-pct025","method":"ours","seed":42,"Training_count":140,"epoch":9,"updates":160,"completed_fits":5,"planned_fits":30,"elapsed_seconds":1009.5416116659999}`.

| Training scenes | Method | Completed seeds | Validation BACC mean±SD | Testing BACC mean±SD |
|---|---|---:|---:|---:|
| 28 | nets | 1/3 | pending | pending |
| 28 | ours | 1/3 | pending | pending |
| 58 | nets | 1/3 | pending | pending |
| 58 | ours | 1/3 | pending | pending |
| 140 | nets | 1/3 | pending | pending |
| 140 | ours | 0/3 | pending | pending |
| 281 | nets | 0/3 | pending | pending |
| 281 | ours | 0/3 | pending | pending |
| 565 | nets | 0/3 | pending | pending |
| 565 | ours | 0/3 | pending | pending |

Adam/noWD,encoder/projectorlr1e-5,headlr.001,headweightL2.01,componentclip1,batch8/commonpreflightmicrobatch,max30epochs/patience8. HighestValidationBACC selects; tieslowerweightedCE; only>.001BACCgain resets patience. Per-fit selected-Training featuremean/popstd and selectedclassweights, fixed/noValidationfitting. Recoveryevery10updates+epoch preserves optimizer/order/CPU+MPS RNG/selectionpatience; unsaved updates roll back on restart. Pairedmean differences and three-seedSD are descriptive, not independentdatasetreplicates or statisticalsignificance. No checkpoint is selected onTesting.
