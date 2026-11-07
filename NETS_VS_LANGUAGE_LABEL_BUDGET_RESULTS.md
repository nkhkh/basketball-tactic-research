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

Completed training fits: **30/30**. Completed Testing fits: **30/30**.

Latest saved progress: `{"status":"complete","training_fits":30,"Testing_fits":30}`.

| Training scenes | Method | Completed seeds | Validation BACC mean±SD | Testing BACC mean±SD |
|---|---|---:|---:|---:|
| 28 | nets | 3/3 | 60.41 ± 4.02% | 55.19 ± 5.67% |
| 28 | ours | 3/3 | 66.00 ± 3.31% | 61.23 ± 1.38% |
| 58 | nets | 3/3 | 62.04 ± 3.40% | 55.47 ± 8.55% |
| 58 | ours | 3/3 | 62.55 ± 2.56% | 57.79 ± 8.98% |
| 140 | nets | 3/3 | 66.90 ± 2.87% | 64.99 ± 4.69% |
| 140 | ours | 3/3 | 62.79 ± 4.86% | 61.87 ± 4.92% |
| 281 | nets | 3/3 | 74.67 ± 1.17% | 78.06 ± 3.22% |
| 281 | ours | 3/3 | 74.35 ± 3.59% | 76.77 ± 2.36% |
| 565 | nets | 3/3 | 80.19 ± 1.58% | 76.51 ± 0.65% |
| 565 | ours | 3/3 | 79.05 ± 2.25% | 78.52 ± 7.00% |

Adam/noWD,encoder/projectorlr1e-5,headlr.001,headweightL2.01,componentclip1,batch8/commonpreflightmicrobatch,max30epochs/patience8. HighestValidationBACC selects; tieslowerweightedCE; only>.001BACCgain resets patience. Per-fit selected-Training featuremean/popstd and selectedclassweights, fixed/noValidationfitting. Recoveryevery10updates+epoch preserves optimizer/order/CPU+MPS RNG/selectionpatience; unsaved updates roll back on restart. Pairedmean differences and three-seedSD are descriptive, not independentdatasetreplicates or statisticalsignificance. No checkpoint is selected onTesting.

Independent completion audit **PASS**: all30starts,subsetscalers/classweights,selection/patience,optimizer/shuffle,lockedTestingcheckpoints and allsavedpredictions replayed with original/source/data hashespreserved.


## Three-output classifier-only follow-up — 1 November

A separate matched classifier-only comparison is complete in
`THREE_BALL_CLASSIFICATION_COMPARISON.md` and notebook section67.
With frozen original upstream models and all565Training scenes, mean Testing
balanced accuracy over3seeds is **85.33%** for three contextual Ball outputs,
**78.03%** for the previous single output, and **78.60%** for NETS-style.
These are different trainability conditions from the joint-adaptation results
above, which remain unchanged. The full report includes all five label budgets,
the separate full-label adapted-feature refits, per-class trade-offs and audit.
