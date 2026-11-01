> Execution update1November: user authorized Training,Validation andTesting. src/training/activity_label_budget.py is implemented; bothpipelinepreflights passed, commonmicro4. Hostsession91958 launched30fits thenautomaticTesting after allselectedcheckpointslock, followed bysaved-only audit/report. Historical design-only/noautomaticTesting statements below are superseded for this run. ExistingTesting remains development-informed.

# NETS-style versus language-aligned classification: paired label-budget design

Prepared1November2026. Design/data preparation only; no study optimizer run or Qwen inference launched. This fixes the two primary pipelines requested by the user. The no-alignmentQwen control and geometry are outside this primary matrix, not silently added.

## Primary question

At the same activity-Training-label budget and observed trajectory context, does the B language-aligned pipeline classify provider picks versus handoffs more effectively than a task-adapted NETS-style baseline?

## Two models

Both independently load original trajectory-pretrained encoder277 (LSTM plus interaction Transformer). Both observe all17timestamps at0,3,...48, grouped into the same three overlapping10-snapshot windows. Pool contextual offense/defense vectors bysum/5 and keepBallseparate, each96wide; fixed Earlier/Middle/Later and Offense/Defense/Ball order.

- **NETS-style:** flatten ninegroupvectors into864features→feed-forward864→512ReLU→2classifier. Train encoder/Transformer and head.
- **Ours:** the same ninegroupvectors→B alignment-only96→512→2048MLP→frozenpinnedQwen3-1.7B→final-layerlast-input2048representation→linear2048to2head. Train encoder/Transformer,MLP,head; Qwenfrozen/non-thinking, no generated answers.

This is the same input context for both, while extending the original NETS single-window pool into a matched temporal readout. Call it NETS-style, not a direct reproduction of the paper's256wide8layerarchitecture. Report different head widths, total/frozen/trainableparameters, externalQwenpretraining and runtime; equal Training labels does not mean equal compute or totalpretrainingdata.

## Exact activity-label budgets

| Nominal Training fraction | Actual scenes | Picks | Handoffs |
|---|---:|---:|---:|
|5%|28|22|6|
|10%|58|46|12|
|25%|140|112|28|
|50%|281|224|57|
|100%|565|450|115|

Use seeds42,7,123. Existing subset_indices performs a seeded within-game/class permutation and selects max(1,round(fraction*group_size)); all sixTraininggames remain represented. Hence actual counts differ slightly from percentage times565. Subsets are nested within each seed, identical across methods, and differ across seeds. Exact indices, IDs and game/classcounts are saved. Plot actual labelcounts.

Five budgets×threepairedseeds×twomethods=30plannedfits. Seeds vary subsetdraw, headinitialization and training shuffle/dropout together; B's alignmentpretraining remains fixed, so these are not three independentalignmentpretrainingreplicates. At100%, rows are identical across seeds but classifier/traininginitializations differ.

Every fit resets encoder277, a fresh classifier with each Linear layer initialized normal(.01)/bias0 under its seed, and forours the alignment-onlyBMLP. Never load a565-label activity-adapted encoder/MLP/head or carry state from a previous labelbudget. Each point is an independent label-budgetfit, not cumulative activity adaptation. Existing full-label results may be reused only after exact starts/data/order/scaling/optimization equivalence is demonstrated; do not assume equivalence from matching labels alone.

## Fixed learning policy

- Same selected Training scenes/order/batch boundaries per pairedseed/budget; batch8,micro4,preflightOOMfallback1.
- Adam,noWD; encoderandMLPlr1e-5,headlr.001; explicitheadL2.01onallclassifierLinearweights(no biases); clip eachtrainablecomponent at1.
- At most30epochs,patience8. HighestValidationBACC selects checkpoint; exacttieslowerweightedCE. Patienceresets only forBACCimprovement>.001.
- Each method's initial featuremean/popstd is fitted on that fit's selectedTraining subset only, frozen thereafter; std<1e-6 becomes1. Classweightsselectedcount/(2*selectedclasscount), noValidationfit.
- Identical initialization rule, but headtensors cannot be identical because widths864/2048differ.
- Validationall184fixedscenes135picks/49handoffs across2games, exactlysameforboth. Therefore low percentages refer toTraininglabelcost, with184additionallabels consumed for selection.
- Sameepochcap is not equalrealizedupdates or compute acrossbudgets; trainingonlineobjectives use actualbatchcount, not old71full-data constant. Save convergencecurves,selected/stoppedepochs,updates,examplespresented and walltime.
- Save recovery every10updates and epoch boundaries, including optimizer/shuffle/CPU+MPSRNG/bestselection/patience. No limited-epochoptimizerpilot or Validation-tunedLRsearch.

Maximum schedule before earlystopping:24,660updates across30fits (includingbothmethods). Actualrealizedcost depends onpatience; no walltime estimate is promised before the newpipelinepreflight. NETS canrunCPU, oursrequiresMPS; report device/compute difference.

## Evaluation and outputs

Primary:Validationbalancedaccuracy. Also macroF1,per-classrecall/precision/F1,confusionmatrices,per-gamevalues. Save per-scene logits/predictions and Training metrics foroverfitting. Compare pairedmethoddifferences perseed/budget, meanandsampleSDacross3seeds, actuallabelcountlearningcurves. Threepairseedresults are not independentdatasetreplicates; no unqualifiedsignificanceclaim.

After allselectedcheckpoints arefixed, a separateevaluationstep can score them together on the existing178Testing scenes. The Testing split was already inspected in the16modelstudy: it cannot be called untouchedconfirmation for newdesigns informed by those scores. No newTesting tracking was opened in thispreparation. Freshgames/transparent game-levelconfirmation wouldstrengthenthepaper. No checkpoint/threshold/normalizationselection onTesting.

## Prepared artifacts and readiness

Config:configs/activity_nets_language_label_budget.json. Data-preparation source:src/data/activity_label_budget_preparation.py. NETS differentiablereadout:src/models/activity_label_budget.py. CPUchecks:tests/test_activity_label_budget_design.py.

outputs/classification/activity-nets-language-label-budget-2026-11-01 contains protocol,15pairedsubsets,30fit-schedule,Training/Validationselection/quality/sourcehashes,preparationreceipt and independentverification. Coordinatecache in ignored outputs/checkpoints/classification/same-name/data.pt. Existingdatasets/checkpoints untouched.

CPUchecks passed:deterministicnested/pairedsubsets,game/classcoverage,864readoutshape,within-teampermutationinvariance,nonzerofiniteencoder/headgradientflow through3windows. These use a throwaway encoder on synthetic coordinates and nooptimizer; no Qweninference or studytraining. No Trainingfeatures/scaler fitted yet. Before launch, implement/review the study training driver, integrate fixedselected-subsetscalers/recovery, verify gradients/memory/sourcehashes onMPS, then lock executable runtime sources before optimizersteps. Preparation is not a claim that all30runs are already running.

## Claim boundaries

A win would support our language-aligned pipeline's activity-label efficiency relative to this matched NETS-style implementation. A no-alignmentQwen control remains needed to attribute gains specifically to the alignmentloss rather than the completeadditionalLLMpathway. No full80690QAalignment,geometry,thinking,newmodeldownload,automaticTesting/promotion/push is included.

Pre-training design amendment: the main NETS-style head is nonlinear864→512ReLU→2, rather than only the older linear probe. This is a chosen strong context-matched baseline, not a claim about the exact paper classifier depth. Prior linear-head design copies are preserved in design_revision0_linear_head; no model training occurred between revisions.
