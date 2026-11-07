# Results currently available for the paper — 1 November

## Completed primary result: frozen-representation label budgets

All45primary fits (three methods x five Training budgets x three seeds) and their fixed Testing evaluations are complete and audited. The encoder, MLP and Qwen are frozen; only fresh classifiers train. Allmethods use the same nested Training subsets and fixed games. Three-Ball concatenates contextual Earlier/Middle/Later Ball Qwen outputs.

| Training budget | Scenes | NETS-style Testing BACC | Previous single Testing BACC | Three-Ball Testing BACC |
|---|---:|---:|---:|---:|
|5%|28|55.72%|60.81%|63.24%|
|10%|58|60.11%|63.98%|64.38%|
|25%|140|64.86%|70.21%|74.05%|
|50%|281|74.57%|70.72%|78.37%|
|100%|565|78.60%|78.03%|85.33%|

Atfullbudget, three-Ball85.33% ±1.33pp vsNETS78.60% ±4.68 andsingle78.03% ±2.61. ThethreeBall seeds are83.80/85.97/86.21; allthreebeatboth references. The50%threeBall point78.37% is numerically close to100%NETS78.60%, an observed label-efficiency example, not a formal equivalence test. Full184Validationlabels are additionally used at every budget.

Per-class trade-off must remain visible: full-budget three-Ball pick/handoff recall79.35/91.30%, NETS90.54/66.67%; ordinaryaccuracy80.90vs87.45, macroF171.57vs75.23. Both class recalls improve versus the previoussingle76.34/79.71. Three-Ball wins meanTestingBACC at allfivebudgets, not every metric or every individualseed; wins11/15pairs vssingle,12/15vsNETS. Testingwas alreadyinspected during development;23handoffs/twogames.

Sources: THREE_BALL_CLASSIFICATION_COMPARISON.md, THREE_BALL_PER_CLASS_RESULTS.md and outputs/classification/activity-three-ball-classifier-comparison-2026-11-01/{comparison.csv,per_class_scores.csv,paired_differences.json,completion_verification.json,learning_curves.png,learning_curves.pdf}. Additional9headrefits on full-label adapted features are separate, not low-label evidence: three-Ball mean84.63% ±6.46, less stable.

## Completed earlier joint pipeline comparison

All30NETS/single-output joint fits andTesting complete/audited. At5/10/25/50/100%Traininglabels, NETS TestBACC55.19/55.47/64.99/78.06/76.51; single-output languagepipeline61.23/57.79/61.87/76.77/78.52. Mixed advantage; do not omit negativebudgets. These train encoder/head (NETS) andencoder/MLP/head (language), keepingQwenfrozen. Theirtrainability differs from the frozen-readout tableabove.

Sources: NETS_VS_LANGUAGE_LABEL_BUDGET_RESULTS.md and its original outputdirectory/lockedcheckpoints. Current three-Ball joint study adds15fits, reusingthese30references unchanged.

## Completed supporting alignment-recipe and embedding evidence

The earlier matched temporal/team-versus-originalV2 supervised study includes16Validation-selected classifiers evaluated on178Testingscenes. The Bjoint checkpoint reaches82.76%TestBACC vs74.54%originalV2joint (+8.22pp); botharelanguagealigned. This supports the changed alignment/representation recipe in a one-seed development comparison, not isolated languagealignmentcausality. The best competingAencoder_head82.44 is close.

Source: V2_TEMPORAL_TEAM_TESTING_RESULTS.md. Keepthis separate from newthreeBall-readout results.

Frozen embedding probes show stronger measured local-distance recovery for threecontextualBalloutputs than for the currentlastinput readout. These are diagnostic recovery scores, not activityclassification scores or proof of informationdestruction. Sources: EMBEDDING_RELATIONSHIP_REVIEW.md and savedprotocols/controls/plots. Suitable supporting analysis, not the central classifier claim.

## Not completed yet

Atthissnapshot, the newthreeBall joint study has8of15Training/Validation fitscomplete, noTesting. The active fit isseed7/50%; seed123isnotstarted. ItsTesting comparison cannot yet be used as a final result. Read live.json for newerprogress.

Full eligibleTraining-QAalignment scaling (approximately80,690newQA, excluding reservedreader histories) hasnotbeenrun. Its classification gains are unknown. The currentsmall-budget alignment result is not a full-QA result.

## Manuscript scope

A defensible current result is a within-dataset, classifier-only comparison demonstrating higher mean balanced accuracy from the three-Ball representation under limited activity-label budgets. Stronger joint-fine-tuning and full-QAscaling claims await their results. These scores do not establish superiority to the complete publishedNETS pipeline on its NBA/three-class/manual-label benchmark, nor isolated alignment-loss causality. GeneratedmovementQA andexternalLLMpretraining are separate data/compute costs.
