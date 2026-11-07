# Investigation of the paired NETS/language classification results

**Main findings:** the5%gain combines better handoff ranking with a large pick/handoff decision trade-off; at25%NETS has both better ranking and more correct picks; at50%our ranking is better but fixed decisions lose handoffs; at100%our third seed is a valid weaker fitted model, not a data/scaler corruption. Validation selection on two games does not reliably rank later generalization. No model/threshold was changed to improve these numbers.

Post-hoc analysis of all30savedfits, with no new model forwards, optimizer steps, threshold changes, checkpoint selection or label edits. Primary study results remain unchanged. This investigation explains mechanisms consistent with the saved predictions; it cannot establish their causal origin.

## Low-label gains trade pick recall for handoff recall

| Training scenes | Method | Testing BACC | Ordinary accuracy | Picks recall | Handoff recall | Handoff precision |
|---|---|---:|---:|---:|---:|---:|
| 28 | nets | 55.19% | 76.78% | 84.30% | 26.09% | 21.15% |
| 28 | ours | 61.23% | 55.06% | 52.90% | 69.57% | 18.37% |
| 58 | nets | 55.47% | 79.40% | 87.74% | 23.19% | 25.58% |
| 58 | ours | 57.79% | 69.48% | 73.55% | 42.03% | 21.68% |
| 140 | nets | 64.99% | 82.02% | 87.96% | 42.03% | 34.76% |
| 140 | ours | 61.87% | 76.59% | 81.72% | 42.03% | 27.54% |
| 281 | nets | 78.06% | 77.90% | 77.85% | 78.26% | 35.29% |
| 281 | ours | 76.77% | 84.27% | 86.88% | 66.67% | 45.84% |
| 565 | nets | 76.51% | 85.96% | 89.25% | 63.77% | 48.81% |
| 565 | ours | 78.52% | 84.08% | 86.02% | 71.01% | 44.64% |

All values are arithmetic means across3pairedseeds, not a pooled new test set. At28labels, ours gains about43.48points of handoff recall but loses31.40points of pick recall: the half-sum yields about6.04points of BACC gain. Ordinary accuracy falls about21.72points, because picks dominateTesting. This is a class-recall trade-off, not uniformly better predictions. Both methods have low handoff precision at this budget. Lower-label models are not yet reliable activity classifiers.

## Full-data seed123 is a valid weaker fit, not a corrupted checkpoint

| Method | Seed | Selected/stopped | Training BACC | Validation BACC | Testing BACC | Selected/last Validation CE |
|---|---:|---|---:|---:|---:|---|
| nets | 42 | 13/21 | 95.67% | 82.02% | 76.40% | 0.761/1.428 |
| nets | 7 | 8/16 | 89.51% | 79.33% | 75.92% | 0.799/0.746 |
| nets | 123 | 13/21 | 96.93% | 79.23% | 77.21% | 0.856/1.360 |
| ours | 42 | 17/25 | 96.24% | 81.65% | 82.76% | 0.992/4.594 |
| ours | 7 | 9/17 | 93.49% | 77.66% | 82.36% | 0.940/1.214 |
| ours | 123 | 4/12 | 81.26% | 77.85% | 70.43% | 0.692/2.040 |

All100%fits have identical selected Training scenes, initial encoder and (forours) aligned projector, classweights and preprocessing. Classifier initialization, shuffle and dropout vary together. Thus the full-data seed effect cannot come from a different labeled subset. It also cannot be assigned specifically to one random factor without additional controlled experiments. The existing optimizer/shuffle/selection audit passed. No run is discarded.

The selected early checkpoint is chosen onValidationonly; Testing was evaluated only for that checkpoint. Later Testing epochs were not computed or searched. Falling onlineTrainingobjective with risingValidationCE is consistent with task overfitting; it does not prove more epochs would fix seed123 or identify an exact failing component. OnlineTrainingobjective includes dropout, changing weights and headL2 and is not directly comparable to evaluationCE.

## Game-level generalization and repeated-scene errors

| Method | Seed | Testing game | BACC | Picks recall | Handoff recall |
|---|---:|---|---:|---:|---:|
| nets | 42 | 188630 | 71.33% | 82.67% | 60.00% |
| nets | 42 | 191313 | 85.62% | 83.75% | 87.50% |
| nets | 7 | 188630 | 71.33% | 89.33% | 53.33% |
| nets | 7 | 191313 | 83.75% | 92.50% | 75.00% |
| nets | 123 | 188630 | 73.33% | 93.33% | 53.33% |
| nets | 123 | 191313 | 84.38% | 93.75% | 75.00% |
| ours | 42 | 188630 | 78.00% | 89.33% | 66.67% |
| ours | 42 | 191313 | 90.62% | 93.75% | 87.50% |
| ours | 7 | 188630 | 80.00% | 86.67% | 73.33% |
| ours | 7 | 191313 | 86.88% | 86.25% | 87.50% |
| ours | 123 | 188630 | 68.67% | 77.33% | 60.00% |
| ours | 123 | 191313 | 72.50% | 82.50% | 62.50% |

Consistency groups use the same178scenes across six full-data models; they are not six independent datasets.

- `all_six_wrong`: 7scenes; classes{'handoffs': 2, 'picks': 5}; games{'188630': 4, '191313': 3}.
- `ours_all_three_right_NETS_all_three_wrong`: 1scenes; classes{'picks': 1}; games{'191313': 1}.
- `NETS_all_three_right_ours_all_three_wrong`: 1scenes; classes{'picks': 1}; games{'188630': 1}.
- `ours42_right_ours123_wrong`: 25scenes; classes{'picks': 21, 'handoffs': 4}; games{'188630': 14, '191313': 11}.
- `ours123_right_ours42_wrong`: 4scenes; classes{'picks': 3, 'handoffs': 1}; games{'188630': 4}.

The review shortlist contains actual event/window/game IDs and allsixpredictions. These are candidate human-review cases, not demonstrated annotation mistakes. Provider pick-family labels include pick-and-pop; no independent expert labels or other class exist here. All selected Ball detection flags arefalse. A shared error may reflect a weak model, insufficient visual context, timing or provider labels; this analysis cannot distinguish them.

## What the experiment supports

The5%balanced-accuracy gain occurs in all3Testingpairs, but mostly through a larger willingness to predict handoffs. NETS wins all3Testingpairs at25%;50%is mixed. At100%,ours beatsNETS in2of3pairs but has a weakerthirdfit. Therefore neither a uniform NETS win nor universal language label-efficiency benefit is established. Models remain useful candidates, but observed differences on23Testinghandoffs/twoTestinggames are coarse. Three seed repetitions vary optimization and label sampling, not independent alignment pretraining or datasets.

Next causal control, if requested: sameQwenpipeline with a fresh unaligned projector at fixed5%and100%budgets/pairedseeds. Keep currentclassifierpolicy untouched rather than alter epochs/thresholds usingTesting. Fresh games/blinded label-quality review would strengthen confirmation. No extra training is launched by this report.

Artifacts:analysis.json,class_tradeoffs.csv,game_metrics.csv,paired_scene_outcomes.csv,scene_review_shortlist.json,class_recall_tradeoffs.png/pdf,full_data_seed_diagnosis.png/pdf,source_hashes.json,verification.json.

## Additional exploratory ranking audit: no threshold changes

These diagnostics were added after examining the class-recall trade-off. They complement, and do not replace, the predeclaredbalanced-accuracy results. ROC-AUC measures whether handoffs tend to receive higher scores than picks; averageprecision(AP) summarizes handoff precision-recall ranking. Scores are rawlogitdifferences, not calibrated probabilities. No threshold/epoch/model was chosen usingTesting.

| Training scenes | NETS Testing ROC-AUC | Ours Testing ROC-AUC | NETS handoff AP | Ours handoff AP |
|---|---:|---:|---:|---:|
| 28 | 0.619 | 0.687 | 0.231 | 0.244 |
| 58 | 0.639 | 0.623 | 0.272 | 0.228 |
| 140 | 0.768 | 0.719 | 0.437 | 0.334 |
| 281 | 0.835 | 0.865 | 0.467 | 0.679 |
| 565 | 0.899 | 0.881 | 0.638 | 0.673 |

At5%,ours also has higherROC-AUC in all3Testingpairs, so its gain is not explained solely by predicting handoffs more often; nevertheless its precision ispoor. At50%,ours has higherROC-AUC andAP in all3Testingpairs even though its fixedargmaxbalancedaccuracy is lower onaverage. This indicates useful score ranking combined with a different operatingtradeoff. It does NOT establish that a Validation-only calibration procedure will beatNETS; that requires a separatelylockedexperiment. At25%,NETS ranking andBACC bothlead, so notallgaps are merelythreshold effects.

Featuredrift: seed123 does not have uniquelyexploding standardizedfeatures; its TestingfeatureRMS is1.06 versus1.47/1.13 for42/7. Its mean absolutelogitmargin is2.91 versus8.34/5.56, and its handoffROC-AUC .791 versus .931/.922. The selectedseed123model discriminates less effectively; no normalizationcorruption or unusuallylarge featuredrift is demonstrated. These associations do not identify which jointlytrainedcomponent/randomfactor caused the weakness.

## Concrete seed123 and game-level findings

At100%oursseed7Validation77.66% andseed123Validation77.85% are almost tied (seed123slightlyhigher), while Testing82.36% versus70.43% differs11.92points. Thus a similarlygoodValidation checkpoint did not guarantee similargeneralization. Seed123 also has lower selectedTrainingBACC81.26%, versus93.49/96.24 for7/42. It is a weakerselectedfit already onTraining, but the exactoptimizationcause is not isolated.

Relative toourseed42,seed123 regresses on25Testing scenes and fixes4:18additionalpickerrors and3additionalhandofferrors net, for21extraerrors (40total versus19). It degrades in bothTestinggames:68.67/72.50% versus42's78.00/90.63%. Moreepochs were actually attempted through12; Validationneverexceededtheepoch4checkpoint andweightedValidationCErose. No missingepochs/checkpointbug or unique featureexplosionwasfound. Do not discardthisseed or selectanothercheckpointusingTesting.

The5%meanTestingBACC advantage varies bygame:ours62.44vsNETS52.67 in188630, but60.42vs59.38 in191313. Thefull-dataaverage advantage also varies:ours75.56vsNETS72.00 in188630,but83.33vs84.58 in191313. OnlytwoTestinggameslimitsgeneralizationclaims.

Thepredetermined8-caseshortlist is rendered in scene_review_candidates.png/pdf usingexistingprocessedcoordinates, withclasspredictionsandIDs. These are forblindedhumanreview;7Testing scenes areincorrectforallsixfull-datamodels, but that alone doesnotprovewrongproviderlabels. No labels wereadjudicatedorreplaced.
