# Project understanding and proposed technology

## USER ACCEPTED TOMORROW5400-QA PLAN — 1 November

User: "okay this is our plan for tomorrow" accepts5400QA recommendation,12hcap,unchangedmethodology/checks. Finalcanonical EXPANDED_QA_ALIGNMENT_TOMORROW_PLAN.md and configs/alignment_expanded_qa_2026_11_02_plan.json nowname alignment-v2-temporal-team-expanded5400-2026-11-02. No newalignmentlaunched/scheduled; currentjointjobcontinues. Needtomorrownewdataset-sizeddriver+realpreflight+executionlockbeforeoptimizer; do notmodifycurrentlockedrunners. No extra confirmationneeded foracceptedconfigurationwhenuserasksstarttomorrow, but12hfeasibilitystillbenchmarkbeforelaunch.

DatasetalreadyPREPARED+PASS: outputs/alignment/alignment-v2-temporal-team-budget5400-2026-11-02. Retains4500preparedrows(original3000prefixincluded)unchanged+900source-fullQAfromdistinctunusedhistories. All5400historiesunique,5400/5437eligiblehistories(~99%),onequestion/history; NOTall80690descriptions. Exactly1800perG1/G2/G3and300per18families. Seed42family-to-unused-historymax-flowallocation,900feasible; noactivitylabels/predictionsused. Allrowsmatchoriginalfullsourceverbatim;Validation750byte-identical; finite9x96feature refs;source/cachehashes,reserves,game-splitsunchanged. manifest/selectedQAids/18examples/verification/sourcearchive saved. Source src.data.temporal_team_budget5400; noencoder/LLMforward/scaling/optimizer. 4500datasetretainedseparately.

SameBpre-groupwarmV2alignment-onlycheckpoint/frozenencoder277/frozen1.7BQwen; MLP4epochs,batch6(two/group),micro1,900updates/epoch/3600total/21600QAexposures, sameAdamW5e-5/.01/clip1/seed42/loss/prefixEOS/scaling. Fixedepoch4primary, recovery25updates/order/Adam/RNG. Initial+each-epochNLL750new+750oldindividualretention; finalall750newgreedymax256/sameprimarysecondaryscorers. All18new+5oldfamilygradientchecks/9vectorgrad/frozenintegrity/reload/auditsremain. Full15matchedJOINTclassificationfitsall5budgets×3seeds, same30epoch/patience8/readout6144/Qwenfrozen, sourceoriginalencoder/newalignmentMLPresetperfit, noactivityadaptedstarts. ImmutableNETS/smallQArefs reused;all15ValcheckpointslockedbeforeTest178/audit/classmetrics/pairedmeansSD. Neither90-generationnor6-fitshortcutapplies.

AlignmentTrainingestimate2.82hatprior.469s/QA (~28minmorethan4500),notguarantee;all-inrough9–12hdependingfitconvergence. Hard12hcap, measuredfeasibility/auditreservebeforeoptimizer; no deadlinesreset/no checksremoved/no alteredongoingpatience/no partialcoveragecalledfull/no missingseedmeanscalledcomplete. 1.8xQA+historiesrelativeoriginal3000. Older4500plan archived outputs/plans/full-qa-2026-11-02/superseded_4500_plan.*; older80kplansalreadySUPERSEDED. No newGPUjob,download,thinking,control,modelpromotion,pushorpublicationaction startedtoday.

## EXPANDED-QA PLAN REPLACES FULL-INVENTORY SHORTCUTS — 1 November

User prefers reducing80kTrainingQA while KEEPING methodology/checks under12h. Prepared and verified nested4500QA dataset: outputs/alignment/alignment-v2-temporal-team-budget4500-2026-11-02. Retains all3000oldrows inoriginalorder/fields/answers; adds1500source-full-inventoryQA from distinct previouslyunusedhistories,4500globallyuniquehistories,1500eachG1/G2/G3,18families250each. Validation750filebyte-identical. Every4500row exactlymatches sourcefull export, allfinite9x96cache refs, readerexclusions/game-split/sourcehashes pass. Noencoder/LLMforward/optimizer/scaling. Source src.data.temporal_team_budget_expansion; manifest/selectedids/verification/sourcearchive saved. CPU-onlypreparation, no newalignment launched.

CURRENT canonicalplan EXPANDED_QA_ALIGNMENT_TOMORROW_PLAN.md and configs/alignment_expanded_qa_2026_11_02_plan.json, nonexecutable. LegacyFULL_QA...md/oldconfigpointermarkedSUPERSEDED;80k1pass/6fit and4passplansarchived outputs/plans/full-qa-2026-11-02/. Do NOTexecuteoldshortcut: userexplicitlypreserveschecks/methodology.

TomorrowBrecipe samepre-groupV2warmstart/frozenencoder/frozen1.7BQwen; MLPalone4epochs, batch6(2pergroup),micro1,750updates/epoch/3000total/18000QAexposures, AdamW5e-5/wd.01/clip1/seed42, fixedepoch4primary. Same9inputs/scaling/wording, temporalfromfirstupdate, allQAonce/epoch, no newlossweighting/finalbatchtrick. Warmstartoriginalalignment-onlypregroup, NEVERactivitycopies orcurrentBgroup-trainedweights. Four-pass alignmentestimate~2.35hTrainingonlyatprior.469s/QA;rough9–12htotalwithfull15classifierfits/checks, estimateNOTguarantee. Hard12hdeadlinepreserved; measurebeforeoptimizer, no skippingchecks/alteringpatience/cherrypicking/missingseedmeans ifoverrun. Cancheckpointandmarkincomplete, notsilentlyextenddeadline.

PreserveALLoldQAchecks:18newfamilies+5oldfamilygradients,all9vectorgradients,prefix/EOSmask,finite/frozen integrity,recovery25updates/order/Adam/RNG/hashes. ValidationNLL750NEW+750OLDindividual initial/everyepoch; oldretentionevaldoesnotmeanoldTrainingreplay. Finalgreedyall750newVal max256/sameprimarysecondaryscorers;90QAsubsetshortcutcancelled. Same750Valpanelascompletedbudgetexperiment, notentire27130inventory. AfteralignmentFULL15matchedJOINTfits5/10/25/50/100×42/7/123, sameoptimizer30/patience8,selectedTrainnormalization/classweights,originalencoder/newMLPresetperfit,6144head, frozenQwen. All15ValselectionslockedbeforeTest178/fullCPUaudit/allclassP/R/F1/macroF1/accuracy/BACC. 2budget6fitshortcutcancelled. ReuseNETS/current-smallQArefs. Expanded4500notfull80690;1.5xQAandhistories, no full-data claim. Currentjointjobcontinuesindependently; no newGPUtrainingtimers/controls/models/push/submission launchedtoday.

## FULL-QA PLAN REVISED: USER HARD LIMIT12H — 1 November

User: "we can do tomorrow12hours oftrainingmaximum tocompletepaper". Revised FULL_QA_ALIGNMENT_TOMORROW_PLAN.md and configs/alignment_full_qa_2026_11_02_plan.json. Supersedes4-pass/42h/15newclassifier proposal; oldplans archived outputs/plans/full-qa-2026-11-02/. Planonly, no newGPUwork/timer/jobstarted. Currentjointstudycontinues; latestread9/15complete,seed7pct100started.

Conservative12h end-to-end deadline:0.5hchecks/throughputpreflight +8hmaxalignment +3hjointclassifierreserve +0.5hTesting/audit/report. ONEfullpass80690QA/13448updates; samepregroupV2warmstart/frozenencoder/frozenQwen, MLPalonelearns; equal3groupmeanloss/fullcoverage/temporalfromstart,final8batch. Physicalbatchingneedsimplementation/parity/memorytest beforelock. Oldmicro1.469sec/QA implies10.5h/pass, so fullcoverageplusjointfollowupNOTguaranteedwithin12hwithoutspeedup. Need>=2.80QA/sec for8hslot (~1.31xold), withmargin. Ifnotfeasible,reportbeforeoptimizerandresolveallocationwithuser; NEVERsilentlysubsample,callpartialfull,switchhead-only,exceeddeadline,orresetdeadlineonresume.

FocusedfullQAclassificationfollowup6JOINTfits:10%/50%labels x3seeds42/7/123, exact58/281subsets andsameenc/MLP/headtrainability/optimizer/max30/patience8 asreferences. ReuseNETS/current-smallQArefs,noextra100%orfull5pointfullQAcurve. Keepsmatchedjointcomparisonrequestedbyuser ratherthanquiethead-onlyfallback. Benchmarkreservebeforelaunch; deadlineincompletefits/seedsexplicit,notfavorablechosenmeans. All6checkpointslockedbeforeold178developmentTestinference/audit. AlignmentNLLfixed750Valbefore/after;optionalgreedy90(30/group)IDslockedbeforetraining;nofull27130Valsweeps. Fixedcompletedpass1primary; comparisonsizes/exposures/passcountsdisclosed (old3k4passesvsfull80k1pass). DraftpaperwhileGPUruns;12hcapdoesnotguaranteepositivefindingsorfinalpublicationreadiness. No fullalignmentlaunchedtoday.

## FULL-QA ALIGNMENT PLAN FOR 2 NOVEMBER — PLAN ONLY

User requested preparing tomorrow's full-alignment plan and currentjointresults. Saved FULL_QA_ALIGNMENT_TOMORROW_PLAN.md and nonexecutable configs/alignment_full_qa_2026_11_02_plan.json. No new alignment/classification/scheduler was launched. Currentdetachedjointjob continues (seeactive_process.json; lastverifiedwrapper53438/Python53439/caffeinate53440). Atplanpreparation8/15newfitscomplete;seed7pct050epoch29/update1010,bestVal76.36epoch27. Seed42Val5/10/25/50/100=68.22/63.83/76.27/75.25/80.62;seed7completed5/10/25=59.77/65.90/70.24. Testing0;seed123notstarted. FULL_QA_CURRENT_RUN_SNAPSHOT.json records snapshot; consultlivefornewerprogress.

Tomorrow plan: finish/recover current15jointfits andautomaticTesting/audit first; singleGPUjob. Full80690TrainingQA/5437histories and27130ValidationQA/1831histories frompreparednewtemporal/teamexport. G1/G2/G3Training32127/32072/16491. Preserve108+378readerreserves, allhashes andValidationseparation; noTestinginQA. ScaleBrecipefromsamepre-groupV2warmstage5epoch4 eb4af... (NOTcurrentBgrouptrainedoractivityadaptedcopies), frozenoriginalencoder277/frozen1.7Bnonthinking, same96→512→2048MLPonlylearns. Oldindividualalignmentinherited;nonewindividualreplay. Alignwithall9inputs;3Ballreadoutisclassificationoutputchoice.

Defaultproposal4fullpasses, eachQAonce/pass andG1/G2/G3mixedthroughout. Naturalgroupcountsunequal: implementnewdeterministicnominal6batchscheduleratleast1/group, mergefinal2remainderintofinal8;13448updates/pass/53792total,322760QAexposures. Perexampleanswer+EOStokenmeanCE, meanwithineachgroup, equal3groupmeans; maskprefix. Sampler/weightedgradientparitytests+realgradient/memory/runtimepreflight+executionlockrequiredtomorrowbeforeoptimizer. AdamW5e-5/wd.01/clip1,seed42,micro1default; optionallybenchmarkverifiedbatched2/3/6beforelockwithoutchangingeffectiveobjective/precision. Fixedpass4primarycheckpoint,save1/2/3/4+recoveryevery25updatewithAdam/order/RNG. FullValidationNLLinitial/everypass;finalgreedyfixed750Valmax256,notall27130generation. Old.469sec/QA implies~42.1hTrainingalone (onepass10.5h),plusEval/classification; roughestimateonly,updatetomorrow. Startingtomorrowdoesnotpromisefinishthatday.

Afterfullalignment:15newjointfits same5budgets/seeds/subsets/scalers/selectionascurrent, originalencoder+fixedfullQAalignmentMLPresetperfit, encoder/MLP/headlearn,Qwenfrozen;6144threeBallhead. ReuseNETSjointandcurrent-smallQAthreeBalljointrefswithoutretraining. All15newValidationcheckpointslockedbeforefutureTesting; allclassP/R/F1/BACC/macroF1/accuracy/pairedmeansSD audited. Planonly,noautostart,promotion,push,thinking,downloadorcontroltraining.

User clarified paper scope: primary pipeline/label-efficiency vsNETS-style, notisolatedcausalalignmentmechanism. FullQA+matchedclassificationisnextscalingcondition. Noalignmentcontrolisoptionalstrongercausalextension,NOTmandatoryforeverypipelinebenchmarkclaim. RESEARCH_COMPLETION_PLAN.md clarifiedaccordingly; donotreimposeunrequestedcontrolasautomaticnextstep. FullQAchangesdata/exposure/within-groupdistribution/compute; betterQAaloneisnotactivitygain; reportauxiliaryQA+externalLLMcosts anddevelopment-informedTestlimits.

## THREE-BALL JOINT RECOVERY VERIFIED — 1 November

User asked whether training finished. Found only 3/15 fits complete and no trainer/process lock held; previous hostsession98315 no longer exists. Stop cause unknown. Verified all execution/source/cache and30reference hashes, finite model/Adam states,80Adam counters, subset IDs and all3completed checkpoint/evaluation hashes. Backed up last.pt as ignored recovery_backup_20261101T175356Z.pt; receipt recovery_20261101T175356Z.json saved. Resumed exact locked driver without core/config changes or repeating completed fits.

ACTIVE detached wrapper PID53438, Python53439, caffeinate53440 (verify current process/active_process.json, do not rely on PID alone). Command: caffeinate -i .venv/bin/python -m src.training.activity_three_ball_joint --train --resume && .venv/bin/python -m src.evaluation.activity_three_ball_joint_report --audit. Durable log outputs/classification/activity-three-ball-joint-label-budget-2026-11-01/resume_console_20261101T175421Z.log. Started with subprocess start_new_session=True, not tied to old exec session. Process fcntl guard remains. Resume verified80→90updates (Adam counters match), seed42pct050 epoch3. active_process.json records actual verified boundary. No duplicate, no3completed fits restarted, no new Testing yet. All15fits/automaticTesting/audit remain authorized and queued. Consultlive.json/last.pt/log forlatest, old98315 ACTIVE note is superseded.

Completed Validation BACC so far (seed42):5%68.22 selected1/stopped9;10%63.83 selected1/stopped9;25%76.27 selected6/stopped14. These are not3seed means or Testing results. Testing stays afterall15newValidation checkpoints locked. Report THREE_BALL_JOINT_COMPARISON.md refreshed saved-only.

## THREE-BALL JOINT FINE-TUNING AUTHORIZED/RUNNING — 1 November

User explicitly requested fine-tuning comparable with earlier joint NETS/single study, plus simpler F1 explanation. ACTIVE hostsession98315: caffeinate -i .venv/bin/python -m src.training.activity_three_ball_joint --train --resume && .venv/bin/python -m src.evaluation.activity_three_ball_joint_report --audit. Newrun activity-three-ball-joint-label-budget-2026-11-01.15new independent fits: 3Ballreadout ×5budgets×3seeds42/7/123. ThirtypreviousjointNETS/singlefits are immutable references reused viareference_lock.json, NOTretrained. Do NOTcompare thisascompleted orreplace withthe54frozen-head study. Originalencoder277/alignment-onlyBstarts perfit; NEVERusefull565activity-adapted orhead-onlyweightsasstarts.

Firstfit three-ball-seed42-pct005 COMPLETE:28labels22/6,36updates, selectedepoch1/stopped9,ValidationBACC68.22%; all savedTrain/Valpredictions independentlyreplayedPASS. Secondfitseed42pct010started;consultlive.json/last.ptforactualprogress. No newjointTestingyet. Firstrecovery20updates independentlyverified: encoder/MLP/head changed,finiteweights,allAdamcounters20,source+30referencehashespreserved;launch_verification.json saved andfirstcompletionappended. Do not claim15fitscomplete. Trainingcontinuessequentially/automatically.

Model src.models.activity_three_ball differentiablyselects finalQwenhiddenpositions Earlier/Middle/LaterBall(2/5/8of9vectorpositions), concatenates6144→linear2head. Encoder/MLP/head learn; pinned1.7BQwenfrozenfloat32/eager/nonthinking. Same17timestamps/3H10windows/teammean/Ball, exactnestedpaired28/58/140/281/565subsets,6Training565/2Val184/2Test178games. OriginaljointAdamLRencoder/projector1e-5,head.001,L2allheadLinearweights.01,clipcomponent1,batch8micro4,max30epoch/patience8,minBACCdelta.001,tiesweightedCE. SelectedTrainingonlyinitialfeaturemean/popstd+classweights fixed perfit; full184Valusedselectioncostdisclosed. Source/config/preflight/cache/referencehashes lockedbeforeoptimizer; donoteditlockedcore/config.

Preflightpassedgradientstoallencoder/projector/headparametersandall3outputs, batchvsindividualfeatureparity,unchangedweights; micro4memorysample9.94GB,FB1.248sec (notETAguarantee).2CPUtestsPASSchronologicalpositions/fullinput/projectorgradient andjointpolicy/originalstartparity. Processfcntl lockpreventduplicates;recoveryevery10updates+epochwithAdam/order/CPU+MPSRNG/patience. OnSIGINTdiscardpartialaccumulation/rollbacksunsavedupdates. Resumeonlyafterprocessended andhashesverified,neverspawn duplicate.

Afterall15newValidationbestcheckpointslocked, SAMEJOB automaticallyscores178alreadydisclosedTestingscenes inferenceonly; preserves30referencecheckpointhashes. Userauthorizedcomparison supportsautomaticTesting; no fit/thresholdselectiononTesting. ThenautomaticindependentCPUaudit/reportsCSVallclassprecision/recall/F1/BACC/accuracy/macroF1/pairedmeansSD/PNG+PDF. Report THREE_BALL_JOINT_COMPARISON.md andnotebook68saved-onlyrenderer src.evaluation.activity_three_ball_joint_report. Earlier54frozen-headresultsremainseparate. Newreadoutchangesheadwidth/parameters, noisolatedalignmentcausality orfreshTestclaim. No thinking/download/modelpromotion/push queued.

UserF1confusion: CLASSIFICATION_METRICS_EXPLAINED.md explains priorhead-onlymeanconfusionmatrix [[123,32],[2,21]]:21/23realHfound≈91%recall,21/53predictedHcorrect≈40%precision,H F1≈55%;P recall79%,BACC85%,ordinaryaccuracy81%. NETShead-onlyH recall67/precision51/F158:moremissesbutfewerfalsealarms. ThisexampleisNOTnewjointtrainingresult. Futuremessagesexplainplainly,donotaskusertodoinvestigations.

## THREE-BALL CLASSIFICATION COMPARISON COMPLETE — 1 November; 54 HEAD-ONLY FITS

User explicitly requested trying three outputs for classification and adding NETS/previous-model comparison. Completed activity-three-ball-classifier-comparison-2026-11-01 in103.2seconds; no classifier/Qwen process remains. Read THREE_BALL_CLASSIFICATION_COMPARISON.md, notebooks/movement_pretraining.py section67, focusedplaynotebook bottom. Config configs/activity_three_ball_heads.json, locked driver src.training.activity_three_ball_heads, independent saved-only audit/report src.evaluation.activity_three_ball_heads_report --audit. All54heads Validation-selected andlocked before178Testing extraction/evaluation; all34281savedTrain/Val/Testpredictions/logits/metrics replayed, initialheads/scalers/selectedclassweights/epoch-ties/patience/Adamsteps/source/checkpoint hashes verifiedPASS.3CPUtestsPASS: weightedmicrobatch equivalence, Adamresume, lowlabeloriginalfeatureselection. Originalweights/results preserved; no push/promotion/jointtraining queued.

IMPORTANT trainability: classifier-only newstudy. Encoder/MLP/Qwen frozen;6144to2head for Earlier/Middle/Later finalQwenBalloutputs; previoussingle2048to2; NETS864to512ReLUto2. Primary45fits=3methods×5labelbudgets×3seeds42/7/123, originalencoder277 andalignment-onlyB upstreamstarts throughout; no565label-adapted features atlowlabelpoints. Actual28/58/140/281/565nestedpairedTrainingindices unchanged; same565Training/184Validation/178Testing6/2/2games. Adamhead.001,L2allLinearweights.01,clip1,batch8micro4,max30epoch/patience8/minBACCdelta.001/tiesweightedCE; selectedTraining-onlydoubleprecisionmean/popstdthenfloat,classweights. Additional9full565fits refitheads on previousmethod/seed-specific activity-adapted frozenfeatures, NOTnewjointtraining. PriorjointNETS/ours primarybenchmark remains separate (Testmeans76.51/78.52%). Never call frozenNETS curve the oldjointcurve.

Primary originalfrozen-feature TestingBACCmeans NETS/single/3Ball:5%55.72/60.81/63.24;10%60.11/63.98/64.38;25%64.86/70.21/74.05;50%74.57/70.72/78.37;100%78.60/78.03/85.33. FullSD4.68/2.61/1.33pp. ThreeBall100%seeds83.80/85.97/86.21; beatsbothall3pairedseeds; all15pairs wins12NETS/11single. FullValidationNETS80.28/single75.51/three78.41; notuniformValwin. FullTestingclassmeans3Ball pick79.35/H91.30/ordinary80.90; NETS90.54/66.67/87.45; single76.34/79.71/76.78. BetterBACCvsNETS comeswithlowerpickrecall/ordinaryaccuracy, whilebothclassrecallsimprovevssingle. Noallmetricsdominanceclaim.

Adapted-frozenfeatureheadrefit TestingmeanNETS80.16/single81.01/three84.63 (threeSD6.46,seeds88.88/77.19/87.83),wins2/3each,lessstable. Theseadaptedweights were trained fortheprevioussingleoutput, notthrough3Ball. No inference that newjoint6144readoutwouldbeatNETS; notrun. ThreeBallheadchangeswidth/parameters; NETSnonlinearhead; nocausallanguage/temporal claim. Testingalreadyinspectedduringdevelopment,23handoffs/twogames; oneHchangesBACC2.17pp; threeclassifierseedsarenotnewgames/alignmentreplicates.

Outputs/classification/<newrun>: protocol/schedule/sourcehashes/preflight/executionlock/selectionlock/54fitresults+history+Testing/comparison.csv/results/paired_differences/previous_joint_reference/completion_verification/PNG+PDFcurves. Ignoredcheckpoints storeheads/Adam/scalers/rawpredictions/Testfeatures; frozenTestingoldNETS/Qwenfeatures replay within source tolerances. Focused localnotebook2718 showsnewsummary, but playfilters explicitlyremainpreviousjointstudy; no newplayviewerhookup. Reload afterserverrestart below asappropriate.

## EMBEDDING RELATIONSHIP REVIEW COMPLETE — 1 November; NO ACTIVITY RETRAINING

User explicitly requested executing embedding review. Read EMBEDDING_RELATIONSHIP_REVIEW.md; main notebook66 and local play notebook bottom show plots/results. Four frozen diagnostic runs under outputs/classification/activity-nets-language-label-budget-2026-11-01/diagnostics/: embedding_retention (initial fixed-alpha31stages, preserved), embedding_retention_train_cv (31stages), embedding_token_readouts (28readouts across alignment-only and ours42/7/123), embedding_readout_width (16same-width controls). All verificationsPASS; serialized probe metrics replayed, source hashes/original model weights unchanged;3targeted unittest checksPASS (geometry permutation invariance, analytical recovery, Validation cannot choose alpha/scalers). Sources src.evaluation.activity_embedding_retention/_cv/activity_embedding_token_readouts/activity_embedding_readout_width/activity_embedding_review_report. No Testing accessed, activity labels supplied to new probes, research-model optimizer, activity classifier training, label changes, promotion or push. FrozenQwen inference752batches/2996examples across565Training+184Validation ×4checkpoints; final-feature replay toleranceatol/rtol.002 passed (maxabsolute.002186; relative tolerance matters). Features/analytical coefficients under ignored checkpoints; CSV/PNG/PDF/reports tracked candidates.

Targets are coordinate-derived invariant distances at3window endpoints, distance changes, nearest-attacker identity continuity, NOT possession/contact or activity ground truth. Training-only6held-game folds select alpha pertargetfamily/kernel over1e-6..0.1 with fold-only feature/target scaling/RBFbandwidth;Validation only reports recovery. Existing supervised encoders already used all565Trainingactivitylabels and selected184Validation, so diagnostic CV holds out only probe fit, not upstream encoder; reused development data. Initial fixed-strength run's shrinkage motivatedCVfollowup after seeing oldValidation, explicitly exploratory/amendment disclosed. Linear/RBF probes and deterministic Training-target permutation controls; explicit-target positivecontrolR2/AUC1. Rawxyprobe nearest-distanceR2~-.003/-.006 despite exact targets calculable: LOWPROBE≠missinginformation, no information-theoretic lossclaim.

Pooling not supported asmainbottleneck: originalcontext/pool/projected/Qwenlast nearest-distanceR2 .062/.146/.152/.072. Ours42 .055/.132/.138/.045;7 .063/.141/.146/.119;123 .061/.144/.149/.077. Qwen precise-distance recovery drops vsprojected inbothkernels/all4; coarse nearest-changeAUC often survives (42pool.883/project.853/final.866;123.880/.872/.793). No uniformseed123featurecollapse or provenoptimizationcause. ThreeBallQwenoutputs concatenated6144 improve linearnear-distanceR2 overcurrent2048 final inall4: original.126vs.072;42.117vs.045;7.124vs.119;123.123vs.077. Ninehiddenconcat18432:42.106/7.119/123.135. Across3ours mean final/9hidden/3Ball R2 .080/.120/.121; MAE1.567/1.521/1.529ft, modest. Middlelayer14same2048 improves3/4,notuniversal. Same2048preQwenfixedGaussianprojectionR2 original.166/42.146/7.154/123.167,abovefinalall4,so simplewidthalone insufficient. ThreeBallmean2048 coarsechangeAUC improvesall4 linear,but localR2notuniform andaverages windows. Readout causalpositionsseeearlierprefixes, widths/capacity differ; no activitygainclaim. Decision keep pooling/alignmentMLP, prioritize ordered3Ballhiddenreadout alongsidecurrentlast as future classification candidate (new6144to2head needed; no freshalignmentMLP required);NOTlaunched. No-alignmentcausalcontrol remains separatelyneededforpaper.

Focused notebook locally running127.0.0.1:2718, hostsession91570; reload for embeddingplots. No Qwen/training process remains.

## MOTION REVIEW COMPLETE — 1 November; NO RETRAINING

User requested assistant review plays directly. Read CLASSIFICATION_MOTION_REVIEW.md. Visually screened62distinct Testing scenes missed by at least one of6full-budget models, using16sheets with three ordered0/1/2s snapshots plus full raw-frame trails; not continuous animation ofall62 or expert/video adjudication. Liveviewer accessed; first sharedhandoff10076 examined at eventcenter. Written observations forall19ours42errors (includesall7shared) in diagnostics/motion_review/visual_notes.json and notebook. Full178scene geometry in inventory.json. Source src.evaluation.activity_label_budget_motion_review; saved Testing6hashes match receipts, processeddata unchanged verificationPASS; noLLMforwards/optimizer/labelchanges/thresholds.

Five sharedpickerrors9993/10028/11139/11140/11180 keep same nearestattacker all51frames AND actual17modeltimestamps, despite unanimoushandoff. SharedH10076 shifts13→2 and attackerslater1.25ftapart;10080 shifts23→0butball7.46ftfromrecipientatend, uncertain. Across178:139/155picksconstantnearest,21/23Hswitch; thesealsooccurcorrectcases,noterror-onlycause. All6ours42missedHswitch;11/13falseHpicksconstant; other2earlypass-like switches9959/11125at20.04/13.49ftpairdistance shownearest≠possession/handoff. Ball detectionflagsfalse, contact/possessionnotverified. Localrelationretention/readouthypothesis, NOTprovenpoolingcausality/labelerror/fix/seed123cause. RecommendTraining/Validationcue-recoverabilitycomparisonbeforearchitecturechange; no probe/controltraininglaunched. Originalnoalignmentcausalcontrolstillneededforpaper.

Focused notebook notebooks/classification_error_review.py locallyrunning127.0.0.1:2718 (runmode hostsession41181); model/budget/seed/errorfilters, 51rawvs17observed playback, sixpredictions plusselectednotes. Mainnotebooksection65linksviewer. No push.

## SAVED-RESULT INVESTIGATION COMPLETE — 1 November; NO RETRAINING

User explicitlyrequested investigationnow. Read NETS_VS_LANGUAGE_RESULTS_INVESTIGATION.md/notebook64. Sources src.evaluation.activity_label_budget_investigation,activity_label_budget_ranking_audit,activity_label_budget_scene_review. Outputs/classification/activity-nets-language-label-budget-2026-11-01/diagnostics containsprotocol/analysis/class_tradeoffs/game_metrics/paired_scene_outcomes/shortlist/ranking_and_drift/verification/sourcearchives andPNG/PDFplots. All17292savedpredictions/metricsreplayed, pairedconfusioncountconservation/hashchecksPASS;3tie-awarerankingtestsPASS. NoLLMforwards/optimizer/thresholdchanges/labelchanges/checkpointselection. ExistingprocessedTestingcoordinatesonlyusedforfixed8caserendering; nohumanlabeladjudication. Originalresultsweights/sourcehashespreserved.

5%tradeoff: oursTestinghandoffrecall69.57vsNETS26.09%,pickrecall52.90vs84.30%,ordinaryaccuracy55.06vs76.78%,BACC61.23vs55.19%. Ourscallshandoff50%ofscenesvsactual12.92%,handoffprecision18.37%(NETS21.15):notuniformimprovement. Bothsameclassweights. PosthocROC-AUCours.687vsNETS.619(all3wins)showsrankingbenefittoo,notonlypredictionbias. At25%,samehandoffrecall42.03butourslowerpickrecall81.72vs87.96 explainsall3NETSBACCwins. At50%,oursROC-AUC.865vs.835/AP.679vs.467(all3pairsrankingbetter),butfixedargmaxBACC76.77vs78.06;possibleoperatingpointissue, NOTproofValidationcalibrationwillwin;notunedTestingthresholds orchangedprimarymetric. Fullseed123validweakerfit:identical565scenes/initialencoderMLP/scalers/weights,head/shuffle/dropoutdiffer. Selected4/stopped12,Train81.26/Val77.85/Test70.43%;seed7Train93.49/Val77.66/Test82.36,seed42Train96.24/Val81.65/Test82.76. SimilarValdoesnotrankTestgeneralizationreliably. Seed123gradeslowerbothTestgames68.67/72.50vs42's78/90.63;25regressions/4fixes=21extraerrors,40totalvs19. Later12epochsValCElarger, nonebeatsselected4. NoNaN/corruptcheckpoint oruniquefeatureexplosion; weakerlogitmargins andROC-AUC.791vs.931/.922 areassociations,notisolatedcause. SevenTestingcaseswrongacrossall6full-datamodels;8deterministicreviewcasesrendered;noclaimlabelswrongfromagreementalone.

NextcausalcontrolremainsunalignedQwenprojector5%/100%×3seedsifrequested; no newtraininglaunched. KeepmainBACCresults/negativebudgets; rankingisexploratoryposthoc. Freshgames/labelreviewneedconfirmation; Testingalreadydisclosed. No push/modelpromotion/newdataset.

## PAIRED NETS/LANGUAGE LABEL-BUDGET STUDY COMPLETE — 1 November

All30independentTraining/Validationfits and30fixedTesting evaluations finishednormally; no trainingprocessremains. Run activity-nets-language-label-budget-2026-11-01. IndependentautomaticCPUauditPASS all17292savedpredictions,independentencoder277/Balignment-onlystarts,selectedsubsetnormalization/classweights,selection/patience,optimizer/shuffle,RNGcheckpoints,lockedTestingcheckpoints andoriginal/source/datahashes. complete.json/completion_verification.json saved; pause.jsonstatuscomplete.

Three-seedmeanBACC perTrainingcount28/58/140/281/565: ValidationNETS60.41/62.04/66.90/74.67/80.19%,ours66.00/62.55/62.79/74.35/79.05%; TestingNETS55.19/55.47/64.99/78.06/76.51%,ours61.23/57.79/61.87/76.77/78.52%. OursTestingwins5%,10%,100%; loses25%,50%. Mixedlabel-efficiencyevidence,notuniversaladvantage/significance. All3seedsatallbudgetscomplete; 100%seed42oursrepeatbit-identicalpriorBjointandnotnewindependentevidence. Threepairedseedsaresubset/head/dropout/shufflevariations,not3alignmentseeds. Testingpreviouslydisclosed,only23handoffs/2games. NoTestingcheckpointselection; comparemeansandSD/pairedvalues,notbestseed. NETSstylehasmatched17timestamp3window864→512ReLU→2head+trainableencoder, notexactpaperarchitecture.

Report NETS_VS_LANGUAGE_LABEL_BUDGET_RESULTS.md/notebook63; outputs/classification/<run>/comparison.csv,paired_differences.json,learning_curves.png/pdf ready. No newmodelpromotion,training,alignmentexpansion,geometry/control/download/thinking/pushqueued. EarlierRUNNING/recoverynotesbelow superseded. Originalweights/artifactspreserved; runtimecommandendedincludingfinalaudit/report.

## LAPTOP RETURN RECOVERY VERIFIED — 1 November

User reported laptopturnedoff and requestedrecover/continue. Existingprocess10837 survivedbutwasnotshowingliveadvanceafterwake; verified17completedfits and valid oursseed7pct050 epoch19/update648 checkpoint/alloriginalsource/cache/lockhashes/finiteAdamstates. SentSIGINTtoexistingPythonprocessonly; it exitednormallywithpausehandler (no duplicate). It completedours7pct050beforeexitandwasalreadyinnets7pct100. Reverified18completedfitsandnets7pct100epoch9/update580/position96,allAdamcounters/hashes/finiteweights; shutdown_recovery_2026-11-01.json saved. Relaunched exactlockedcommandhostsession52757 ACTIVE, sameautoTesting/audit. No core/configchanges. Resume skipped18completedfits,NETS7pct100advanced580→1136andfinishedVal79.33 selected8/stopped16; now19/30complete,ours7pct100started. pause.jsonmarkedresumedwithpreviouspausearchived. Source/optimizer/order/RNG recoverypreserved; nofitrestartedfromscratch. Consultlive.jsonforcurrentGPUprogress. Priorhostsession97769/PIDs10837ended; onlynew52757shouldrun. Testingstillqueuedafterall30fits;noTestingaccessduringrecovery.

## LABEL-BUDGET RECOVERY AND DUPLICATE100%CHECK — 1 November

User askedwhether100%alreadyranandstatus. Found priorprocess3008/oldsession91958no longeractive(no causeinferred), livehadours-seed42-pct100epoch20/update1370. Alllockedsource/checkpoint/datahashes,ninecompletedfits,finiteencoder/MLP/head/Adamstates andAdamsteps1370verified; lastposition168. recovery_2026-11-01.json saved. Relaunchedsameexactcommandhostsession97769: caffeinate -i .venv/bin/python -m src.training.activity_label_budget --train --resume && .venv/bin/python -m src.evaluation.activity_label_budget_report --audit. No completedfitsrestarted, no core/configedit. Resumeonlyoneactiveprocess.

Confirmed earlierBjoint100%seed42bestepoch17 vsnew100%seed42bestepoch17: encoder/projector/headallbit-identical,maxdelta0; Val81.65%. This particularrepeatwasredundant,notnewindependentevidence; acknowledgedshouldhaveverifiedreusebeforelaunch. Seeds7/123areadditionalruns. NETS100%newmatched3window/nonlinearheadpoint82.02 differsfromoldNETSprotocol. Keepcurrentlockedstudyrecoveryvalid; do notsilentlysubstituteoldcheckpoints/altercriteria. Latestcompletedseed42pairs5%65.04/64.53,10%61.69/65.50,25%64.67/68.39,50%75.34/78.49 (NETS/ours),NETS100%82.02,ours100%inprogressbest81.65epoch17. Consultlive.json forpost-recoveryprogress; Testingstillafterall30fits.

## PAIRED NETS/LANGUAGE TRAIN-VAL-TEST STUDY AUTHORIZED/RUNNING — 1 November

User explicitlyauthorized startingTraining,Validation,Testing and comparingNETS/ourclassification pluspartitionexplanation. Run activity-nets-language-label-budget-2026-11-01 hostsession91958 ACTIVE: caffeinate -i .venv/bin/python -m src.training.activity_label_budget --train --resume && .venv/bin/python -m src.evaluation.activity_label_budget_report --audit. Bothpipelinepreflightspassed/commonmicro4; GPUQwenfrozenunchanged, sampled9.94GB,firstnewmicro4forwardbackward1.055s(notETAguarantee).4CPUchecks passednested/gameclasspairedsubsets/NETSpermutationandencodergradient/weightedmicrobatchCEequivalence/nonlinearheadL2scope. FirstNETS5%seed42fitcompleteVal65.04selected2/stopped9 (36updates),savedpredictionsreplayed. Ours5%seed42hascompletedfirstepoch>=4updates,recoveryAdamcountersverified. launch_verification.json saved. Consultlive.json forcurrentstate.

30independentfits=2methods×5budgets×3seeds42/7/123; orderseedthenbudgetthenNETS/ours. Fixed6Traininggames565scenes,2Valgames184(135/49),2Testinggames178(155/23). ActualTrainingcounts28/58/140/281/565; classcounts22/6,46/12,112/28,224/57,450/115. Same nestedselectedindices acrossmethods; originalencoder277 resetperfit,oursBalignment-onlyMLPreset; noactivitytunedstarts/carryover. Matched17timestamps/threeH10windows/sum5teams,separateBall. NETS864→512ReLU→2head+encoderlearn;oursBMLP+encoder+2048→2headlearn,Qwenfrozen. Selectedsubsetonlymean/std+classweights;full184Valusedforselectionatallbudgets(costdisclosed). AdamLRs1e-5encoder/projector,.001head,L2allheadLinearweights.01,clip1,batch8micro4,max30epoch/patience8/minBACCdelta.001,tiesCE. Source/protocol/preflight/cachehashesexecutionlockedbeforeoptimizer. Originalweights/datasetspreserved. Recoveryevery10updates+epoch includesoptimizer/order/CPU+MPSRNG/patience; SIGINTdiscardpartialaccumulation,rollbackunsavedupdates, resumeonlyafterprocessended,neverspawnduplicate.

Afterall30selectedbestcheckpointslocked, SAMEJOB automaticallyloadsTestingandinfersall30, noTestingfit/selection; userauthorization supersedespriorseparatestep requirement. Testingpreviouslydisclosed so development-informed, notuntouchedconfirmation. ThenautomaticindependentCPUaudit/reports/CSV/pairedmeanSD/PNG+PDFlearningcurves. Sources src.training.activity_label_budget,src.evaluation.activity_label_budget_report; report NETS_VS_LANGUAGE_LABEL_BUDGET_RESULTS.md/notebook63 saved-only. No geometry/randomprojectorcontrol/fullQAalignment/newdownload/thinking/promotion/push. Earlierdesign-onlynotesbelow supersededfortheauthorized30fits.

## TWO-PIPELINE LABEL-BUDGET DESIGN/DATA READY — 1 November; NO TRAINING

User requesteddesign matchedNETSvsourB classificationbudgetstudy. Read NETS_VS_LANGUAGE_LABEL_BUDGET_DESIGN.md/configs/activity_nets_language_label_budget.json. Primary2methods: NETSencoder277+864→512ReLU→2nonlinearclassifier trainsencoder/head; oursencoder277+Balignment-onlyMLP+frozenQwen+2048head trainsencoder/MLP/head. Same17timestamps/3H10windows/team-sum5scale, independentoriginalstarts, noactivity-adapted565labelcopies.5/10/25/50/100%actualcounts28/58/140/281/565, picks22/46/112/224/450,handoffs6/12/28/57/115. Existingwithin-game/classnestedsubset_indices,seeds42/7/123; identicalsubsetsacrossmethods;30plannedfits,15subsetmanifests,max24660updatesbeforepatience. Seedsvarysubset/head/shuffle,notalignmentseeds. FixedpriorAdamLR/30epoch/patience8policy; selectedsubsetonlyinitialfeaturemean/stdandclassweights,full184Valforselection(costreported). NoautomaticTesting;178Testingalreadydisclosed. Geometry/noalignmentcontroloutsideprimarymatrix.

Preparation outputs/classification/activity-nets-language-label-budget-2026-11-01 includesprotocol/subsets/schedule/selection/sourcehashes/preparation/verification. Raw17timestampcoordinatescachedignoredcheckpoints/data.pt. Source src.data.activity_label_budget_preparation; readout src.models.activity_label_budget.nets_temporal_features.2CPUchecks passednested/paired/gameclasscoverage plusrealencoder864readout/permutationinvariance/gradientflow onsyntheticinputs (nooptimizer). Independentreplaycache/IDs/counts/sourceoriginalhashesPASS. NoQwenforward/studyoptimizer/scaler/Testingtracking/newtraining. Studytrainingdriverstilltoimplement/reviewplusMPSpreflight/runtimehashlockbeforelaunch; donotclaim30runsactive. Existingresultsweightsunchanged; full80690QAalignmentdeferred.

## PRIMARY HYPOTHESIS CLARIFIED — 31 October; NETS LABEL EFFICIENCY DESIGN

User clarified primarybenchmark is NETS-style classification vsdata/labelbudget, geometrysecondary, generatedLLManswersnotmainclaim. Paper reread https://arxiv.org/pdf/2209.00451 sections4/6 Tables2/5; availableonline,nouploadneeded. See V2_NETS_LABEL_EFFICIENCY_NEXT_PLAN.md. CurrentBvsoriginalV2 supportsnewgroup/temporalalignmentrecipe, notlanguagevsNETS: originalV2alreadyaligned,andhistoricalNETS76.18Valshorter10snapcontextnotmatched. Paper632games/869905sequences,3classes,1800manual900fit900test, sequentialpretrain/weak/manualTable5perclassF1.951/.938/.902; notcomparabletoourbinaryprovider-labelBACC. Proposednextdesignmatched17timestamp864-wideNETS-stylehead (frozenandtrainableencoder),randomprojector+Qwennoalignmentcontrol,andBalignment-only atsame10/25/50/100percent labelsubsets,repeatedseeds. Neverreusefull565activity-adaptedcopiesforlowlabelpoints. Keepalignmenttrackingbudgetfixed,varyonebudgetatatime; full80690QAaslaterseparatescaleexperiment. ExistingTestingdisclosed; strongerconfirmationneedsfreshgames/transparentgame-leveldesign. Classifieralreadyuseshiddenrepresentationwithoutgeneratedanswers; canfocuspaperonclassificationandlabel-efficiency,notexplanation/reasoningclaims. RemovingQwenitselfrequiresseparateablation. No newtraining/dataexpansion/Testingdownload/promotion/push launched.

## HELD-OUT TESTING COMPLETE — 31 October; ALL16CLASSIFIERS

UserexplicitlyauthorizedTesting and comparisonofnewmodels; geometrydeferred. Run activity-v2-temporal-team-testing-2026-10-31 hostsession59292 exit0, all16inference-onlybranchescomplete, no processremains.178Testing scenes(155picks/23handoffs)from2games disjointTraining/Validation; originalselector,17observedtimestamps,9groupvectors. All16bestValidationcheckpoints/epochs/scalers/heads lockedbeforeTestingopened; nofit/calibration/selection/optimizer. TestingBACC rows(head_only/mlp_head/encoder_head/joint): A79.28/81.80/82.44/79.78%; B79.37/77.45/72.45/82.76%; C75.26/77.52/77.77/72.37%; matchedoriginalV268.09/72.20/76.16/74.54%. PreviouslyValidation-leadingBjoint82.76vsoriginaljoint74.54(+8.22pp), picksrecall91.61%(142/155),handoff73.91%(17/23),CM[[142,13],[6,17]]. Bjointonly0.32ppaboveAencoder_head(1extra pickcorrect,same17handoff); do notclaimrobustwinner/significance. Only23handoffs:onehandoffchangesBACC2.17pp. Allnewheadonlymodelsaboveoriginalsameinterface. Somefine-tuningrankingschangedonTesting.

Saved-only src.evaluation.activity_temporal_team_testing_report --audit PASS:2848Testingpredictions/logits/metrics/pergamevalues replayed; selectedcheckpoint/scaler/head/source/datahashespreserved,0optimizersteps. Protocol/executionlock/selection/results/complete/completion_verification/perbranchrawfeatureslogitspredictionssaved. Report V2_TEMPORAL_TEAM_TESTING_RESULTS.md/notebook62; comparison.csv inoutputdirectory. Geometry/NETS andoldV1interfacesnotincluded; onlythe16matchednewclassificationmodels. Originaltraining/Validationweightsandresultspreserved. Testingnowdisclosed: futuremodelchoicesinformedbyscoresmusttreatitdevelopment, notuntouchedfinalTestingforfuturefull-datachanges. Noautomaticpromotion/newtraining/geometry/download/thinking/push. EarlierRUNNING/noTestingnotesbelowhistorical/superseded.

## HELD-OUT TESTING EXPLICITLY AUTHORIZED/RUNNING — 31 October

User explicitlyrequested Testing with newmodels and comparison across savedmodels, geometrydeferred. This overrides priorTestingprohibition for this fixedinferenceonlyrun. Run activity-v2-temporal-team-testing-2026-10-31 hostsession59292: caffeinate -i .venv/bin/python -m src.evaluation.activity_temporal_team_testing --evaluate.16 existingValidation-selectedbestcheckpoints A/B/C/originalV2 ×head_only/mlp_head/encoder_head/joint. Checkpoints/epochs/scalers/heads and input/metricprotocol hashedandlockedbeforeTestingaccess; nofit/calibration/selection/optimizer. Earlierpre-evaluationlockarchivepreserved aftercode-onlyrecoverycleanupbeforeTestingopened.

Testing178scenes155picks/23handoffs,2games, disjointTraining/Validation. Samefixedearliestcleaneventperpossessionselector,17observedtimestamps/threeH10windows,nineteamBallvectors/sum5scale. Allmodulesfrozen,existingTrainingmean/std/heads unchanged. Per-game/classrecall/F1/confusionmetricsandrawfeatures/logits/predictionssaved. No geometry/NETS/newtraining/download/thinking/promotion/push. Testingnowdisclosed; anyfuturechoicesbasedonscoresmusttreatitdevelopment, notuntouchedfinalTestingforsubsequentlychangedmodels. OnehandoffchangesBACC2.17pp,small2gameTestinguncertainty. Source src/evaluation/activity_temporal_team_testing.py; report V2_TEMPORAL_TEAM_TESTING_RESULTS.md/notebook62; saved-onlyaudit/report src.evaluation.activity_temporal_team_testing_report --audit aftercomplete. Chunkrecovery .partial.pt; resumeonlyafterprocessended via --evaluate --resume,verifylocks,neverspawn duplicate; completedresultsreused. No checkpointselectedusingTesting.

## TEMPORAL/TEAM CLASSIFICATION COMPLETE — 31 October; ALL16BRANCHES

Hostsession18211 finishednormally; no training process remains. Run activity-v2-temporal-team-finetuning-2026-10-31 all16independent full565Training/184Validation branches complete. BACC rows(head_only/mlp_head/encoder_head/joint): A74.52/71.91/75.90/76.92%; B75.72/74.88/75.71/81.65%; C71.83/75.44/69.68/75.99%; matchedoriginalV267.01/66.53/70.88/74.13%. Highestobserved Bjoint81.65% (+7.51ppvsmatchedoriginaljoint), selected17/stopped25; picksrecall83.70%,handoff79.59%,CM[[113,22],[10,39]]. BjointTraining96.24%,Val81.65; developmentoverfit/selectionlimits. Newheadonlyallbeatmatchedoriginal, bestB+8.71pp. Bjointbeatsoriginaljointbothgames85.57vs71.26,78.25vs75.97. Onealignmentseed/reusedValidation; no significance/Testing/automaticpromotion claim; noisolatedtemporalcausality(Dnotrun). HistoricalV1/NETSreferencesnotmatchedcausalbaselines.

Saved-only independentaudit src.evaluation.activity_temporal_team_audit PASS:16originalencoder/model-specificMLP starts,identicalheads,Training-onlyfixedscalers,selection/patience,alloptimizersteps/shuffle/frozencomponentstates/sourcecheckpointoriginalhashes and11984predictionsreplayed. Completionverification underoutputs/classification/<run>. Report V2_TEMPORAL_TEAM_CLASSIFICATION_RESULTS.md/notebook61. Allsupervisedcopiesseparate, originalalignment/encoderpreserved. No newQA/forecastretentionevaluation,Testing/download/thinking/push/promotion or furthertrainingqueued. User requestedresultsinvestigationafterrun; reportnowincludesfirstcomparison; deeperfollowupcontrolsneednewexecution, notautomatic. HistoricalRUNNINGnotesbelow superseded.

## TEMPORAL/TEAM CLASSIFICATION AUTHORIZED AND LAUNCHED — 31 October

First launch verified: A GPUpreflightpassed/micro4; Ahead_onlycomplete selected5/stopped13,BACC74.52%,predictionsindependentlyreplayed; Amlp_headalreadytraining/recoverycheckpointverified>=30updates. Qwenfrozen/sourcehashespreserved. Other15branchresultsnotyetallavailable. User requested classification with usual fine-tuning combinations and later investigation. Run activity-v2-temporal-team-finetuning-2026-10-31; hostsession18211 ACTIVE: caffeinate -i .venv/bin/python -m src.training.activity_temporal_team_finetuning --train. Sixteen independent branches: A/B/C/newalignment plus originalalignment-onlyV2 matchedreference, each head_only / mlp_head / encoder_head / joint. SequentialmodelorderA,B,C,original_v2. All565Training(450/115) /184Validation(135/49) priorselections/labels preserved,0dropped,6/2games. Raw51framepreparedrecords supplysame17observedtimestamps/3H10windows; ninegroupvectors,sum/5team,Ballunchanged; finalQwenlastinput2048. Qwenfrozennonthinkingfloat32/eager. Originalencoder277+model-specific fixedalignmentMLP freshindependentstarts, nevertaskadapted/chained. MatchedoriginalV2usesnewobservations/interface; historical68.96/60.71notmatchedcausalbaselines.

Priorfull-labelsupervisedpolicy: max30epochs,patience8,BACCmin_delta.001; selectedhighestValBACC,exacttieslowerweightedCE. Encoder/MLPlr1e-5,headlr.001,Adam/noWD,headL2.01,eachcomponentclip1,batch8,micro4OOMfallback1. Identicalseed42headnormal(.01)/bias0andbatchorders. Eachmodel'sinitialfullTrainingmean/popstdsharedacrossits4branches,fixed,noValscaling. LabelclassweightsTrainingonly. NoTesting/thinking/download/promotion/push. CPU3meaningfulchecks passed; full17timestampdata coverageaudited. Per-modelGPUjointgradient/memory/initialfeaturebatchvsindividualpreflightbeforeoptimizer; verify savedpreflight/progress for actual state, notlaunchalone. Config configs/activity_temporal_team_finetuning.json, runner src/training/activity_temporal_team_finetuning.py, report V2_TEMPORAL_TEAM_CLASSIFICATION_RESULTS.md/notebook61 saved-only src.evaluation.activity_temporal_team_report. Originalalignment/encoderweights and completedQAresults preserved; supervisedcopiesignoredseparatecheckpoints. Recoveryevery10updates+epoch with optimizer/order/CPU+MPS RNG/selectionpatience; onSIGINT rollbackunsavedupdates, never savepartialgradient. Resumeonlyafterprocessendedwith --train --resume, verifyhashes, neverduplicate. Do noteditlockedrunner/config. Noautomaticnewexperimentafter16branches; investigatepredictions/metricsaftercompletion. One seed/reusedValidation developmentstudy; noforecast/QAretentionclaimaftertaskfinetuning.

## THREE TEMPORAL/TEAM ALIGNMENT RUNS COMPLETE — 31 October

Run alignment-v2-temporal-team-mixed-2026-10-30 complete: A/B/C4epochs2000updates each,6000total; all2250generatedValidationanswers saved and primary/secondaryscores independently replayed. All3fixedfinalcheckpoint hashes,finiteweights,4Adamsteps2000/arm and lockedsource/cache/originalhashes verified; completion_verification.json PASS. No training process remains. Full-description accuracies G1/G2/G3: A49.2/40.0/1.2%, B49.2/41.2/1.2%, C44.4/40.4/2.4%. G3partialclaimF1 A27.16/B36.60/C35.91%. Secondarycommaaudit identicalsummary. No reliable temporaldescriptions demonstrated; parserlimits remain, observedrealerrors too. AoldQAteacherforcedloss largelypreserved; Bdegraded; CnevertrainedoldQA so notforgettingclaim. B/CsimilarnewQAperformance; no clearfreshwinner (G3sixcorrectC vsthreeA/B). Onealignmentseed/reusedValidation, descriptivecomparisononly. No classification/zero/shuffle/Dcontrols yet; noinputdependence/temporalcausality/activitygainclaim. Report V2_TEMPORAL_TEAM_TRAINING_RESULTS.md/notebook60. No additionaltrainingqueued; noTesting/download/thinking/promotion/push. HistoricalRUNNINGnotesbelow superseded.

## THREE TEMPORAL/TEAM MLP RUNS AUTHORIZED AND LAUNCHED — 30 October

Verified first A recovery checkpoint: epoch1/update25,150new+150old questions, all4AdamWsteps25, finite changed MLP and all original/cache/source hashes preserved. launch_verification.json saved. Active process continues. User requested starting the three main recipes now. Run alignment-v2-temporal-team-mixed-2026-10-30, host session73525: caffeinate -i .venv/bin/python -m src.training.alignment_temporal_team --train --resume. Initial Validation A started; consult live.json/checkpoints for actual optimizer progress, do not infer updates from launch. Three sequential arms A V2+alloldreplay, B sameV2newonly, C freshseed42newonly. D deferred, not launched. All3000newG1/G2/G3 mixed fromfirstepoch,9tokens for everynewQA; A all3000oldQA retained on originalindividualinputs. Frozenoriginalencoder277/frozenpinned1.7B nonthinkingfloat32/eager; MLP96→512→2048 only. Fixedteam-sum /5, Ball unchanged; rawcache unchanged.4epochs,500updates/epoch,2000/arm,6000total. Everynewquestiononce/epoch; A everyoldonce/epoch. Batch6new(2/module),A+6old,micro1; meananswer+EOS tokenCE perexample then meanexamples; A equalold/newweight. AdamWlr5e-5/wd.01/clip1 commonallarms. Anewloss coefficienthalfB/C; recipesnotcost-neutralcausalcomparison.

Config configs/alignment_v2_temporal_team_training.json, source src/training/alignment_temporal_team.py / src/models/temporal_team_language.py. Preflightpassed18newfamilies/all9vectorgradients,5oldfamilies,freshgradients,prefixmask/EOS,unchangedweights,shortbatchedgeneration.3CPUchecks passed bydirectinvocation(pytestnotinstalled,noinstalls). Sampledriver9.95GB,mediannewforwardbackward.469s,rough6.3htrainingonlyplusevaluation. Protocol/source/preflighthashes lockedbeforeoptimizer under outputs/alignment/<run>. Exactrecoverylast.pt every25updates+epoch,optimizer+epochposition/deterministicorders; neverstartduplicateprocess. Resumeonlyafterexistingprocessendedandhashesverified; do noteditlockedcore/config. SIGINTsavescompletedupdates/discardsincompleteaccumulation. Fixedfinalepoch,noQAearlystop/nobestValselection. Initial/per-epochNLL750new+750old; finalgreedy750newmax256,rawresponses+primary/secondaryclauseparser. Nozero/shuffle/Dcausalitycontrols,classificationnotyet run. Report V2_TEMPORAL_TEAM_TRAINING_RESULTS.md/notebook60 saved-onlyrenderer src.evaluation.temporal_team_training_report. NoTesting/download/thinking/encoderfinetune/promotion/push. Originalweights/datasets/cachepreserved. This launchsupersedes prior no-training/deferredstatus for these3arms only.

## TEMPORAL SUPERVISION IN ALL TRAINING — 30 October; SCHEDULE CORRECTION

User corrected the proposed late temporal stage: all new G1/G2/G3 QA must be mixed from the first epoch. A/B/C use9temporal group vectors for all newQA, with specific-window basic questions plus ordered G3descriptions throughout. D alone collapses time as control. A retains all3000old individualQA on originalinputs; B/C/D no replay. No sequential G1→G2→G3 curriculum. Existing dataset/answers/cache unchanged. See configs/alignment_v2_temporal_team_plan.json and V2_TEMPORAL_TEAM_DESCRIPTION_DATASETS.md. Exactbatch/epochs/loss/scaling/runtime stillpending; nooptimizer/traininglaunched. Supersedes earlier cumulative-stage schedule statements below.

## NEW DESCRIPTION DATASETS EXPORTED — 29 October; TRAINING TOMORROW, NOT TODAY

User authorized applying new wording to new team/temporal QA; no training today. Read V2_TEMPORAL_TEAM_DESCRIPTION_DATASETS.md. Version outputs/alignment/alignment-v2-temporal-team-descriptions-2026-10-29: budget3000 Training/Validation 3000/750 unchanged IDs/order/non-answer fields, full 80690/27130 QA (5437/1831 histories). Full Training excludes additional378 controlled-reader histories/5610QA; original108 reader histories already excluded. Fullsentences G1/G2, short named Earlier/Middle/Later clauses G3; direct questions retained; exactG3question optimum unresolved. All111570 exportedrows canonical semantics/form checked and independently read back; original/source/cache hashes preserved. Old individual/full/budget datasets unchanged. Shared original9x96cache reused; claims/pattern audit-only, never prompt inputs. No LLM/encoder forwards, scaling/gradient/optimizer/training. Manifest/examples/verification/sourcearchives saved. Tomorrow30October on user resume: finish input/scaling/loss/gradient/memory/runtime and lock exact cumulative4-arm schedule before optimizer; no automatic execution. Historical counts/budgets remain superseded; originalencoder277/alignment-onlyV2 starts, not activity-adapted copies.

## CONTROLLED WORDING INVESTIGATION COMPLETE — 29 October; NO MLP TRAINING

User authorized redesigned wording study. Finalhostsession23362 exit0;1620saved continuations from378fresh Training histories:162screen histories x6crossed question/answer forms=972responses,216confirmation histories x3paired evidencelevels=648responses. Read V2_TEMPORAL_TEAM_WORDING_CONTROLLED_RESULTS.md/notebook58, configs/temporal_team_wording_controlled.json. Original144-case wording recommendation WITHDRAWN; oldrawresults preserved. Newstudy output outputs/alignment/alignment-v2-temporal-team-wording-controlled-2026-10-29 contains protocol,cases,allocation,reservation,answers,lockedselection,results,selected_wording,completion_verification,secondary_clause_audit andsourcearchives. Greedy nonthinking frozen1.7B float32/eager,max256,batch4; no encoder/MLP/optimizer/Validation/Testing/download.

Working answer-form choices: fullsentencesG1/G2, short ordered named-quantity sentencesG3. Primaryscreen picks direct questions allmodules. Under oracletrendcards, confirmation primary usable72/72G1,57/72G2,47/72G3; semantic72/58/47. Secondary posthoc comma-clause audit recognizes60/72G3 (all72have no caps); further conservative-parser misses remain. Answer-form choices unchanged byclauseaudit. G1/G2directquestions robust; G3questionchoice switches toexplicitcomparison undersecondaryscreen, so exactG3phrasing NOTresolved. OnlyoriginaldirectG3prompt confirmed; keep asreference, not uniquelybest. Do NOTpromote posthoc alternate asconfirmed.

Oracletrendcards intentionallyprovide qualitativegoldmeaning: rendering/instruction-following only, notnumericreasoning/movement/embedding ability. Confirmation signedchanges semanticG1/G2/G3=17/34/4of72; endpoints37/37/8of72. NoG3caps on anylevel. Numericalprocessing/outputfollowing remainweak evenwithdeltas; endpointsnotconsistentlyworse, so donotblame solelysubtraction. These are NOTtrainedMLPQA/classification results. No readerfacts/numericstats permitted in actualembeddinginput.

Scoringtransparency: interruptedoriginalhost41036 at448saved screenresponses because scorer omitted predefinedup/down/steady semantics. Archivedoriginalprotocol/code/scores; retainedallresponse text/tokens/prompts, correctedsemantics vsformatcompliance BEFOREwinner/confirmation, resumed23362. Primaryselectionuses usable(facts+format)accuracy; exploratoryamendment explicitlydisclosed, notblindpreregistration. Posthocclauseaudit separate, neverchangesprimaryresponses/scores/choices.5controlledscorertests+2clauseaudittests passed;1134canonicalrenderingsprechecked. Savedprompts/tokens/scores, choices, sourcehashes, old448responses andfreshrawintervals independentlyreplayed.

All378histories outside fixed3000Training budget and raw-overlap-disjoint from recordedpriorreader intervals; fullinventorystillcontains them, so futurefull-trainingexport mustaccountforreservation. Existing full/budgetQAfiles untouched. selected_wording.json records workingrecipe and G3phrasinguncertainty; datasetsnotrewritten, budget/input/loss/scalingpreflights stilltocompletebeforeoptimizer. Investigationcomplete; noautomatictraining, furtherwordingsweep, thinking/modelchange/promotion/push. Earlier RUNNING and wordingrecommendation notes below superseded.

## TEMPORAL TEAM WORDING INVESTIGATION COMPLETE — 29 October; NO MLP TRAINING

User authorized QA wording investigation. Hostsession97908 exit0;144fixed Training-only greedy non-thinking Qwen1.7B generations complete:36screen histories x2packages +72separate confirmation using only the screen-selected package. Read V2_TEMPORAL_TEAM_WORDING_RESULTS.md, notebook57. Output outputs/alignment/alignment-v2-temporal-team-wording-2026-10-29 contains lockedprotocol/requests/cases/answers/selection/results/completion_verification/selected_wording.json. No extra generation, prompt/parser retuning or automatictraining.

Screen selected clauses_explicit_qa: factualclaimF140.74% vs table_original_qa34.72%; both12/36fullycorrect. Comparison changes numerical presentation, quantitynames and questionphrasing together; identical underlyingfacts/answergrammar. Confirmation total20/72fullycorrect, strictcanonical6/72, macroclaimF132.87%. G1movement6/24(25%), G2relations14/24(58.33%), G3temporal0/24fullycorrect (partialclaimF115.28%). All13confirmationcaps wereG3. Model often outputs calculations, ignores unchanged thresholds, reverses directions or copies wrong endpoints; targetgoldmax66tokens but generatedcap128. Posthoc completed single-distanceG3endpointquotes21/33match requestedsource quantity/window. Conservative fixedparser may miss paraphrases;144token/prompt/score replays,screenchoice/sourcehashes/originalweights verified;4meaningful parser tests and108canonicaltarget checks passed.

Workingchoice is explicit first-to-last-within-window questions with named team centres. This is PROVISIONAL, not reliable reader validation, not new embedding-QA/classification evidence, and not proof MLP training cannot work. Answer-vocabulary alternatives/compactstructured targets were NOT compared. selected_wording.json stores question examples, existing canonical answers unchanged. Full/budgetdatasets NOT rewritten, wording_finalized=false, optimizerbudget unlocked. No arbitrary90%gate or model switch introduced. Future compact-answer test would be a separately declared follow-up, not a demonstrated winner. No Validation/Testing, downloads, encoderinference, MLP/optimizer/training/promotion/push. No automatic continuation. Previous 'RUNNING'/'reader not run' notes below describe historical preparation.

## EXPANDED TEMPORAL TEAM DATASETS READY — 29 October; NO TRAINING

User requested new-representation Training/Validation data and budget comparison. Read V2_TEMPORAL_TEAM_DATASETS.md, notebook56, configs/alignment_v2_temporal_team_inventory.json. New source src.data.temporal_team_inventory and saved-only audit src.evaluation.temporal_team_inventory_audit. Full eligible inventory:86300TrainingQA from5815unique histories,27130ValidationQA from1831histories. All5923Training source intervals accounted for:5815data+108reserved Training-only reader histories. All1831Validation intervals covered. Whole-game splits unchanged; no Testingtracking/activitylabelselection. Multiple questions per history; QA count is not independent scene count.

Separate nested budget3000files contain3000Training/750Validation QA,1000/250 perG1/G2/G3,oneuniquehistoryperquestion,retain allinitial1800/450draft questions with identical fields/answers. Counts match finalV1/V2 only; observations, token/answer lengths and3-vs5stage curricula differ, so NOT equalcompute or representation-only causal comparison. Both versions share one frozen9x96feature cache. Initial pool/QA artifacts untouched. Outputs outputs/alignment/alignment-v2-temporal-team-inventory-2026-10-29 include compressedfull/budgetQA,scenes,inventory,readerreservation,receipt,verification,sourcehashes; cache under outputs/checkpoints/alignment/same-name/features.pt. Source and cache hashes, allnumericclaims, nestedsets, originaldrafts, group equations and2250reusedcontexts verified;6unitchecks pass. Datasetwording/thresholds remain draft; richG3eligibility intentionallyrequiresvaryingtrends. No scaler fitted, no MLP/LLM/optimizer or newclassification.

Next remains bounded Training-only wording investigation using original reserved36screen cases x2formats +72newconfirmation onlyselectedformat (144cap), when requested. No new reader or training launched. Fullinventory natural pattern frequencies are NOT automatically a locked training distribution; balance/sceneweights/lossweights and measuredruntimebudget still tofix. Old600/module/14400update figures are historical provisional illustrations superseded by available inventory, NOT optimizer authorization. Originalencoder277/alignment-onlyV2 remain alignment starts; never use activity-adapted copies. No Testing/download/thinking/automaticrun/promotion/push.

## TEMPORAL TEAM PREPARATION COMPLETE — 29 October; NO TRAINING/READER RUN

User requested team pooling and QA preparation before training. Read V2_TEMPORAL_TEAM_PREPARATION.md, notebook55, config alignment_v2_temporal_team_preparation.json. Source module src.data.temporal_team used raw audited non-activity-selected stable51-frame intervals, Training/Validation only;5923/1831candidates. Three overlappingH10windows0..27/12..39/21..48,17unique observed timestamps. Original frozen encoder277 CPU inference, contextual offense sum/defense sum/separateBall per window,9x96cached vectors; no MLP/LLM/optimizer.2358unique intervals:1800TrainQA+450ValQA+108Training-only reader cases. G1/G2/G3 each600Train/150Val,6families each. Rich targets retain chronological window trends; no activity/possession/individual receiving-player labels.

Output outputs/alignment/alignment-v2-temporal-team-preparation-2026-10-29 includes QA JSONL, scenes, inventory, unrun reader cases/requests, embedding layout, receipt/verification/source hashes. Separate feature cache under outputs/checkpoints/alignment/same-name/features.pt. Scalar replay verifies5109claims; permutation maxdelta1.91e-6;4meaningful unit tests pass. Targetfloat64/float32 categories match; draft thresholds/wording NOT finalized. AllselectedBall detectionflagsfalse; answers describe provided trajectories, not verified motion. Mean offense/defense sum norms43.31/51.19 versus individual11.28; NO scaling applied, review before warm-start optimizer. New intervals disjoint within preparation; prior-reader source overlap audited separately, not independent benchmark.

Next is reviewing examples and the bounded Training-only wording screen/confirmation when requested.36screen cases x2formats +72newconfirm with selectedformat =144generationcap. reader_requests contains both unrun confirmation alternatives; NEVER run both. No Qwen inference, backward/gradient check, training, activity evaluation, Testing, download or automation occurred in this preparation. Main temporal4-arm training schedule remains unlocked/unlaunched. Earlier design-only plan now has completed preparation but its other steps remain future. Supervised study below is complete; never use its task-tuned copies as alignment starts.

## V2 SUPERVISED STUDY COMPLETE — 29 October

User resumed joint; host session65876 exited0. All four independent full565Training/184Validation branches complete, saved predictions/selection/patience replayed. Validation balanced accuracy: head_only68.96% (selected5/stopped13), mlp_head66.25% (1/9), encoder_head67.83% (5/13), joint62.35% (1/9,639updates). Joint resumed exactly at update20, no completed branch repeated. Joint picks recall85.93%, handoff38.78%; -6.61pp versus head-only. No adaptation branch beat head-only in this one-seed, reused-Validation development study. Do not compare directly to earlier140label60.71% or claim model-size causality.

Report V2_SUPERVISED_FINETUNING_RESULTS.md, notebook54 and saved learning_curves.png. complete.json, completion_verification.json and pause.json status=complete under outputs/classification/activity-v2-supervised-finetuning-2026-10-28. Independent audit verifies all original starts, shared Training scaling, optimizer counters/shuffle, frozen components and source hashes. Original alignment/encoder checkpoints and immutable joint pause backup preserved. No Testing/download/thinking/promotion/push. No further training queued. Temporal/team plan remains UNLAUNCHED and separate; start it from original encoder277/alignment-onlyV2, never these all-label task-tuned copies. Historical pause/running notes below are superseded.

## NEXT SESSION: TEMPORAL TEAM PLAN FOR29OCTOBER — design only

User requested documenting tomorrow's experiment; NO new training/inference or automatic run started. Read V2_TEMPORAL_TEAM_TOMORROW_PLAN.md and configs/alignment_v2_temporal_team_plan.json (NOT executable), notebook53. This supersedes earlier static/fresh-only team-pooling suggestions. The completed V2 and layer-study findings remain unchanged.

Includes all3agreed ideas: three observed windows, NETS-style team sums+separate Ball, and richer temporal descriptions. Frozen epoch277encoder/Transformer and frozen1.7B non-thinking; retain final-layer28 last-input readout. Same96→512→2048MLP architecture: group sums remain96wide,9tokens across3windows. Individual replay uses original individual-token inputs.

Three main arms: A copyV2+all3000oldQA+cumulativegroups; B sameV2start+groups only (inherits oldtraining); C freshseed42+groups only (genuinelygroup-only). D collapsed-time control matched toB, sameobservations/newQA but3aggregatedgroupvectors. Explicitly separate this control's extra cost from the three main arms. Do NOT confuse warm group-only with fresh group-only.

Tomorrow first: source/window+target audit, bounded Training-only wording/presentation screen/confirmation, then non-optimizer gradient/memory/shape checks and LOCK exact executable schedule before optimizer. Proposed3overlappingH10windows need real longer observations; existingH10records alone do not supply them. Use observedframes only, stableIDs/roles, no activity-informed QA selection or label leakage. Named-player/possession claims unsupported by pooledinputs prohibited. No numerical/statistical answer hints in primary embedding inputs.

Counts600Train/150Val pernewmodule G1/G2/G3 and4epochs/module are PROVISIONAL pending data/cost audit. Illustrative4arms total14400updates/93600questionpresentations, not promised one-day runtime. LR/lossweighting/etc not yet locked; no2epochoptimizerpilot. Alloldquestions retained forA, groupedexposurematchedacrossarms. Same140labelsubsets42/7/123 and184Val scenes foractivity if contextcoverage permits; commonintersection/recomputecontrols ifnot. Original60.71%V2anchor has shortercontext, not matchedcausalbaseline. No newTesting/download/thinking/encoderfinetune/promotion/push. No automation scheduled; resume only on user request.


## V2 LAYER READOUT COMPARISON COMPLETE — point2

User authorized testing point2 (which LLM layer). Run activity-v2-layer-readouts-2026-10-28, GPU session87650 exit0. No alignment retraining; stage5 V2 MLP, original encoder and1.7B frozen, same non-thinking11object prefix. Last input position after blocks14/21/28; same frozen final RMSNorm applied to intermediate states, final normalized once.2048dimensions each. Recomputed final features exactly match original (maxdelta0); three original final-layer heads reused, six new full intermediate heads fitted using identical initial heads/batches/140label subsets/eight epochs144updates.

Training-only leave-one-game-out CV across6games on selected140labels per seed:54foldheads; chose layer21 for42/7/123 before candidate Validation scoring. Validation BACC means±subsetSD: layer14 57.15±7.62%,layer21 57.61±8.90%,original layer28 60.71±8.03%. Training-selected procedure57.61%, -3.09pp vsfixed final. Both intermediates below original on ALL3subsets. No demonstrated readout gain; keep existing final-layer reference, no model promotion or best-Validation layer choice. Only3depths/one norm convention tested, not proof all other readouts fail.

Report V2_LAYER_READOUT_RESULTS.md; notebook52 saved-only plus HTML. All9full/54CV predictions/metrics replayed; independent summaries/scalers/fold coverage/choices checked;2meaningful unit tests and original-head replay passed. New source/config archived with hashes; V1/V2 original checkpoints and sources unchanged. No Testing/download/thinking/temporal/teaminput change/automatic continuation. Points1and3 (temporal inputs/richer supervision) remain future design, not launched.



## Methodology reread / team-pooling retry discussed

After V2 completion, user requested rereading NETS/SensorLLM and considering team pooling before thinking. See V2_TEAM_POOLING_METHOD_REVIEW.md. Research/design only; no new training authorized/launched by this note. Clarifications: V2 classifiers distinguish provider picks (includes pick-and-pop) versus handoffs; no other class. Team-pooling readouts existed, but no team-pooled Qwen input alignment was trained. Official SensorLLM default task-aware command leaves projector trainable with head; current V2 head-only is a controlled local variant. Recommended next design keeps1.7B/non-thinking, separate fresh shared projector, contextual offense sum/defense sum/Ball as3named tokens; retain individual QA on individual inputs and add group QA on pooled inputs. Budgets and inventory still to lock. Statistical text and task-aware adaptation are separate controls, not implicit changes. V3 thinking remains deferred.

## V2 COMPLETE — 28 October 2026; ALL FIVE STAGES + CLASSIFICATION

User returned and explicitly resumed. Session52239 completed exit0 after exact
checkpoint recovery: interrupted stage4epoch2 Validation repeated, no completed
training updates repeated. All5700alignment updates/22epochs and27classifier
heads complete. All5fixed final checkpoints, QA/control predictions and27head
predictions/metrics replay verified. Sources and V1 originals preserved.

Primary Validation BACC mean±label-subset SD: V2scope3 57.80±7.05%,scope4
58.17±7.41%,scope5 60.71±8.03%; matching0.6B 59.13±1.31%,56.72±3.14%,
58.17±2.53%. Differences -1.33/+1.45/+2.53pp. Fullscope wins2/3paired subsets,
with substantial variability; no general larger-model or significance claim.
V2 final generated QA x66%,y76.67%,pair40.67%,Ball58.67%,playerBall36.67%;
playerBall choice39.33%. Ball-stage fixed final Ball58%. Better activity mean
does not establish reliable relationship QA. Geometry control72.83% remains higher.

Read V2_INCREMENTAL_RESULTS.md and notebook51. Complete receipt:
outputs/alignment/alignment-v2-cumulative-qwen1.7b-nonthinking-2026-10-28/complete.json.
Training/classification finished; no process or automatic continuation remains.
Thinking stays future V3; no Testing/download/promotion/push. Historical pause,
reader holds and running notes below are superseded. Original pause backup kept.


## V2 PAUSED BY USER — 28 October 2026; SAFE SHUTDOWN

User explicitly requested stopping to go home/turn off machine and resume later.
Training session45696 STOPPED via SIGINT,exit130; no training process/automatic
continuation remains. Do NOT resume until the user returns and requests it.
Full previous five-stage non-thinking training/classification authorization remains
for later continuation. Thinking remains V3. Current run/counters saved to disk.

Verified3900/5700updates: stages1/2/3 complete (900+1200+1200), stage4(Ball)epoch2
Training completed at600/1200stageupdates. Stage4epoch2 Validation was interrupted;
no epoch2_evaluation.json exists. Resume repeats only that evaluation, not training
updates. Then600morestage4updates,1200stage5updates,and matched classification.
No V2 classification yet. Latest COMPLETE stage4 Val is epoch1:Ball52.67%,x68%,
y72.67%,pair38%. Do not label these epoch2/final results.

Run:alignment-v2-cumulative-qwen1.7b-nonthinking-2026-10-28. Main recovery:
outputs/checkpoints/alignment/<run>/stage4/last.pt. Immutable extra backup same
folder paused-stage4-epoch2-update600.pt. SHA256:
63455e472a2a5add2539f399e52b45e1ccf1f43c33265ca3df558f5e2dd676e8.
Finite MLP, all4AdamW steps600, saved moments, shuffle/order verified. next_position
2400=len(order). All hashed sources/configs/data and V1 originals unchanged.
Pause receipt:outputs/alignment/<run>/pause.json. Guide:V2_RESUME.md.

On explicit resume: verify pause/checkpoint/source hashes, update pause.json
status to resumed, then hostGPU command:
.venv/bin/python -m src.training.alignment_v2_cumulative --train --resume
Do not edit hashed core code/config/dependencies before resume; no fresh restart,
no V1 warm start, no repeated completed stages. Runner restores optimizer/order/
shuffle and continues all5stages plus classification. No new download required.
Notebook51/reportV2_INCREMENTAL_RESULTS.md show pause; pause.json is authoritative.
No Testing/thinking/V3/modelpromotion/push; original checkpoints preserved.


## FULL V2 NON-THINKING CURRICULUM AUTHORIZED/RUNNING — 28 October 2026

User explicitly corrected scope: train ALL movements incrementally like0.6B,
then compare classification. Thinking mode is V3. This supersedes the reader-gated
hold, x-only proposal, and suggestions to move to4B. No more permission/reader
checks are needed to proceed through the five fixed stages despite weak QA.
Current locked config:configs/alignment_v2_cumulative_1_7b.json. Main runner:
src/training/alignment_v2_cumulative.py --train (host session45696 ACTIVE).

Installed pinnedQwen3-1.7B revision70d244cc86ccca08cf5af4e1e306ecf908b1ad5e,
float32/eager,thinkingOFF,word+EOS answers,original encoder277 frozen. NEW seed42
96→512→2048 MLP1,100,288params; never load learned V1 weights. Stage1 fresh only;
all later stages continue prior fixed final weights with NEW AdamW per stage.
x600/150QA,6epochs,batch4,lr1e-4,900updates; addy1200/300,4epochs,batch4,lr5e-5,
1200; addpairs1800/450,4epochs,batch6,lr5e-5,1200; addBall2400/600,4epochs,batch8,
lr1e-5,1200; addplayerBall3000/750,4epochs,batch10,lr1e-5,1200. Micro1,wd.01,
clip1,seed42 throughout.5700totalupdates,22epochs,all37200questionpresentations.
All earlier questions retained, once per epoch; two/family per mixed batch (x-only
four). Source selections/questions/donors exactly match V1 at all matching scopes.
No QA quality gates, early stopping or Validation best-epoch selection. Only
execution/data/nonfinite faults stop this explicitly authorized full experiment.

Full3750Training/Validation histories/float32 targets audited; frozenencoder features
cached. First-stage initial Validation x50/150=33.33%; first125updates complete,
Training onlineNLL1.93→1.07. Results pending. ActualMPS batched-vs-single generation
checked; CPU left-padding generation and exact whole-scope replay tests passed.
Answer-only vocabulary logits equal native masked loss/gradients (prior realMPS
check) and CPU padding/gradient unit test passed. No prefix/answer hints or reasoning
cache. Locked protocol/code/source snapshots under outputs/alignment/alignment-v2-
cumulative-qwen1.7b-nonthinking-2026-10-28. Recovery last.pt saved every25updates;
use --train --resume after verifying process ended, never overwrite/restart completed
stages. Recovery restores optimizer, batch order/position and shuffle state.

After ALL stages, the same driver runs activity_v2_cumulative.py: freeze all
backbones/MLP, train onlyheads at scopes3/4/5, same140-label subsets42/7/123,
8epochs/144updates,own selected-Training scaling,Adam/L2/clipping/batches/initRULE.
Qwen_last2048 and before/afterpool6144 widths differ from0.6B1024/3072; cannot use
identical head tensors or claim pure model-size causality. Same explicit11object
Ball input/order; compare scope3→V1original,scope4→V1Ball,scope5→V1playerBall,
reusing prior completed0.6B reports. All3 scopes included regardless of QA score.
No new label fractions, no Testing, no downloads, no thinking/V3 or promotion/push.
Report V2_INCREMENTAL_RESULTS.md (saved-only generator alignment_v2_cumulative_report),
notebook51 being prepared. Continue authorized run through classification/reporting;
do not stop after x or at a low QA heuristic score. All originals preserved.


## V2 reader review COMPLETE; MLP training ON HOLD — 28 October 2026

User requested starting fresh-MLP training. We ran planned reader and non-training
gradient preflights first; reader failed. User explicitly selected "Review the
reader first (recommended)" instead of overriding the gate. No optimizer steps
or actual MLP training occurred. No automatic training or other-model download.

Pinned installedQwen3-1.7B,float32/eager,non-thinking word interface. Initial fixed
Training-only54screen+90confirmation cases: generated x5/15(33.33%),y5/15(33.33%),
pair0/15,Ball15/30(50%),playerBall0/15. Strict90%overall-per-family/80%per-class
heuristic failed. Reader review: exact-word copy7/7; simple synthetic controls18;
max32 on same90 did not improve strict scores (pair14/15capped,playerBall13/15).
Word+EOS likelihood: x33.33%,y33.33%,pair40%,Ball50%,playerBall53.33%. Not solely
formatting, and not a proof1.7B cannot support embedding training or other modes.

One FINAL locked paired endpoint-vs-calculated-delta test used90NEW Training IDs,
excluding earlier144,32tokens/same system/question. Endpoint x33.33%,y40%,pair0,
Ball50%,playerBall0. Delta x33.33%,y66.67%,pair0,Ball66.67%,playerBall0. Neither
format passed; all20direction-family unchanged cases missed even with delta.
Delta is privileged computed text, never supplied to embedding training. No broad
thinking sweep, sampling search or extra prompt search followed.234unique real
Training histories plus25synthetic controls; reused confirmations not independent
experiments. Same Training games/possible nearby windows, not a benchmark.

Real gradient/memory preflight PASSED: fresh seed42 96→512→2048 MLP1,100,288params,
no learned V1 weights. One/two-object gradients through frozenQwen reached MLP
and both vectors; initial parameters unchanged,0optimizersteps. Native loss vs
answer-token-only logits delta1.95e-7; max MLPgradient delta4.81e-7. Sampled driver
allocation up to8.20GB, not a continuous peak; original encoder/Qwen/V1 untouched.
CPU native-loss/gradient/padding equivalence unit test passed. Fresh initial-only
checkpoint retained under ignored gradient-preflight folder; NOT learned weights.

Report V2_READER_PREFLIGHT.md, notebook50; source/metric verification under
outputs/alignment/alignment-v2-qwen1.7b-{reader,reader-review,reader-delta,gradient-
preflight}-2026-10-28/. Source snapshots and exact outputs preserved. Prepared
configs/alignment_v2_player_x_1_7b.json: full600Train/150Val xQA,6fixedepochs,
900updates,batch4/micro1,AdamWlr1e-4/wd.01/clip1, but NOT executed; full training
runner still pending model/interface selection. Do not mistake preflight gradients
or random initial checkpoint for trained V2. Sessions25527/79478/7431/48483 exit0.
No Testing/Validation QA inference/activity/newdownload/V2optimizer/promotion/push.
Next recommendation: review model/interface selection (planned4B-Instruct reader
is a candidate; not installed/authorized automatically). Training remains on hold.


## Qwen3-1.7B setup COMPLETE; STOP HERE — 28 October 2026

User authorized installation only and explicitly deferred next steps until later.
Qwen/Qwen3-1.7B revision70d244cc86ccca08cf5af4e1e306ecf908b1ad5e is locally installed,
verified against both weight shards' HF size/SHA256 metadata, and successfully
loaded frozen/eval on hostMPS in float32/eager. Hidden2048,parameters1,720,574,976.
Separate config:configs/language_model_v2_qwen3_1_7b.json. Local-only loader:
src.models.language_v2.load_frozen_v2_language(root,device='mps'). V1 config and
original encoder/MLP hashes unchanged. Do not replace configs/language_model.json.

Setup receipt:outputs/llm_setup/qwen3-1.7b-2026-10-28/setup.json; guide:
QWEN3_1_7B_SETUP.md. Both chat templates tokenized only: ZERO forward passes,
generated answers, reader-screen cases, projector initializations, gradients,
optimizer steps or Training/Validation/Testing evaluation. No model service active.
Qwen1.7 is installed for the next V2 steps; final backbone/interface/precision
selection remains pending the planned Training-only screen. No gradient-memory
feasibility claim yet. Fresh V2 MLP must be newly initialized, never warm-start V1.

Session40892 interrupted cleanly(exit130) when initial Xet transfer stalled;
fixed env flags before Hub import, resumed pinned files viaHTTP on session1683,
completed exit0 in565.70s (excluding initial attempt). One HTTP timeout
resumed automatically; final integrity/load/freeze/preservation checks passed.
No next reader, training, download or automatic continuation is queued. Stop after
this setup as user requested; resume next steps only on a new user instruction.


## Stage2 activity comparison INCLUDED — 28 October 2026

User explicitly requested including stage2 after clarifying that stage1 already
adds Ball x/y QA and stage2 adds player–Ball distance QA. This supersedes the
initial QA-gated exclusion for ACTIVITY evaluation only; QA review failure stays.
New src/evaluation/activity_ball_stage2.py --fit completed,host session99794exit0.
No alignment/encoder/MLP/Qwen updates. Reused original/stage1 features and18head
fits exactly; only stage2 extraction and9heads added (3readouts×3subsetseeds).
Same explicit Ball input/order,140-label subsets42/7/123, identical initial heads,
batches, own Training-only scaling,8epochs/144updates; no Validation selection.

Primary Validation BACC mean±subsetSD: originalV1+Ball59.13±1.31%, stage1+Ball
56.72±3.14%, stage2+Ball58.17±2.53%. Stage2 seeds42/7/123:60.98/57.46/56.07%.
Stage2 beats stage1 on all3 subsets (+1.45pp mean), but only1of3 beats original
V1 (-0.96pp mean); no demonstrated mean activity gain over original V1. Historical
10-player V1 reference63.42%, geometry72.83%,movement+ball57.81% remain unchanged.
Before/after-Qwen pooled head means stage2:57.15/50.20%; readout/capacity caveats
unchanged. These are label-subset seeds, not3MLPinitializations or a new benchmark.

Full merged comparison lives under outputs/classification/ and ignored checkpoint
folders named alignment-v1-ball-old-interface-2026-10-28-with-stage2. Earlier two-
checkpoint comparison and all QA/checkpoints preserved unchanged. Report generator
prefers merged results automatically; V1_BALL_EXTENSION_RESULTS.md/notebook49 show
all three checkpoints. Saved-metric replay verifies27heads and exact reuse of18old
heads/features/scaling/batches/initials. Source hash/selection/frozen checks passed.
No Testing/downloads/V2/promotion/push or additional training queued.


## V1 cumulative Ball extension COMPLETE — 28 October 2026

User authorized execution and reporting. Both full cumulative stages completed,
4 fixed epochs/1200 updates each; no pilot, no Validation-selected checkpoint.
Original encoder277/Qwen0.6B frozen; only separate MLP copies learned. Original
V1 prompts/questions/targets/donors preserved exactly; old interface/thinking OFF.
Stage1: all1800old+600Ball,2400Train/600Val,batch8/micro1. 2525.33s (42.1min).
Generated Validation Ball52/150(34.67%)→82/150(54.67%); x97→102(68%), y105→113
(75.33%), pair63→64(42.67%). Choice Ball82,x103,y113,pair64. Ball zero50/150,
contrast34/150. Stage1 QA review PASSED; original source scores reproduced exactly.
Stage2: accepted stage1 copy, retain all2400+600player–Ball,3000Train/750Val,
batch10/micro1.3239.19s(54.0min). Final generation x101/150(67.33%),y117(78%),
pair71(47.33%),Ball83(55.33%),playerBall64(42.67%) vs51(34%) initially. Choice
playerBall63(42%). PlayerBall zero50/150,contrast37/150; old retention PASSED,
but new gain8.67pp and advantage over zero9.33pp are below declared10pp criteria.
Stage2 review FAILED these development heuristics; no extra epochs/earlier selection.

Conditional classification used accepted stage1 and ORIGINAL V1, both with exact
same explicit A1–A5/D1–D5/Ball input/order. Unaccepted stage2 excluded; QA still
fully reported. Frozen encoder/MLP/Qwen; only heads learn. Exact140-label subsets
42/7/123, original head tensors, own selected-Training scaling,8epochs/144updates.
Primary Validation BACC mean±subsetSD: originalV1+Ball59.13±1.31% (57.66/59.59/
60.14),stage1+Ball56.72±3.14% (59.60/57.18/53.38): -2.41pp mean, improvement
only1of3 subsets. Historical10-player V1 head-only63.42%, same-subset geometry
72.83%,movement+ball57.81%; baseline fitting procedures differ. Before/after-Qwen
pooled head means original56.35/51.28%,stage1 55.88/52.89%;3072-wide pooled heads
vs1024primary, not an information-loss proof. Better Ball QA gave no activity gain.
Keep original V1 as research reference; neither new checkpoint replaces it.

Read V1_BALL_EXTENSION_RESULTS.md and notebook49. Outputs under alignment and
classification/alignment-v1-ball-old-interface-2026-10-28; separate ignored weights.
Both stages' full source-coordinate/float32 targets, counts, exact replay, closed
contrasting cycles, masks/names/gradients/frozen/original hashes checked. Final
checkpoints reloaded; AdamW all4MLP tensors exactly1200steps/stage. All saved QA
predictions/controls and all18heads' predictions/metrics independently replayed.
27 meaningful unit checks passed; runtime/config/test sources archived with hashes
and execution metadata. Notebook static and full read-only HTML export passed (session88705 exit0).
Sessions12807/66165/40524 exited0. No Testing/downloads/thinking/V2/promotion/push,
no automatic training/reader/classification queued. V2 fresh-MLP plan remains future.


## CURRENT plan for tomorrow, 28 October — full cumulative V1 ball extension

User explicitly rejected the separate two-epoch pilot. Do NOT run the earlier
450-old/150-new subset or any preliminary optimizer phase. Follow V1's original
cumulative approach: ALL existing questions plus new questions, mixed in every
epoch. Current files: V1_BALL_CONTINUATION_PLAN.md and
configs/alignment_v1_ball_old_interface_plan.json; notebook47 is read-only.

After non-training implementation/preflight, stage1 copies ORIGINAL V1 MLP and
trains all1800old+600Ball x/y QA:2400Train/600Val,4fixedepochs,1200updates,
effective batch8/micro1 with2player-x+2player-y+2player-pair+2Ball per batch.
Stage2 starts accepted stage1 and retains all2400QA while adding600player–ball:
3000Train/750Val,4fixedepochs/1200updates,batch10/micro1,2perfamily. Every example
once/epoch. Fresh AdamW per stage,lr1e-5,wd.01,clip1,seed42; fixed final epoch,
no Validation best-epoch choice. Preserve old questions/targets/donor history IDs.
Original encoder277/Qwen remain frozen; only separate MLP copies learn.

Keep original non-thinking interface and word answers. No reasoning or A/B/C
training. Old-interface numerical-text checks failed, so success remains an
empirical embedding-training hypothesis; do not assign thinking95.8/90percent
scores to this interface. Monitor old/new QA and matched/zero/contrasting controls
before/after, with per-family retention each epoch. Review final stage1 before
stage2; no automatic unrelated branch if results fail.

Then compare classifier-only activity performance using exact existing140-label
subsets/seeds42/7/123 and frozen-head procedure, same explicit Ball input/order
for V1/stage1/stage2; retain old10-player V1 reference and movement+ball/geometry
controls. No activity/future metadata in QA. No Testing, downloads, extra label
sweeps, proximity/temporal training, thinking branch, model promotion or push.
Original checkpoints preserved. Training runner still to implement; no training
or automatic execution scheduled by this plan update. Earlier pilot and thinking
proposals below are historical and superseded by this clarification.




## V2 plan prepared — after V1 review; NEW independently initialized MLP

User confirmed V1 is an extension and V2 trains a NEW MLP for a selected larger
backbone. Current separate V2 plan: V2_TRAINING_PLAN.md and
configs/alignment_v2_training_plan.json, read-only notebook48. Tomorrow's V1
cumulative old-interface plan remains unchanged and comes first.

After V1 extension/classification is concluded and reviewed, screen1.7B first,
then4B-Instruct-2507 only if needed, using fixed Training facts/questions and
separate Training confirmation, declared decoding/seeds/accuracy/latency/memory.
No larger model is selected/downloaded yet; no automatic execution scheduled.
Prefer a reliable feasible short-answer reader, not forced long thinking. If no
candidate passes, review selection before committing to alignment.

Primary V2 MLP starts FRESH with seed42; do NOT load learned V1 weights, even
partially. Original frozen epoch277encoder reused; selected LLM frozen. MLP
96->512->selected hidden width (expected2048or2560), shared separately per object.
Define/pin interface/tokenizer/revision and check input-gradient memory first.
Non-training preflight only, no separate two-epoch pilot. Reuse same QA scope/sets
as V1, all earlier questions retained at each incremental stage.

Reference curriculum matches actual V1 lineage: x600QA/6epochs/batch4/900updates/
lr1e-4; add y=>1200QA/4epochs/batch4/1200updates/lr5e-5; add pair=>1800QA/
4epochs/batch6/1200updates/lr5e-5; addBall=>2400QA/4epochs/batch8/1200updates/
lr1e-5; addplayerBall=>3000QA/4epochs/batch10/1200updates/lr1e-5. Total5700
reference updates. Fresh optimizer per stage, weights continue accepted V2 stage,
NOT reinitialized after first. Budgets provisional until model/resource selection,
then lock before optimizer run; no Validation best-epoch tuning.

Classify with frozen encoder/MLP/LLM and matched existing140-label subsets/seeds,
head procedure, Ball access/order and movement+ball/geometry/before-after probes.
Compare matching completed QA scope if V1 stopped early. QA gains are not activity
benefit; different widths/capacity/post-training mean no pure model-size claim.
No Testing/activity leakage in QA, advanced temporal/proximity stage, special-token
training, partial V1 warm start, task-aware MLP adaptation, or extra sweep queued.
This replaces earlier same-backbone/thinking-bridge V2 proposals, preserving their
measured findings. No new inference/training/download occurred in preparing it.


## V2 literature review — 27 October 2026; future recommendation only

Read V2_INTERFACE_MODEL_RESEARCH.md for primary sources and the recommendation.
SensorLLM/current classification uses input hidden states, not generated thinking;
prompt changes can alter features, but long generation does not automatically
improve that classifier. Earlier failed V1 thinking switch was QA, not a new-
interface classification score. Prefer screening1.7B short-answer text first,
then4B-Instruct-2507 if needed, before committing to thinking-only retraining.
This is not proof larger models improve our task. Larger models require a model-
specific connector (hidden widths1024/2048/2560), not unchanged V1 weights. Keep
same scenes/labels/ball access and compare before/after-LLM features later.
No downloads/inference/training launched by this review. CURRENT tomorrow plan
remains full cumulative V1 old-interface training; this note does not supersede it.


## Ball relationship text checks and V2 design — 27 October 2026

Completed Training-only text checks: thinking mode gave23/24Ball-direction and
27/30player–ball-distance answers on54new histories; unchanged short-answer mode
failed. See BALL_RELATIONSHIP_V2_PLAN.md, configs/alignment_ball_v2_plan.json and
read-only notebook46. Proposed sequence: small Ball-interface pilot, then Ball
movement plus old replay, then player–ball QA plus all replay. Only a copied
original V1 MLP would learn; encoder/Qwen stay frozen. Thinking bridge/preflight
still need implementation and verification. No MLP training, Testing, download or
automatic continuation launched. Full limitations and exact budgets in the plan.


## Next-chat handoff: V2 plan documented — 27 October 2026

User asked to document the agreed next step before opening a new chat. Notebook
`notebooks/movement_pretraining.py`, section 45, explains the evidence, reasons,
initialization, illustrative distance calculation and staged plan. Documentation
only: no new training, inference, download or Testing evaluation was launched.

Planned first V2 initializes a SEPARATE MLP copy from ORIGINAL V1 alignment
parameters, with original epoch-277 movement encoder and Qwen3-0.6B frozen.
Do not initialize from activity-tuned encoders/connectors. Preserve V1. Replay old
player movement QA alongside proposed explicit ball/temporal relationship QA;
monitor old/new Validation performance for forgetting. Separate named embeddings
remain the intended representation; precise Ball-token format, QA mixture,
budget and selection rules still need specification. Random-start V2 is a later
possible control, not the immediate task. Methodology remains changeable.

NEXT: design a small question set and calculate complete real TRAINING examples
using only encoder-observed histories, then test frozen Qwen with explicit text
facts and the same questions BEFORE deciding a bounded V2 training specification.
Use coordinate descriptions, explicit ambiguity rules and extrapolation awareness;
nearest-ball-player changes do not prove possession/pass/handoff. No activity
names/participant metadata or future-frame leakage into alignment targets.
Compare later V1/V2 with the same activity scenes/label budgets/head procedure,
same-ball-input movement controls and before/after-Qwen representations. Preserve
frozen encoder+V1 MLP+Qwen, classifier-only low-label reference. Order augmentation
is a separate arm. Better QA alone does not prove activity benefit. Validation is
reused development data; no new Testing, V2 run or larger download is queued.
Completed results remain in ACTIVITY_DIAGNOSIS_SEQUENCE.md and notebook 41–44.

## Diagnostic sequence COMPLETE — 26 October 2026

User authorized the recommended sequence and autonomous completion. All18new
reduced-label MLP/head runs completed(session30370exit0,2807.27s), plus12matched
frozen-stage probes,24hashselecteddisagreementplots, boundedtrackingqualitycheck,
18posthocmatchedhead-onlycontrols and6representativeCPU/MPSheadreplays. NoTesting,
V2/newdownload/directactivitygeneration orautomaticpromotion/continuation.
Read ACTIVITY_DIAGNOSIS_SEQUENCE.md,notebook41–44 and outputs/classification/
activity-diagnosis-sequence-2026-10-25/summary.json. Alloriginalweights preserved.

Bottleneck rawteam-sum BACC encoder69.41→MLP71.36→Qwen62.74; PCA32
68.95→67.75→60.15. Qwenlast60.33(PCA59.95). SameTraining-gameCVpenaltyrule.
Shows reducedlinearaccessibility, not irreversibleinformationloss or proven single
cause. Geometrywithball81.19 vswithout66.64 (PCA79.06/67.93). All184Val rawball
xy/flags matchedprepared exactly:1840ballflags0(documentedasextrapolated), flag
constant acrossgroups; providerpredError groupmeans1.52/1.78/1.71/1.56ft, not
measuredgroundtrutherror and no clear qualitycause forlanguagegap. Playerdetected
fractions96.8–99.0%. No newdatafiltering orglobalall-gameaudit.

Nested58/140/281labelscenes;3LABELsubsetseeds42/7/123,model/head/shuffleinit42.
Eightfixedepochs64/144/288updates, originalencoder/Qwenfrozen; noValforselection.
EachbranchselectedTraining-onlyscaling/classweights. MLP+head ValBACCmean±SD:
aligned52.24±.67/54.68±3.99/52.05±.09;fresh48.79±7.63/51.40±1.23/53.29±3.09.
Geometrysame-subsetmeans68.51/72.83/77.50;movement+ball57.16/57.81/65.41.
Reusefull-label8epochpair68.47/59.00; no3replicateclaimat100%. Trainingaligned
subsetmeans100/100/99.05%; clearoverfit. RankingAUCposthoc aligned.607/.628/.625,
fresh.497/.525/.580; no thresholds changed. Retrospectivefull-label-informed
settings, reusedValidation, fixedepochs/differentupdates; no significance or pure
initializationvariance/cleanbenchmarkclaim.

IMPORTANTposthochead-onlycontrol: freezeENCODER+MLP+Qwen, trainONLYhead using
sameinitialhead/subset/scaling/batches/epochs/Adam/L2/clipping. AlignedValmeans
58.23/63.42/60.70 vsfresh47.57/46.64/49.95; alignedwinsall9pairedsubsetcases.
UpdatingalignedMLPlowersmeans5.99/8.74/8.66pp. This differs fromsection39 where
encoderwastrainable. Supports usefulV1features plus harmfulsmall-labelMLPadaptation
underthisprotocol; notuniversalalignmentfailure. Allremainbelowgeometry. Atfull565,
olderMLPadaptation68.47>headonly64.87; policydata-dependentunderthisschedule.
HeadcontrolsCPUfloat32;6MPSreplaysallTrain/Valpredictionsidentical,maxweightdelta
3.73e-8. Posthocchosenafteroverfit, notindependentconfirmation or proofQwenneeded.

Verification:12probeheadsandCVchoices,18neural/18head-only/18baselinecoefficients
andTrain/Valpredictions/pergamemetrics,9nestedsubsets,pairedinitialheads/batches,
branchmeans/stds andoriginalhashes checked. Baselineheadcoefficientsexportedby
18deterministicCPUrefits, duplicateverification notnewindependentexperiments.
4meaningfulunittests passed;static/whitespace andfullHTMLexecutionpassed.
Plotsviewed. Notebookread-only. Newmodules activity_sequence,activity_label_efficiency,
activity_sequence_report,activity_sequence_baselines,activity_frozen_subset_heads,
activity_head_backend_check,activity_disagreement_quality,activity_raw_quality.

NextrecommendedONLY: preserve frozenV1MLP+frozenencoderhead-onlylowlabelreference;
forremaininggapconsiderboundedball/temporalrelationshipV2 withsameball-awarecontrol
andexplicittextsanity beforetraining. Avoidtacticalnameleakage, uncertaintyaware
coordinateclaims, keepoldQA; orderaugmentationseparatearm. NoV2launched.
Firstlowlabelattemptinterruptedafterepoch2;partialfolderarchived/recovery.json,
no completedresultsduplicated. Extraction/probesourcesnapshotpreservedforplot-only
int-IDfix. Fullmethodscopeandlimitationsintheguide.


## Diagnostic sequence resumed; stages1–2 complete — 26 October 2026

Session reset interrupted original low-label session85156 at epoch2 of first run,
no completed run reports. Host inventory confirmed no process; archived both
partial label_efficiency folders as label_efficiency_interrupted_2026_10_26,
recovery.json saved. Restart from originalweights, GPU session30370 active;
18newruns still required (no partialweights/resume orduplicatefinishedresults).
Stages1/2 complete, saved bottleneck.json/disagreements.json/probe_verification.
SameTraining-CV rawteam-sum BACC: encoder69.41,MLP71.36,Qwen62.74; PCA32
68.95/67.75/60.15. Qwenlast60.33(PCA59.95). Geometrywithball81.19 vswithout66.64
(PCA79.06/67.93). Suggests reducedlinearaccessibility afterQwen and usefuldirectball
features, not proof of informationdestruction/singlecause. Trainingfoldmeansalso
MLP72.3vsQwen64.6. Groups: geometryright/Qwenwrong46(27picks19handoffs), reverse16
(12/4),bothwrong19(14/5),bothright103(82/21).24fixedhashselectedplots; examples
57/128/156/158visuallyreviewed. Nearestballattacker changes are proxies,notpossession.
Bottleneck12predictions/metrics reconstructed andCVselection replayed. Plot-only
intwindowID formattingfix afterextract/probe; exactoldsourcearchived/hashverified.
Low-labelcounts58(46/12),140(112/28),281(224/57),updates64/144/288ateight epochs.
Full100reference reused568updates. Lowlabelmodelinitfixed42,3LABELsubsetseeds,
not3initializationreplicates; retrospectivefull-label-informeddevelopment.
Newdocs ACTIVITY_DIAGNOSIS_SEQUENCE.md,notebook41–44(readonly), staticcheckpassed.
Final18runsummary, verification,plots, recommendation andfullHTMLpending.
NoTesting/newdownload/V2/directgeneration. Continueauthorizedsequence tillcomplete.


## Authorized diagnostic sequence in progress — 25 October 2026

User authorized recommended sequence: matched feature-accessibility probes,
disagreement inspection, nested reduced-label aligned/fresh comparison, then
recommend targetedV2 from findings. No automaticV2/newTesting/download/direct
activity generation. Read configs/activity_diagnosis_sequence.json.
Stage1 frozen originalencoder277/V1/Qwen extraction completed on565Training/
184Validation with originalQwenfeatures matched withinfloat32tolerance and source
hashes unchanged. Same10player team sums at encoder/MLP/Qwen plusQwenlast,
geometry with/withoutball; Training-game CV overL2 and optionalfold-fittedPCA32.
Stage2 fixed up-to3perclass/agreementgroup bywindowIDhash, actualpath/distance
plots and coordinateproxies; not expert event/possession labels or causalproof.
Stage3 planned18newruns: fractions10/25/50%,3nested game/class labelsubsetseeds
42/7/123,aligned/freshMLP+head8fixedepochs. Same originalfrozenmovementencoder/
Qwen, model/head/shuffleinit42; only subsetselection varies, not3modelinitialization
replicates. Eachbranch own initialfeaturemean/std fitted onlyselectedTraining.
Classweights/updates onlyselectedactivitylabels; no Validation selection.
Reuse existingfull-label8epochmatchedruns instead of duplicates. Fixedepochs
meansfewerupdatesatlowlabels; do not claim equal-update budgets/convergence.
Include fixed-penalty geometry/movement heads on same subsets. OriginalQA/
movementpretraining mayuse allunlabeledTraining histories; activity-tuned starts
forbidden. Allnewreports/checkpoints under activity-diagnosis-sequence-2026-10-25/.
Stagecode src/evaluation/activity_sequence.py,src/training/activity_label_efficiency.py.
Three synthetic tests passed: nestedstratifiedsubsets, no-direct-ballgeometry,
within-team pooling permutationinvariance. Finalresults/docs/notebook pending.


## Frozen-MLP variant complete; consolidated experiment history — 25 October 2026

User clarified and authorized TRAIN encoder+classifier, FREEZE V1 MLP+Qwen,
then compare all experiments. Completed activity-finetune-frozen-mlp-2026-10-25;
selected epoch6, stopped14(patience8),994updates,988.62s MPS. Same original
encoder277/V1/head/scaling states bit-for-bit as earlier joint initial checkpoint;
same565Training/184Validation and max30/patience8 protocol. All173,504encoder +
2,050head parameters trainable; zero MLP/Qwen trainable. Gradient path through
fixed MLP/Qwen verified in synthetic test and all requested encoder/head tensors
changed. Selected MLP bitwise unchanged, Qwen freeze/version/grads checked,
original source artifacts unchanged, best reload and saved metric replay passed.

Training BACC80.61%, Validation64.95%,macroF165.24%,ordinary accuracy73.37%;
confusion [[112,23],[26,23]],handoffs23/49. Per-game BACC67.56%/60.06%.
Ties joint aggregate64.95%; 34of184predictions differ,17correct exclusively each.
Training BACC lower than joint87.28%, but no Validation benefit. Movement-only
fine-tuning76.18% remains higher; fixed8epoch V1MLP/head68.47% is strongest
current language-path score. Geometry fixedfit78.78%,Training-CVfit81.19%; do not
mix fitting protocols. One seed/repeatedly used Validation, not final independent
benchmark. No newTesting/forecast/QA/direct generation/V2/download/modelpromotion.

Read ACTIVITY_FROZEN_MLP.md,ACTIVITY_EXPERIMENT_OVERVIEW.md,notebook39–40.
40saved comparisons grouped by protocol include early random-encoder probes,
original baselines, matched8epoch aligned/freshMLP controls, threeencoderfine-tunes,
and all recorded regularization/readout/order/ball/scale diagnostics. Overview
uses Training/Validation only; historicalTesting remains originalreports. Source
hashes/unroundedmetrics in outputs/classification/activity-experiment-overview-
2026-10-25.json. Separate new run results/verification/pairedcomparison/curve in
outputs/classification/activity-finetune-frozen-mlp-2026-10-25/,taskcheckpoints
under matching ignored outputs/checkpoints/classification/ folder. All originals
preserved. New entry point src/training/activity_frozen_mlp.py, saved-artifact
verifier src/evaluation/activity_frozen_mlp_report.py, overview assembler
src/evaluation/activity_experiment_overview.py. Notebook cells read-only; no more
experiment queued. Task-tuned copies consumed all565 labels; not low-label starts.
New synthetic frozen-MLP gradient/update test, static/whitespace checks and full
notebook HTML execution passed. Training session8831 exited0.


## Frozen-MLP encoder adaptation authorized and running — 25 October 2026

User clarified the intended variant: TRAIN movement encoder + classifier, FREEZE
original V1 MLP + Qwen. Existing movement-only NETS baseline and joint run remain
useful comparisons, preserved independently. User explicitly authorized this new
run and a comparison of all activity experiments. New explicit entry point
src/training/activity_frozen_mlp.py --branch frozen-mlp --train; original training
code/configs remain unchanged for provenance. Same original encoder277/V1 starts,
565Training/184Validation, max30/patience8, LR1e-5encoder/.001head, batch8/micro4,
weighted CE/headL2.01 and same selection rule as joint. MLP eval/requires_gradFalse,
excluded from optimizer; gradient through its operations and frozen Qwen reaches
encoder. Synthetic test confirms encoder updates with bitwise unchanged MLP.
No Testing/newdownload/V2/direct generation. Results pending; prepare full saved
comparison and notebook explanations after completion. Do not use other fine-tuned
encoders or task-trained connectors as starts. Keep originals and previous reports.


## Both labeled-data fine-tuning runs completed — 25 October 2026

User requested NETS-style fine-tuning FIRST and a separately recorded joint
encoder/MLP/classifier run SECOND. Both completed, source originals preserved.
Read ACTIVITY_FINETUNING.md, notebook37–38, separate results/verification under
outputs/classification/activity-finetune-{nets,joint}-2026-10-25/ and combined
index outputs/classification/activity-finetuning-comparison-2026-10-25.json.
No Testing, expanded-data sampling, newdownload, direct activity generation or
new language-alignment V2 was run. No automatic promotion/continuation queued.

Both use same565Training/184Validation scenes, original epoch277encoder starts,
max30epochs/patience8, per-epoch Validation bestBACC/tie lowerweightedCE, encoder/
MLPlr1e-5/headlr.001/headL2.01,Adam,batch8/micro4,separateclip1. Encoder dropout.1
active inTrain/off inEval. Initial Training-only scaling held fixed. Validation
used for selection and repeatedly used in project; not an independent benchmark.
Different readouts/direct ball access/CPUvsMPS/parameter counts/realized budgets
mean this is a practical method comparison, not a pureLLM causal ablation.

NETS-style (CPU session85259,exited): train173,504encoderparams +578headparams;
attacker/defender sum pooling + explicit ball. Selected epoch10 (710updates),
stopped18 (1,278totalupdates),14.79s. Train balancedaccuracy82.70%; Validation76.18%,
macroF174.82%,accuracy79.35%; confusion [[112,23],[15,34]],handoffs34/49. Per-game
Val84.71%/66.88%. Earlier frozen-pooling reference70.33% used another fitting/
selection procedure; do not attribute whole gain exclusively to encoder unfreezing.

Joint (MPS session70466,exited): independently originalencoder+ORIGINALV1MLP,
not NETS-updated or prior task-diagnostic weights. Train173,504encoder +574,976MLP
+2,050head params; Qwen fixed. Same ten separately named player tokens and fixed
instruction; ball indirect through encoder context. Selected epoch6 (426updates),
stopped14 (994totalupdates),1,011.56s. Train balancedaccuracy87.28%; Validation64.95%,
macroF165.24%,accuracy73.37%; confusion [[112,23],[26,23]],handoffs23/49. Per-game
Val69.28%/58.77%. All three components received gradients and changed; Qwen had
no parameter grads/versionchanges. Joint training did not outperform NETS-style.
Original geometry reference78.78% remains higher than both on Validation. Joint
score must not be assigned previous68.47%diagnostic/60.62%Testing results.

Implementation: src/models/activity_finetuning.py defines trainable encoder copies
without original frozen wrapper no_grad/train override; original frozen loader
unchanged. src/training/activity_finetuning.py explicit --branch nets|joint --train;
configs/activity_finetuning.json; src/evaluation/activity_finetuning_report.py
reconstructs metrics/stopping and plots saved data without inference/fitting.
Originals and initial copied encoders match bit-for-bit; joint initialMLP exactly
originalV1. Initial NETS features delta0; joint CPU-vs-MPS hidden maxdelta.00103,
within declared float32tolerance. Both source artifacts' hashes unchanged.
Checkpoints initial.pt/best.pt/last.pt/evaluation.pt in separate ignored
outputs/checkpoints/classification/activity-finetune-{nets,joint}-2026-10-25/.
All30encoderparameter tensors changed in eachselectedmodel; joint4MLPtensors and
bothheadtensors changed. Per-run bestcheckpoint reload and saved-feature metric
reconstruction passed; checkpoint selection/patience replayed; inspected plots.
CPU suite49passed/1GPUskip(50total); host fine-tuning suite4/4passed includingnative
MPSLSTMbackward; notebook static/whitespace and full HTML execution checks passed.

These encoders/connectors now consumed all565activity Training labels. Do not
reuse them as label-free starts for strict reduced-label studies or attribute
original forecasting/movement-QA quality without reevaluation. They are
NETS-style and joint-extension candidates, not faithful paper reproductions or
validated language superiority. Keep old classifiers/encoder/alignment artifacts.

## NETS-style completed; joint encoder/MLP/head running — 25 October 2026

User authorized both fine-tuning runs. NETS-style activity-finetune-nets-2026-10-25
completed BEFORE joint launch. Selected epoch10, stopped18(patience8),1278updates,
14.8sCPU. Training balancedaccuracy82.70%,Validation76.18%,macroF174.82%,confusion
[[112,23],[15,34]]; picks112/135,handoffs34/49. Per-gameVal84.71%/66.88%.
Original frozen pooling reference70.33% used different optimization/selection;
new Validation-selected score is not an isolated encoder-only causal ablation.
NETS report/best/initial/last/evaluation artifacts saved in separate run folders.

Joint run src/training/activity_finetuning.py --branch joint --train is ACTIVE,
GPU session70466. Early stopping reached at epoch14; selected epoch6 at64.95%
Validation balanced accuracy. Final checkpoint reload/evaluation still in progress.
Starts from ORIGINAL epoch277encoder and ORIGINAL V1MLP, not
NETS-updated weights. Encoder+MLP+head learn; Qwen fixed. Same565Training/184Val,
max30epochs/patience8, per-epoch Validation selectsbestBACC/tieCE; no Testing.
No V2languagealignment/newdownload/oldcheckpointoverwrite. See configs/
activity_finetuning.json and ACTIVITY_FINETUNING.md. Trainable loader avoids old
frozen wrapper no_grad/train override; actualgradient checks passed. CPU suite
49pass/1GPUskip; host suite4/4pass. Original loader unchanged. This is a NETS-style
small-architecture baseline and our joint extension, not exact paper reproductions.

Joint final result and notebook updates pending. Preserve all previously pending
Git changes; no push requested in this turn. Do not stop at NETS result: user
requested both sequential runs and separate records.

## Encoder fine-tuning and joint fine-tuning authorized — 25 October 2026

User explicitly requested two sequential separately recorded runs: (1) NETS-style
encoder+pooled-classifier activity fine-tuning, then (2) encoder+V1MLP+classifier
joint activity fine-tuning with Qwen frozen. Same565Training/184Validation source
selection and whole-game split; no Testing or expanded895-window sampling.
Both start independently from original epoch277encoder; joint also starts from
original V1 alignment, NOT from the NETS-updated encoder or task-diagnostic copies.
No original checkpoints overwritten; no larger download or new alignment V2.

configs/activity_finetuning.json fixes max30epochs, patience8 meaningfulValidation
balancedaccuracy improvements>.001, bestcheckpoint highestBACC/tie lowerweightedCE.
Per-epoch Validation selection is allowed in these new runs; they are not matched
fixed8epoch diagnostics. lrencoder/MLP1e-5/head.001,headL2.01,Adam,batch8/micro4,
separateclip1. Encoder dropout.1 inTrain/evaloff inValidation. NETS CPU linear288→2
head on attacker/defender sums+ball; joint MPS linear1024→2 after ten named tokens
and fixed frozenQwen (indirectballcontext), same V1 interface. Readouts/device/
realizedbudgets differ; do not claim exact paper reproduction or pureLLMablation.

Important implementation: new TrainableMovementEncoder/load_trainable_encoder
copies original encoder_state without no_grad or frozen .train override. Original
load_frozen_encoder unchanged. CPU tests49passed/1GPUskip (50total); realMPSLSTM
backward and tinyQwen end-to-end encoder/MLP gradients verified. Source eval matches
within float32roundoff, not claimed bit-exact. src/training/activity_finetuning.py
has explicit --branch nets|joint --train gates, per-epoch best/last checkpoints,
Training-only initial feature scaling and provenance/gradient/weight-change checks.

NETS CPU run session85259 currently active; GPUjoint starts only after NETS result
is recorded. Reports outputs/classification/activity-finetune-{nets,joint}-2026-10-25/;
weights/features under matching ignored checkpoints/classification/. Update this
entry and notebook after both complete. No final scores yet.

## First no-alignment activity control completed — 25 October 2026

User authorized the missing task-only control to assess usefulness of V1 language
alignment. Completed configs/activity_no_alignment.json via
src/training/activity_no_alignment.py: fresh seed42MLP, exact same initial random
head as aligned diagnostic, SAME trained epoch277movementencoder and frozen
Qwen0.6B. Same565Training/184Validation scenes,8epochs/568updates, same batches,
lrMLP1e-5/head.001/L2.01/separateclip1. Same Training-only normalization RULE fitted
to each branch's own INITIAL features; numeric means/stds appropriately differ.
No Validation during updates/selection and no Testing/download/V2 alignment.
Original V1 and all prior classifier/diagnostic artifacts preserved.

Read ALIGNMENT_USEFULNESS_CONTROL.md, notebook36 and outputs/classification/
activity-no-alignment-2026-10-25/comparison.json. Task-only run541.15seconds, exited
session86440. Initial fresh features matched cached seed42exactly (maxdelta0).

Aligned start vs task-only results:
- Training balanced accuracy97.69% vs79.99%.
- Validation balanced accuracy68.47% vs59.00%: +9.47percentagepoints for alignment.
- Validation macroF169.06% vs59.38%; accuracy76.63% vs76.09% (one extra correct).
- Confusions aligned [[116,19],[24,25]],task-only [[129,6],[38,11]]. Handoff recall
  25/49=51.0% vs11/49=22.4%; pick recall116/135=85.9% vs129/135=95.6%.
- Handoff ROC AUC .70824 vs.67967 (saved-logit ranking, no threshold tuning).
- Game179612:72.13% vs65.07%; game184439:62.01% vs50.97% balancedaccuracy.
- Paired Validation:122bothcorrect,25bothwrong,19aligned-only,18task-only-only.

Interpretation: initial positive evidence prior alignment helps BALANCED activity
recognition under this fixed8epoch/full565label budget, mainly handoff recall.
Ordinary accuracy nearly equal; do not describe +9.47pp as ordinary-accuracy gain.
Task-only fits Training worse; benefit may include optimization/learning speed,
not higher converged ceiling or demonstrated semantic understanding. One seed,
previously used development games, no significance/convergence/Testing claim.
Does NOT establish overall language advantage: aligned68.47% still below original
movement+ball70.33% and geometry78.78% Validation. Direct generated activity labels
and reduced-label usefulness remain untested. Future reduced-label comparisons
must restart ORIGINAL V1/freshMLP, not all-label task-trained copies. No follow-up
seed sweep, new Testing or automatic model promotion queued.

Saved initial.pt/final.pt under ignored checkpoints/classification/
activity-no-alignment-2026-10-25/. Code src/evaluation/activity_alignment_comparison.py
verifies exact randomMLP recreation, identical initialheads, config, branch-specific
Training means/stds, all8batch orders withall565scenes, four branch/partition
metric reconstructions, per-game and paired outcomes, source/checkpoint hashes.
All46code tests, notebook static/fullHTML execution and whitespace checks passed. No persistent Qwen inference service; notebook section36 reads reports.
This supersedes the earlier running/no-random-task-control status.

## No-alignment task control authorized/running — 25 October 2026

User explicitly requested trying activity training without V1 alignment to assess
its usefulness. Only MLP language prealignment is skipped: the trained epoch277
movement encoder remains frozen, as does Qwen0.6B. Random MLP seed42 plus the exact
saved random initial classifier from the aligned task diagnostic learn from the
same565Training labels. No Testing, larger download, original overwrite or V2.

Run src/training/activity_no_alignment.py --run is active, GPU session86440.
Eight fixed epochs/568updates, same activity_task_diagnostic.json, batches/order,
head/connector learning rates, L2 and separate clipping as aligned comparison.
No Validation during updates or stopping; finalepoch8 only. Important fair scaling:
fit mean/population std on THIS branch's initial Training features, same rule as
aligned branch; do not apply V1-specific numeric mean/std to random features.
Initial seed42 features verified against cached random-connector features; initial
head replayed exactly. All45code tests passed before launching.

Configs/activity_no_alignment.json; outputs/classification/activity-no-alignment-
2026-10-25/; ignored weights/features under matching checkpoints/classification/.
Aligned comparison from prior task_adaptation.json (Validation68.47%) is preserved,
not rerun or overwritten. One seed/fixed schedule/development comparison only;
use outcome to assess evidence under these conditions, not a universal conclusion.
Final metrics, comparison documentation/notebook and verification still pending.

## Paper-guided classification investigation completed — 25 October 2026

User authorized reviewing NETS/SensorLLM and doing the needed classification
investigations. Completed all bounded Training/Validation diagnostics; no new
Testing inference, model download or direct activity generation. Read
ACTIVITY_V1_INVESTIGATION.md, notebook35, and outputs/classification/
activity-v1-investigation-2026-10-25/analysis.json. All original V1/backbone/classifier
artifacts preserved. Diagnostic models are not promoted and have no Testing scores.

Key methodological correction: official SensorLLM stage2 (pinned commit
 ddd17fecb508fcfa5ae156dbd37902e3ddbf652a) trains ts_proj plus classifier, with LLM
and time-series backbone frozen. Our initial head-only frozen-feature test was
more restricted. NETS also fine-tunes its movement network for activity labels.
Single-channel alignment followed by multi-channel classification is part of
SensorLLM itself, so individual-player alignment is not inherently a mistake.
References/code line/blob evidence saved in references.json. The official default
last_token=true means do not claim it necessarily passes all raw time steps.

Measured diagnostics on same565Training/184Validation:
- Original Qwen features recompute exactly (max difference0); no detected label,
  class-order, padding or selected-feature mismatch.
- Six leave-one-Training-game-out selection among L2 .01/.1/1/10: Qwen chooses10,
  Training71.2%/Validation60.3% balanced accuracy; PCA32 Validation60.0%. These
  do not recover original64.0%. GeometryCV-selected81.2%, projected team sums71.4%,
  Qwen+geometry74.0%. All scaling/PCA fitted within Training folds; no Testing.
- Ten frozen readout/input conditions: original final-state64.0%; other layers/
  pooling52.5–60.2%; reverse-order refit63.7%; unaligned Ball append63.7%.
- Reverse named lines while preserving each name/vector pair:46/184Validation
  predictions change; original classifier64.0%→55.9%; Training123/565changes,
  100%→62.4%. Shows order sensitivity, not its sole causation of the whole gap.
  Team sums AFTER causal contextualization are not inherently order-invariant.
- One post-hoc scale factor from Training/model norms .0891: Validation52.9%.
  Projected median norm10.50 vs vocab0.94 is not a demonstrated normalization bug.

Bounded matched task-aware diagnostic FINISHED,544.98seconds,8fixedepochs,
568updates per branch. Copied V1 MLP+fresh head versus same-init/batches/scaling/
headAdam frozen-connector control. No Validation during updates or stopping;
finalepoch8 only. Encoder/Qwen frozen, copiedMLPlr1e-5/headlr.001/L2.01,
batch8/micro2, separate clipping1. Validation adapted68.47% vs control64.87%
(+3.61pp); Training97.69% vs86.08%. Adapted confusion [[116,19],[24,25]].
Original first-run fitted head remains64.02%Validation; models/optimizers differ
from the matched diagnostic and must not be conflated. Adaptation offers modest
single-seed development improvement, remains below movement+ball70.33% and
geometry78.78% (81.19%CV-selected). Not converged full SensorLLM reproduction,
V2 language alignment, direct semantic generation or proven alignment benefit.
A random-initialized task-adapted connector control would be needed to isolate
prior alignment's contribution. No automatic continuation or further run queued.
Task gain uneven: game17961266.1%→72.1%,game18443961.7%→62.0%; handoff
recall falls28/49→25/49 versusmatchedcontrol, picks98/135→116/135. Do not
interpret aggregate improvement as solving handoffs or robust cross-game transfer.

New source: src/evaluation/activity_diagnostics.py,activity_readouts.py,
activity_scale.py,activity_investigation_report.py; src/training/activity_adaptation.py;
configs/activity_investigation.json,activity_task_diagnostic.json. Diagnostic copied
weights/features under ignored outputs/checkpoints/classification/
activity-v1-investigation-2026-10-25/. source/reference hashes saved;4saved task-
branch metric reconstructions and24Training-CV mean checks passed, originals
preserved, no new fitting/inference during assembly. All43code tests, notebook static/fullHTML execution and whitespace checks passed. GPU sessions
39827(readouts),18476(task adaptation),84341(scale) all exited. No persistent Qwen.

Interpretation: first run established a frozen-feature baseline, not the full
paper-inspired task-aware method. Ordering is a measured weakness; omitting
adaptation limited the first comparison but adding it did not close the gap.
Do not blame only labels/data size or assume a larger LLM/extra forecasting must
fix it. Future fair comparisons should include task-only(random connector) vs
aligned task-adaptation, suitable task-trained baselines and explicit group-order
handling. Testing is already exposed; do not tune/confirm these diagnostics on it.

## Paper-guided V1 classification investigation authorized/in progress — 25 October 2026

User requested reviewing NETS and SensorLLM and doing necessary investigations
of why the language route did not improve over a pooled classifier. Training/
Validation-only diagnostics authorized; no new Testing use or larger download.
Original V1 encoder/connector/classifiers preserved. Read configs/activity_investigation.json.

Official SensorLLM reviewed at pinned GitHub commit ddd17fecb508fcfa5ae156dbd37902e3ddbf652a.
Important correction: train/train.py defaults tune_mm_mlp_adapter=True and re-enables
ts_proj, while unfreezing the sequence classifier; README stage2 command leaves
this enabled. Thus our frozen-connector linear readout was NOT its full task-aware
stage. NETS also fine-tunes the movement network for GAR. Separate-channel alignment
followed by multi-channel classification is actually part of SensorLLM's design;
individual-player alignment alone is not proven to be a methodological mistake.

Completed cached-feature Training-game CV diagnostics: stronger L2/PCA do not fix
Qwen route (Validation60.3%/60.0% vs original64.0%); geometry81.2%, projected71.4%
with Training-only choices. Frozen readout ablations: original last-final64.0%,
other layer/pooling choices52.5–60.2%, explicit-ball63.7%. Original features exactly
recomputed (max delta0). Reversing named lines preserves name/vector associations
but flips46/184Validation predictions; unchanged classifier falls64.0%→55.9%.
This demonstrates order sensitivity, not that it alone caused the full gap.

One bounded task-aware diagnostic is RUNNING (GPU session18476):
src/training/activity_adaptation.py --run. Eight fixed epochs, all565Traininglabels,
copy of V1 MLP+freshlinearhead vs same-init/same-batch/same-head-Adam frozen control.
Only copied MLP+head updated; movement encoder/Qwen frozen. LR MLP1e-5/head1e-3,
batch8/micro2, headL2=.01, separate gradient clipping1. No Validation during updates,
final epoch only; no Testing or original checkpoint overwrite. This is a supervised
diagnostic branch, NOT a completed V2 movement-language alignment or replacement.
Saved outputs under outputs/classification/activity-v1-investigation-2026-10-25/,
local diagnostic features/weights in ignored checkpoints/classification/ same name.
Final task-aware results still pending. Document results and notebook after completion.

## First V1 activity classification completed — 25 October 2026

User authorized checking the prepared labels and starting classification if adequate.
Completed the full fixed classifier experiment: Training 565 (450 picks/115 handoffs),
Validation 184 (135/49), Testing 178 (155/23); six/two/two disjoint source games.
Clean earliest event per possession, same Train/Val selection as the earlier probe.
All 927 prepared windows checked complete/halfcourt; no raw reimport/preparation.
Provider-family picks includes pick-and-pop, no background class. Adequate for an
initial closed two-class study, not broad tactical recognition or a low-label result.

Read ACTIVITY_CLASSIFICATION_V1.md, notebook section 34 and
outputs/classification/activity-v1-2026-10-25/report.json. Code: configs/activity_v1.json,
src/data/activity.py, src/models/activity.py, src/training/activity.py,
src/evaluation/activity_report.py. Frozen epoch-277 encoder, exact saved V1 MLP,
frozen Qwen3-0.6B. Ten separately named player tokens plus fixed instruction;
last input token final Qwen hidden state (1024 values), no generation/reasoning.
No explicit ball language token; all 11 objects remain in encoder context. New
whole-group prompt is an inference extension of one/two-player alignment, not
previously trained group format; fixed player order is not permutation-invariant.

Only the 2,050-parameter primary linear head trained. Fixed L2=.01, class-weighted
CE, Training-only scaling and LBFGS max500, zero initialization, CPU float64.
All seven heads converged (final max gradient 1.3e-6..8.9e-6); no Validation tuning
or stopping. Full Training/Validation took57.9s; separate fixed-head Testing14.7s.
All565 Training labels used; earlier565/184 probe labels explicitly reused.

Balanced accuracy Validation/Testing:
- Qwen+V1: 64.02% / 60.62% (Training100%).
- Qwen+random connector, seed42: 55.12% / 57.63%.
- Movement team sums (no direct ball): 68.85% / 62.06%.
- NETS-style movement+ball pooling: 70.33% / 72.69%.
- V1 projected team sums before Qwen: 65.60% / 74.71%.
- Simple geometry including ball: 78.78% / 82.03%.
- Shuffled Training labels, seed42: 51.41% / 51.02%; majority50% / 50%.
Primary Testing confusion [[134,21],[15,8]], accuracy79.78%, macroF159.46%; handoff
recall8/23=34.8%. Only23Testing handoffs. Strong Training/evaluation gap indicates
limited generalization. Does NOT demonstrate language-stage activity benefit.
V1 beats the one random-connector control descriptively, not a significance claim.
Projected-before-Qwen Testing improvement is inconsistent with Validation; do not
select models or claim a robust gain from Testing alone. Extra direct ball input
in some references and differing dimensions limit causal comparisons. No cause
of weak results has been isolated; do not say Qwen destroyed all activity signal.

Saved local primary v1_activity_classifier.pt and all-head classifiers.pt under
outputs/checkpoints/classification/activity-v1-2026-10-25/ (Git ignored), including
Training mean/std, labels, dependency hashes and coefficients. Report folder has
separate training/testing phases, verification.json and inspected summary.png.
21 saved-feature/metric reconstructions matched, source/artifact hashes preserved,
export coefficients reload exactly, single/batch hidden states matched exactly.
40 code checks, notebook static/full HTML execution and whitespace checks passed.

Testing evaluated ONCE after immutable heads were saved; no refitting/selection.
This activity Testing benchmark is now exposed in addition to historical movement
Testing. No automatic further evaluation, tuning, V2, direct LLM activity generation,
or larger download. Both GPU commands exited; Qwen is not a persistent service.
This completed entry supersedes earlier in-progress/documentation-only statuses.

## V1 activity classification authorized — 25 October 2026

User explicitly requested checking prepared labels and starting V1 classification
if adequate, to finish the first full classification run. Existing clean earliest-
event-per-possession selection: Training565(450picks/115handoffs), Validation184
(135/49), Testing178(155/23). Adequate for initial closed provider-family two-class
feasibility, not broad tactical recognition. Train/Val selections match earlier
probe labels already consumed. Read ACTIVITY_CLASSIFICATION_V1.md.

Implemented configs/activity_v1.json,src/data/activity.py,src/models/activity.py,
src/training/activity.py. All40tests pass. Frozen epoch277encoder and savedV1MLP,
frozenQwen0.6B. Ten separately named projected player tokens plus fixed instruction,
last input token final-layer1024hiddenstate; no answer/reasoning generation or
explicit ball language token (ball remains in encoder context). Train linear head
only, Training-only scaling/classweighting,L2=.01,LBFGSmax500,gradient convergence
required. References: Qwen+randomconnector(seed42),movementteam192,NETSpool288,
projectedteamsum2048,geometry113,shuffledlabels(seed42),majority. No Validation tuning.

Run --train for Training/Validation, then separate --evaluate-test once after
saved immutable heads for the authorized full run. No test-driven selection.
Historical movement Testing was exposed; disclose it. Report folder outputs/
classification/activity-v1-2026-10-25/. Features/heads ignored under checkpoints/.
No V2, directLLMactivitygeneration, larger download or pretraining updates.
This supersedes earlier documentation-only/no-downstream-authorization status.
Results pending; notebook explanations to be added with saved outcomes.

## Research priority: evaluate V1 downstream before optional V2 — 25 October 2026

User clarified that the final research questions are (1) direct LLM group-activity
prediction from tracking-derived embeddings and (2) activity classification using
LLM representations. Movement-language factual accuracy is an intermediate measure;
improving it is not established to improve either final task.

Recommended order: preserve the completed V1 connector as the first downstream
candidate, design/evaluate both final tasks against controls, and only then decide
whether a V2 alignment experiment addresses observed weaknesses. V2 MAY be trained
later for the thinking/A-B-C interface; it has not been trained and is not queued.
The partial interface-only test did not test V2 training. V1's training cycle is
complete, but alignment quality and downstream benefit are not validated.

This turn documents a proposed research sequence only. It does not authorize or
launch a classifier, direct-activity inference, V2, or larger-model download.
Read the downstream evaluation plan in IMPLEMENTATION_PLAN.md and notebook33.

Classifier input clarification (discussion only): a SensorLLM-inspired candidate
keeps separate named player tokens through Qwen and reads the last input token's
final hidden state for a classifier. A short fixed activity instruction can stay
in the input across all scenes; the activity target is supplied separately to the
classifier loss, never inserted in the prompt. No text answer/reasoning generation
is needed for feature extraction. Initially train only the classifier, keeping
V1, Qwen and the movement encoder frozen. This is a proposal, not an implemented
or evaluated downstream pipeline. Ball alignment is outside V1's explicit scope.
Separate-player alignment does not prohibit later group aggregation.

## Saved-connector interface test stopped — 25 October 2026

User requested stopping the inference-only test after poor early results. Exact
GPU PID80544 terminated SIGTERM exit143; session95901 exited. Completed28/150;
122not evaluated. New thinking2048/A-B-C interface8/28=28.6%, historical original
interface on SAME28cases15/28=53.6%. New outputs24C/4B/0A; targets10A/9B/9C.
All28finals valid and uncapped; twoValidationgames14each,5/25pairs. Seven olderrors
fixed,fourteen oldcorrectanswerslost. Not good enough as a drop-in replacement.
Ordered subset,one sampled pass,stopped after poor scores—not full150accuracy or
proof future connector training cannot help. Earlier text-only28/30 stays separate.

Read CONNECTOR_INTERFACE_TEST.md,notebook32,outputs/alignment/
connector-interface-2026-10-25/results.json. No optimizer,weightupdates,Training/
Testing evaluation,download or new checkpoint. Frozen inference; encoder/connector
disk hashes rechecked unchanged. End-of-run in-memory checks were not reached
because of termination; report discloses this. Draft thinking-training code remains
unexecuted; no further run/training queued. Larger download remains stopped.

## Saved-connector interface comparison authorized — 25 October 2026

User narrowed the next action to inference only: test the existing v1 MLP with
the improved thinking/A-B-C Qwen interface and document it before any training.
src/evaluation/connector_interface.py is running on all150 original relationship
Validation cases, all25 pairs; historical same-case baseline63/150. No optimizer,
Training evaluation, Testing, new checkpoint, or download. Draft thinking-pilot
training code remains unexecuted and is not queued. Read CONNECTOR_INTERFACE_TEST.md
and outputs/alignment/connector-interface-2026-10-25/. Encoder/connector/Qwen frozen;
2,048-token budget, sampling .6/.95/top_k20. Joint interface/decoding comparison,
not isolated thinking causality. Larger-model download remains stopped.

## LLM-only investigation completed — 25 October 2026

Final verification passed: independent30fresh coordinate targets/disjointness,
1253response count,47+17prefix checks,frozen/source/report hashes,raw/clean score
equality,marimo static/fullHTML execution and whitespace check. Notebook server
refreshed at localhost:2722 (session39022); only notebook serving remains active.

Read QWEN_LLM_INVESTIGATION.md and notebook31. User authorized autonomous completion;
all1253 diagnostic responses are saved under outputs/alignment/
qwen-llm-investigation-2026-10-25/. These are repeated control trials, not1253
independent movements. No later encoder/projector/classifier work was performed.

Matched same-parameter comparison: non-thinking47/150=31.3%,thinking51275/150=50%.
Exact-prefix extension of47capped cases to2048 recovered39correct,7wrongfinals,
1stillcapped; adaptive total114/150=76%,149finalanswers. All47prefixes match.
Loaded weights/tokenizer/config match originals; all311storedtensors match loaded
state; no missing keys; CPUprecision/backend/systemchanges did not fix fast mode.

Post-hoc A/B/C format (Acloser,Bfarther,Cunchanged),thinking2048:22/24correct,
2unfinished,no wrongfinals. All17oldcappedprefixes match. Passed predefined screen,
then30fresh Traininghistories selected by fixedhash excluding earlier150texts:
28/30=93.3%,all30finished; closer8/10,farther10/10,unchanged10/10. Both errors are
wrongcategories. One sampled pass,small same-Training-game confirmation; this is
a promising reader interface, not validated alignment/general semantics. Format,
wording and seeds differ; no A/B/C-only causal claim. Bigger-model necessity is
not established. Larger download remains stopped without renewed authorization.

All models stayed frozen; no optimizer/download/Validation/Testing evaluation.
GPU main and follow-up finished in2350.3s/801.0s; inference processes exited.
Old encoder/connector/config defaults preserved. Original alignment42% Validation
score is unchanged; do not replace it with text-only93.3%. Thinking integration
would need explicit prompt/answer-boundary/supervision design, not just a toggle.
No further experiment queued. analysis.json includes provenance/confirmation;
clean_results.json clarifies inherited baseline metadata without changing scores.

## Main LLM-only investigation completed; one follow-up running — 25 October 2026

Main frozen-Qwen investigation finished in2350.3seconds; raw/clean reports and
analysis saved under outputs/alignment/qwen-llm-investigation-2026-10-25/.
Matched non-thinking47/150 versus thinking75/150 at512tokens. Replayed47capped
Trainingcases to2048:39newcorrect,7wrongfinals,1stillcapped; all47prefixes match.
Adaptive combined score114/150=76%,149finalanswers,not alignment accuracy. No
weight/loading/precision/backend fix found; all311tensors and snapshotfiles match.
Thinking basic comparison21/24,increase/decrease23/24,vocabulary21/24; original
rules12/24,signed supplied-change15/24. No non-thinking promptvariant passed.
Post-hoc follow-up qwen_neutral_budget.py is running (GPU session43318): neutral
A/B/C had7/7completedcorrect but17/24capped at512; test same24 with2048 and exact
prefix checks. Only if screening90%overall/80%perclass passes, confirm on30fresh
Traininghistories by fixedhash. This is one bounded follow-up, no endlesspromptsearch.
No larger download, encoder, connector, classifier, Validation or Testing work.
User explicitly authorized autonomous LLM-only investigation; no extra approval
question needed for its necessary diagnostic steps. Final interpretation pending.

## Small-model investigation authorized/running — 25 October 2026

User explicitly authorized launching and completing the LLM-only investigation
autonomously, rather than asking before each diagnostic. They want the small-model
problem understood before later pipeline stages. Larger-model download remains
stopped; no authorization to resume. No encoder/connector/classifier updates.
Current script: src/evaluation/qwen_llm_investigation.py, report folder
outputs/alignment/qwen-llm-investigation-2026-10-25/. Ten elementary/question families,
matched non-thinking sampling, thinking on failed families, and2048-token replay
of47previously capped cases. Final report pending. CPU instruction/order and
precision/backend/loading controls completed. Cached weight hash and all311stored
tensors match; CPUFP32eager/FP32sdpa/BF16sdpa all8/24originalrelationship questions.
System replacement/removal did not resolve weak task accuracy. Preserve explicit
distinction between selected control trials and general model capability.

## Small-Qwen reader check completed — 25 October 2026

The authorized small-model inference finished; no larger-model download is authorized
to resume. Read QWEN_READER_MODES.md and notebook30. On the same150 Training original
text questions, recommended non-thinking sampling scored47/150=31.3%; recommended
thinking sampling scored75/150=50.0%, with47/150 capped at512tokens without final
answers. Among103 cases producing finals,75correct=72.8%; this is a selected subset,
not overall accuracy or evidence that a longer budget would yield72.8% overall.
Thinking per-class correct:closer25/50,farther24/50,unchanged26/50; caps12/14/21.
Runtime835.8seconds. Both thinking switch and recommended sampling settings change;
do not attribute the entire gain to thinking alone. Frozen checks passed, no updates,
encoder/projector or Validation/Testing evaluation. Existing completed report at
outputs/alignment/qwen-reader-modes-2026-10-25/small/results.json.
Next discussion: factorized text skills and token-budget controls before assigning
causes or deciding model size. No new experiment authorized by explanation alone.

## Current instruction — larger-model download stopped, 25 October 2026

User explicitly requested stopping the Qwen3-1.7B download. Terminated its confirmed
process (exit143). Do not restart that download or load a larger candidate without
renewed user authorization. Partial Hugging Face cache files remain; no cleanup
was requested. The existing small-Qwen thinking test remains authorized/running
under outputs/alignment/qwen-reader-modes-2026-10-25/small/. Its source is
src/evaluation/qwen_reader_modes.py. No larger-model evaluation has occurred.

## Latest finding — frozen Qwen text check, 25 October 2026

User authorized testing Qwen with explicit endpoint distances. Completed Training-only
sanity check on150histories (25pairs×3answers×2, selected firststored without scores),
samecases under3predeclared conditions;3syntheticillustrations separately. Frozen
pinnedQwen3-0.6B,float32/eager,MPS,greedy,thinkingoff. Noencoder/projectorloaded,
updates/download/Validation/Testing evaluation. Originalquestion50/150=33.3%
(149unchanged,1closer),simpler49/150=32.7%(149closer,1decrease),original+explicit
delta50/150=33.3%(allunchanged). One decrease paraphrase would raise49to50 only.
User20.17→27.04example incorrectlyunchanged evenwith+6.87given. Sixteenposthoc
individual generations/tenprompts reproduceoriginal3illustrations across GPUtoken,
GPUembedding andCPUtoken paths,agreewithbatch. Moretokens/twodecimals/integers
do not fix checked failures;can copyfarther but fails explicit increased→farther.
CurrentQwen+nonthinkingprompt setup is not a reliable explicit-text task reader.
Do not attribute all relationshiperrors solelytoprojector or claima modelceiling.
TextTraining vs embeddingValidation notfair directcomparison. Read
QWEN_RELATIONSHIP_TEXT_TEST.md, notebook29 and outputs/alignment/
qwen-relationship-text-2026-10-25/{results,execution_controls}.json.
Proposednext: bounded textsanitycomparison ofthinkingmode orlargercheckpoint;
NOT run/authorized/downloaded. No furtherconnectortrainingqueued. Bothinference
processes exited;notebook29readsreports,doesnotkeeptheLLMloaded.

Last reviewed: 25 October 2026. Owner: Nadim Khamis. Current status: epoch-277 movement encoder remains frozen. Evaluated the first three-task alignment-v1 candidate: generated Validation x 64.7%, y 70.0%, separation 42.0% (three-option separation 42.7%). X lost one correct case versus source, y improved; relationship learning is weak and below direct MLP54.7%. Projector-only connector/manifest exported. This is not a validated completed alignment system or evidence of tactical label-efficiency gains. See ALIGNMENT_V1.md and notebook27. No further training queued.

## Relationship investigation completed — 25 October 2026

User authorized inspecting saved v1 predictions and player/question scope.
Read RELATIONSHIP_INVESTIGATION.md and notebook28. Explicit report-only script
src/evaluation/relationship_investigation.py saves results under v1/investigation/.
No model loading/inference/fitting/training, Testing, raw audit or checkpoint changes.
All600Train/150Val relationship targets independently recomputed and agree.
All25A–D pairs; local sorted slots, not guarding assignments; endpoint separation
only, no same-team/ball/tactic questions. Qwen generated63/150 versus directMLP82/150;
bothcorrect40,MLPonly42,Qwenonly23,bothwrong45. Farther16/50 versus33/50;24of34Qwen
farther errors have strictly increasing sampled distances, so reversals do not
explain all errors. Twelveof50unchangedcases have intermediate span>1ft: endpoint
labels valid but not a description of full temporal patterns. 97/150Valpairs start
>12ft,22start≤6ft; general geometry, not specifically tactical engagements.
Perpairn6 insufficient to infer special competence/bias. Larger changes easier
descriptively; class mixes differ. Question-wording causal effect untested.
Proposed next bounded check: Training-only explicit-distance text/prompt sanity
evaluation before another long run; not run or authorized yet. New section28
reads reports/plots/all150cases only. Existing v1 remains a weak evaluated baseline.

## Working status: the idea is still being shaped

Collaboration preference: the user wants to understand the code, actions, and project structure before further building. Explain existing work in small steps. Requests for explanation do not authorize new implementation or additional audits. Wait for an explicit implementation request, and prioritize the user's ability to understand and own the research workflow.

The user explicitly clarified that the research idea is evolving and methodologies are expected to change. This document records our current understanding and possible experiments. It does not lock the project into the proposal's exact architecture, label set, alignment method, or sequence of experiments.

The current underlying idea is to learn from basic basketball player and ball trajectories, connect movement information with language-informed representations inspired by SensorLLM, and test whether this helps activity labeling. Reduced-label tactical classification is a useful initial test of that idea. Broader labeling objectives may develop as the project takes shape. Improvement on selected classes and transfer to unseen activities are different questions; neither outcome is assumed.

The available basketball dataset can support an exploratory proof of concept subject to checking usable examples. Its size and provider-generated annotations determine what results would establish, rather than invalidating the idea. Independent expert labeling is not a prerequisite for the initial exploration. The detailed controls below are recommendations for credible experiments as the method matures.

## 1. Research question

Can language-informed representations improve basketball group activity recognition when only a limited number of labeled examples are available? Can a pretrained language model also classify these activities directly from an aligned representation?

The proposal calls this **Language-Informed Representation Learning for Label-Efficient Basketball Group Activity Recognition from Tracking Data**. The slides express the hypothesis that alignment with a pretrained LLM will require fewer labels than a conventional trajectory model. This is a hypothesis to test, not an established advantage.

The primary contribution is a controlled experiment and reproducible pipeline. A neutral or negative result is still useful evidence about the evaluated method.

## 2. What the system receives and predicts

Input: a short synchronized sequence of player and ball positions. In an eligible live-play window, this represents five offensive players, five defenders, and the ball over time.

Output: a tactical category, initially intended to cover pick-and-roll, handoff, and other. Final names and mapping must follow the dataset audit.

For example, one sample might show two teammates approaching, a nearby defender reacting, and the ball remaining with one player or transferring to another. The model learns which sequence of relationships distinguishes the available categories.

Terminology:

| Term | Meaning in this project |
| --- | --- |
| Trajectory | An object's positions across successive frames |
| Temporal modeling | Learning how movement changes over time |
| Relational modeling | Learning how players and the ball interact |
| Embedding | A learned numerical summary of a trajectory or play |
| Alignment | Training a bridge that connects trajectory information to a language representation |
| Frozen model | Model weights are kept fixed during training |
| Label budget | Number of labeled training examples available to a method |
| Macro-F1 | Average of the class-specific F1 scores, giving each class equal weight |
| Zero-shot / few-shot | No task demonstrations / a small number of task demonstrations at inference |

The research begins after tracking has already been extracted. Player detection, jersey recognition, camera calibration, and YOLO are background literature or future extensions. They are outside the initial implementation. A coaching dashboard and real-time deployment are also outside the current research scope.

## 3. What the supplied documents establish

The proposal defines two experiments: downstream classification using language-informed features, and direct LLM classification. It proposes matched comparisons using the same windows, splits, labels, and reduced training-label budgets. It prioritizes macro-F1, per-class metrics, accuracy, and repeated runs.

The slides give a more specific architectural sketch: LSTM trajectory encoding, Transformer interaction modeling, a lightweight MLP alignment component, a frozen language model, and automatically generated movement descriptions. Treat this as a proposed implementation, with details still to resolve.

Local sources:

- Proposal: `/Users/nadimkhamis/Documents/Basketball Tactic Recognition Research proposal.pdf`, especially pages 11-17.
- Presentation: `/Users/nadimkhamis/Downloads/AI in Basketball - Redesigned v2.pptx`, especially slides 4-6. Slide 3 contains a literature map as an image.

## 4. Confirmed basketball dataset

The user confirmed [SkillCorner/opendata-basketball](https://github.com/SkillCorner/opendata-basketball) as the project dataset on 10 October 2026. All trajectory inputs discussed here are basketball player and ball coordinates. This confirmed URL supersedes the older link in the slides. Its README documents tracking and dynamic events for ten Spanish ACB games in 2025-2026. Season aggregates cover more games, but do not provide additional raw trajectory samples for this experiment.

The [tracking dictionary](https://github.com/SkillCorner/opendata-basketball/blob/main/docs/data_dictionary/tracking_data.md) documents 25 fps, coordinates in feet, and a court-centered origin. Tracking comes as compressed JSON Lines. Frames can have empty player arrays and an empty ball object during dead time. Player identifiers, detection flags, and estimated coordinate errors are available. Therefore the loader must check completeness and quality rather than assume every frame contains all eleven objects.

The [provider primer](https://github.com/SkillCorner/opendata-basketball/blob/main/docs/PRIMER.md) explains that Game Intelligence models derive tactical events from tracking. These are provider-generated reference annotations. They are not independently validated human labels. Without a separate expert-labeled evaluation set, conclusions should concern agreement with those annotations and efficiency under reduced annotation budgets. Claims about reducing expert annotation costs remain indirect.

The [picks dictionary](https://github.com/SkillCorner/opendata-basketball/blob/main/docs/data_dictionary/picks.md) groups pick-and-roll and pick-and-pop and includes `handoffPick`. The [handoffs dictionary](https://github.com/SkillCorner/opendata-basketball/blob/main/docs/data_dictionary/handoffs.md) describes handoff events and their participants. We cannot automatically equate every pick with a strict pick-and-roll, or assume the two positive categories never overlap.

Recommended initial policy: use mutually exclusive, unambiguous on-ball-screen and handoff examples; exclude combined or ambiguous cases and report their counts. If the dataset cannot support a strict pick-and-roll distinction, use an accurate broader class name and discuss that change with the supervisor. Other means no supplied target annotation in the selected window, not proof that no tactic occurred.

The release has now been imported at commit `4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66`: 64 verified source files, approximately 396.4 MB. Raw event files across the ten games contain 1,520 picks and 417 handoffs. These are unfiltered record counts, not mutually exclusive training samples. One game (`114099`) has been structurally inspected and its first pick matched to a tracking frame. A 125-frame example window was saved. Usable training-class balance, full data quality, and learned alignment quality remain unmeasured. See DATASET_GUIDE.md and `outputs/data_inspection/dataset_summary.json`.

## 5. Proposed architecture

### Conventional model

`Trajectory window -> shared LSTM per object -> Transformer across objects -> team-wise pooling -> classifier`

The LSTM summarizes each object's movement over time. The Transformer lets that summary incorporate other players and the ball. Pooling combines the offensive team, defensive team, and ball into a play representation. The classifier predicts the class.

This is a NETS-style baseline inspired by [Hauri and Vucetic](https://arxiv.org/abs/2209.00451). A full reproduction would require matching their original training procedure and data conditions. Our smaller study should identify deviations explicitly.

### Language-informed model

Recommended main route:

1. Train the trajectory encoder on a training-only self-supervised movement task, such as predicting short future displacements. Give the conventional comparison the same pretraining opportunity.
2. Generate factual movement descriptions from the same training trajectories without consulting tactical event labels. Describe approach, separation, relative motion, and ball proximity or estimated possession changes.
3. Use an MLP projector to turn trajectory features into a small sequence of continuous vectors matching the chosen language model's input dimension.
4. Train the projector, initially with the trajectory encoder and LLM frozen, so the LLM can predict the paired movement description. Mask prompt positions in the language loss. If frozen trajectory features prove inadequate, test updating the encoder as a separate, reported condition.
5. Extract pooled LLM hidden states conditioned on projected trajectory vectors and train a small tactical classifier using each label budget.
6. Test the same trajectory-prefix interface with a constrained classification prompt for direct LLM inference.

This route follows the general sensor-to-language motivation of [SensorLLM](https://aclanthology.org/2025.emnlp-main.19/), but adapting it to basketball is experimental work. No compatible pretrained basketball encoder has been selected.

The projector is a learned translator. Matching vector dimensions alone does not make numerical features meaningful to an LLM. Alignment training must establish that connection.

Direct continuous-vector injection requires a compatible model interface. [Hugging Face's Llama documentation](https://huggingface.co/docs/transformers/model_doc/llama) describes `inputs_embeds`; confirm forward and generation behavior for the exact selected checkpoint. Freezing LLM weights still requires gradients through its computations while training the projector and can consume substantial memory.

A simpler alternative aligns trajectory vectors with pooled text representations using a contrastive loss. That tests language-informed features, but does not by itself establish that a generative LLM can read those vectors as a prefix. Likewise, passing text descriptions to an LLM is a useful separate comparison, not evidence that continuous embedding alignment works.

## 6. Proposed language and tools

These are recommendations, not installed or user-confirmed dependencies.

| Technology | Purpose |
| --- | --- |
| Python | Main language for data processing, models, and experiments |
| PyTorch | LSTM, Transformer, projector, losses, and training. See official [LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.rnn.LSTM.html) and [TransformerEncoder](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoder.html) APIs |
| Hugging Face Transformers | Load a frozen language model and access embeddings/hidden states |
| NumPy and pandas | Numerical features, event tables, and data inspection |
| scikit-learn | Simple baselines and classification metrics |
| Matplotlib | Court trajectories, confusion matrices, and label-efficiency curves |
| Marimo | Main interactive Python workspace for exploration, explanations, and eventual experiments/presentation |
| Python scripts and YAML/JSON configs | Repeatable preprocessing, training, and evaluation |
| Git and Markdown | Version history and persistent research documentation |

Keep the initial dependency set small. Use local JSON/CSV results before adding an experiment-tracking service. A web framework, database, or JavaScript frontend is unnecessary for the research pipeline.

Select an open-weight language checkpoint after measuring hardware capacity, checking its license, testing the embedding interface, and validating performance on factual movement descriptions. The precise model, package versions, batch sizes, and precision remain open. CPU work can cover inspection and small baselines. Frozen-LLM alignment may require a suitable GPU environment. We have not measured this computer's capacity.

## 7. Experimental interpretation

The main outcome is macro-F1 as a function of available training annotations. Compare 100%, 50%, 25%, and 10% where each class still has enough samples. Hold validation and test data fixed and publish absolute class counts.

All training-stage supervision counts toward the budget, including tactical labels used to pretrain an encoder, construct descriptions, or choose few-shot demonstrations. Pretraining a representation using the full tactical label set and then claiming a 10% label experiment would be misleading.

Game-level splits reduce leakage from neighboring or overlapping windows. Fit normalization and pretraining on training games. Do not use held-out games for alignment. Event names, coverage annotations, participant roles derived from target events, and tactical labels must not become model inputs or description content. Roles and possession must be inferred using input information available at inference, or separately evaluated and disclosed.

Direct zero-shot inference means zero downstream tactic demonstrations, not an entirely untrained adapter. Few-shot examples must come from the allowed training budget. Explanations generated by an LLM do not independently validate its reasoning.

Positive results support only the tested classes, annotations, dataset, and configuration. The method may show no improvement. Tracking errors, label errors, a small number of games, and missing events all limit interpretation.

## 8. Open decisions and status

Agreed half-court inventory, 10 October 2026: user accepted NETS's all-ten-players-in-offensive-half criterion and requested usable counts for splitting/training. Added reusable `src/data/window_audit.py` behind marimo section 6, saved `outputs/data_inspection/two_second_halfcourt_audit.json` and `TWO_SECOND_HALFCOURT_AUDIT.md`. Rules: complete finite 51-snapshot two-second windows, detected/extrapolated accepted, consecutive frames, same ten IDs/period/unique possession, all ten strictly in offensive half at each snapshot. Possession `leftHoop` supplies orientation; shooter x at shot starts agrees in 1,448/1,455 checkable shots, with both sides supported in every game. Rotation multiplier toward negative x is recorded per usable run; normalized tensors are not built. Measured 2,021 usable runs, 357.6 minutes, 9,575 disjoint-snapshot movement windows, 18,480 stride-25 windows; 1,268 eligible pick and 388 handoff event windows. Excluding combined flags/opposite target centers within the two-second input leaves 1,185 pick and 309 handoff candidates, not finalized labels/independent sample counts. All qualifying ball positions have false detection flags and are retained. Whole-game split controls preview a revisable sorted-ID 6/2/2 allocation; no split is frozen. Self-supervised future prediction still needs additional target frames, so movement-window counts are not yet pretraining-pair counts. No model training, smoothing, interpolation or other-class sampling was performed.

Current viewer update, 10 October 2026: user requested multiple labeled/arbitrary windows, including overlaps, to inform preprocessing choices. Section 5 now has searchable event selection across frame-referenced families, arbitrary starting frame, and Previous/Next stepping (1/12/25/50 frames). Each window retains 51 frame slots spanning two seconds. Missing-source slots have empty placeholders, never invented coordinates. All annotation centers in the window are listed, and the HTML viewer reports completeness, lineup changes among complete snapshots, and period boundaries; trails split at missing coordinates/period changes. No single training label or quality policy is imposed. Editor startup remains manual but exploration updates now autorun; restart existing servers to load the configuration. Verified default pick, another handoff, 25-frame navigation with 26 shared snapshots, arbitrary frame zero with empty player arrays, and absent-source slots. The earlier first-pick-only/reject-incomplete viewer description below records its initial version, superseded by this update.

Two-second visualization implemented with user authorization on 10 October 2026. Notebook section 5 reads 51 consecutive snapshots (25 before, event frame, 25 after) spanning exactly two seconds around the selected game's first pick. It checks completeness, period consistency, and stable five-player identity sets per team. The embedded `notebooks/assets/tracking_viewer.html` follows IDs and offers slider/playback, x/y trails for all players and ball, current xyz/speed/detection table, and ball height. Raw orientation is preserved; the diagram is a coordinate plane, not a calibrated video overlay. Verified notebook execution and browser midpoint/end/animation using game 114099, frames 1817-1867. No new packages, training tensors, or models were added. This exploratory duration does not finalize the LSTM window.

Paper review, 10 October 2026: user supplied local `2209.00451v1.pdf` (NETS) and `2410.10624v4.pdf` (SensorLLM). NETS sections 3-4 use two-dimensional player/ball position histories, LSTM trajectory embeddings, ball/offense/defense role encodings, relational attention, and team-wise sum pooling. Its pretraining predicts future velocity vectors from position histories. Its inputs are 10 time steps at 0.12-second spacing after factor-three downsampling (described as 1.2-second sequences), not our proposed five-second windows. SensorLLM sections 3.1-3.3 use frozen Chronos time-series embeddings, an MLP alignment module, frozen LLaMA3-8B, automatically generated trend QA targets, and a downstream classifier. It does not use a basketball LSTM encoder, and prompt-based/zero-shot activity classification is future work in its limitations section. Our combination remains a proposed adaptation, not a reproduction. Initial recommended movement inputs remain x/y; speed and ball height are variants. Decide input duration, sampling, coordinate scaling, independently available role information, and the encoder-to-language representation before implementation. Do not copy per-channel instance normalization without considering loss of shared court geometry.

GitHub repository established on 10 October 2026: `https://github.com/nkhkh/basketball-tactic-research` (private). The user explicitly selected the `nkhkh` account. Version control includes documentation, scripts, the marimo notebook, dependency records, and small inspection outputs. Raw/processed data, virtual environments, marimo caches, and model checkpoints are excluded. The original empty repository mistakenly created under Nadim-Khamis received no project files and is not this project's remote.

Dataset learning and representation options are documented in DATA_REPRESENTATION.md. Proposed first representation: complete 125-frame windows, stable home/away player slots plus ball, horizontal coordinates, and separate labels/metadata. No new representation code has been implemented. Keep ball height, derived features, attack-direction normalization, and language target construction as open choices. The existing first-pick example has opposite coordinate signs in event location versus tracking; investigate that convention before fusing locations.

Latest readiness check: all 64 file checksums were reverified and all ten compressed tracking files read successfully. Every supplied pick/handoff event center matches a complete tracking frame with the named participants present. Exploratory 125-frame windows have complete coordinates and a stable ten-player set for 1,496 picks and 407 handoffs. Relevant data exists for a pilot. These checks do not establish label accuracy, finalized sample counts, or model performance. Paired movement-language descriptions still need to be constructed if required. See `outputs/data_inspection/DATASET_AUDIT.md`.

Open: class definitions, combined-event policy, usable counts, window length, input features, split assignment, pretraining objective, exact LLM, compute environment, course deadline, and whether an expert audit is feasible.

The proposal's publication venue and deadline have not been independently verified and should not be used as the working project deadline yet. The literature map and proposal also use different years for some references, so bibliographic cleanup is needed before submission.

Completed: document review, dataset documentation checks, proposed architecture, saved planning files, complete source dataset import with checksums, and initial one-game structural inspection. Source provenance is recorded in `data/raw/skillcorner/IMPORT_MANIFEST.json`. Raw files are excluded from project Git history.

Marimo setup completed with explicit user authorization on 10 October 2026: Python 3.11 project-local `.venv`, marimo 0.25.1, pinned dependencies, and `notebooks/research.py`. The starter notebook explains loading metadata/events and reading one tracking frame; it successfully executed against the existing dataset. It does not invoke import or audit utilities. Read MARIMO_GUIDE.md for launch instructions and manual execution settings. Use this notebook as the primary interface and expand it gradually after explaining each step.

Not started: model-library installation, training-dataset preprocessing, model code, training, evaluation, or manuscript revisions. The import and inspection scripts use Python's standard library. Marimo and its dependencies are installed; PyTorch and additional data/plotting libraries are not yet installed.

## Data preparation update — 11 October 2026

User authorized valid-only visualization and actual preparation. Implemented
`src/data/preparation.py`, marimo sections 7–8, and `DATA_PREPARATION.md`. Exported
normalized x/y windows under `data/processed/two_second_v1/` with shape [51,11,2],
stable sorted offense/defense IDs and ball, canonical attack toward negative x.
All ten players remain in the attacking half; user explicitly reconfirmed ball
coordinates must be complete but ball may cross midcourt. Height/speed/detection
remain separate; no interpolation or fitted scaling. Provider possessions supply
roles/direction, an assumption to disclose. Raw files preserved.

Saved provisional sorted-game 6/2/2 allocation in the prepared manifest and
`configs/data_preparation.json`; compact report in preparation_summary.json.
Verified zero source games/frames/possessions/events shared across partitions.
9,575 disjoint movement windows and 1,268 pick/388 handoff candidates exported
as separate overlapping collections (11,231 records, not independent samples).
Combined/cross-target flags retained; no final labels or other class. No future
prediction pairs, PyTorch models or training. Preparation reruns only through
an explicit notebook button; browsing reads saved exports. All exported records
and full notebook execution verified. Earlier statements that normalized samples
or saved splits do not exist are superseded by this update; the split is still
revisable and not frozen for evaluation.

## NETS-style movement pairs — 11 October 2026

User authorized a separate first-trial notebook for preparing movement-learning
data with NETS sampling and beginner explanations. Added
`notebooks/movement_pretraining.py` (exploration notebook preserved), reusable
`src/data/movement_pairs.py`, and MOVEMENT_PRETRAINING.md. L=10 input positions,
every third 25-fps raw frame (dt=.12s); nominal 1.2s segments have 1.08s
first-to-last position spans, history stride 30 raw frames. H=10 default with
H=20/40 alternatives exported. Future targets are stepwise x/y velocities,
not scalar speed. Full raw history+future interval is complete, stable-ID,
same possession/period and all-ten-player attacking-half; ball can cross midcourt.
Provider possessions with endpoint span under 3 s excluded. All objects rotated
together; no fitted scaling, smoothing or tactic-label-based sampling.
NETS adaptations include provider possession boundaries, ACB data, additional
continuity checks and per-run downsampling anchoring. Not a full reproduction.

Saved pairs under ignored `data/processed/nets_movement_v1/` with manifest
source intervals, audit/split hashes and provisional existing whole-game split.
Counts train/val/test: H10=9324/2879/2881; H20=8106/2486/2499;
H40=5912/1798/1812. Inputs are disjoint within each horizon; futures can overlap
other examples inside a game, never across partitions. Horizon collections reuse
movements and are not additive independent examples. Five meaningful unit tests
and validation of all 37,697 records passed, including velocity integration.
Notebook explains selection, shows arrays and true past/future, calculates
velocity and optionally converts to tensors only if PyTorch is installed.
No PyTorch installation, models or training yet. Rebuild explicitly gated;
ordinary browsing reads cached exports. Earlier claims that future pairs do
not exist are superseded. Methodology and split remain revisable.

## PyTorch setup and trainable movement model — 11 October 2026

User authorized installing PyTorch and preparing the model/training code for a
later training run, with beginner explanations and documentation. Installed and
pinned torch 2.14.1 and numpy 2.4.6 in the existing Python 3.11 environment.
Added src/data/torch_dataset.py (partition-specific tensor Dataset/DataLoader,
manifest provenance checks), src/models/movement.py (shared LSTM, role indicators,
Transformer, three shared role heads and group pooling), configs/movement_model.json
and src/training/movement.py (joint velocity-MSE training and validation, Adam,
gradient clipping, validation-selected checkpoints and run provenance).
This is a small NETS-style CPU trial: LSTM hidden 64, model dimension 96, two
Transformer layers/four heads, batch 32, H10, Adam 5e-5, proposed five epochs.
Role projection and standard PyTorch Transformer are disclosed adaptations.
Notebook sections 7–9 explain tensors/model/training; model preview is explicitly
gated, eval/no_grad only. train_movement requires allow_weight_updates=True;
no notebook cell calls it. Training and Validation only; Testing stays separate.
Read PYTORCH_GUIDE.md. Nine unit tests passed including synthetic gradient flow,
role-permutation behavior, no validation updates and explicit training opt-in.
Real H10 Training loads 9,324 examples and completes a forward/MSE calculation;
marimo static check and full notebook export passed. No real-data optimizer
updates, research training, learned checkpoints, language alignment or tactic
classification have run. Synthetic optimizer checks only test the code. Earlier
statements that PyTorch/models/training code are unimplemented are superseded.
Methodology, data split and model sizes remain revisable; continue learning-first.

## First movement training completed — 22 October 2026

User explicitly authorized a real-batch training check followed by the full first
training run. Completed first-training-2026-10-22: five epochs, H10, all 9,324
Training examples / 2,879 Validation examples, existing small CPU model/config.
A disposable model first received one real Adam update (eval MSE 25.0696 to
24.9901), verifying LSTM/Transformer/head changes. Full training started fresh.
Best epoch 5; validation velocity MSE 19.8479 untrained to 15.1610 trained;
constant-velocity baseline 15.3443. Trained ADE/FDE 2.5067/4.4386 feet; baseline
1.6660/3.7949 feet, so position forecasting still favors the baseline. Lower
velocity MSE alone does not establish superior forecasting or tactic recognition.
Losses still falling; five epochs do not establish convergence. No Testing
evaluation, language alignment or classifier training. Provisional game split
unchanged; no reimport or preparation. CPU epoch loop/final evaluation 21.5 s.

Read FIRST_TRAINING.md and outputs/training/first_training_2026_10_22.json.
Weights/provenance/history saved under ignored outputs/checkpoints/movement/
first-training-2026-10-22/. Saved best checkpoint reloaded and evaluated.
Training function now saves diagnostic step, initial/final validation metrics,
constant last-observed-velocity baseline, integrated ADE/FDE and timings.
Explicit CLI: python -m src.training.movement --run-name NEW_NAME --train.
Existing run names cannot be overwritten; new runs start fresh, not resume.
Notebook section 9 explains training and new section 10 reads saved results;
opening/browsing/preview never restarts training. Full notebook export and static
check passed. Ten unit tests passed including known-answer displacement metrics.
Earlier no-real-training/no-learned-checkpoint statements are superseded.
Methodology remains evolving; explain results before further experiments.

## Full movement run and beginner notebook — 22 October 2026

User requested moving beyond the short trial to complete training/testing even
if slow, with all technical terms explained inside the notebook for a non-AI
student. Completed full-training-2026-10-22 from fresh seed-42 weights with the
same architecture/H10/game split: 9,324 Training, 2,879 Validation, 2,881 Testing.
New configs/movement_full.json: max 200 epochs, early-stopping patience 15,
absolute min_delta .001, LR halving with plateau patience 5 (after six bad epochs),
minimum LR 1e-6. No smoke step repeated. All LSTM/Transformer/heads trained jointly.
Completed 200 epochs / 58,400 updates; reached predefined cap, not early stopping.
Best Validation epoch 198; plateau/global convergence not established. Initial
LR 5e-5 became 2.5e-5 at epoch 152. Epoch loop/final Validation took 778.4 s.
After all selection/stopping, reloaded best checkpoint and evaluated Testing
once with explicit opt-in. No test-driven tuning in this run. Testing is now
an exposed benchmark; disclose this in future experiments and do not claim it
is unseen when making later choices. run_epoch still rejects Testing data.

Validation model MSE/ADE/FDE: 7.3206/1.1666/2.5633; baseline
15.3443/1.6660/3.7949. Testing model: 7.1258/1.1387/2.4890; baseline
15.0471/1.6278/3.7016. MSE units (ft/s)^2, distances feet. Testing improvements
52.6% velocity MSE, 30.0% ADE, 32.8% FDE versus constant last observed velocity.
One seed, two Testing games; correlated windows, provider-derived roles and
aggregate ball/player metrics remain limits. No tactic classifier/language alignment.

Read FULL_TRAINING.md and outputs/training/full_training_2026_10_22.json; weights
and logs under ignored outputs/checkpoints/movement/full-training-2026-10-22/.
Original pilot preserved. CLI supports --config configs/movement_full.json and
separate --evaluate-test; no repeats needed to inspect saved results. Code hashes
recorded with config/data provenance. Eleven code checks passed including a
controlled stopping/scheduler/checkpoint-order test; full notebook export/static
check passed. Notebook section 11 embeds TRAINING_WALKTHROUGH.md in full, covering
all key technical terms, tensor shapes, architecture, code operations, batches,
epochs, gradients, loss, optimizers, stopping and metrics. Section 12 displays
saved full-run learning curve, scores and epoch history with read-only refresh.
No notebook cell automatically trains or reevaluates Testing. Earlier statements
that Testing was untouched or only five epochs exist are superseded.

## Validation follow-up in progress — 22 October 2026

User authorized three follow-ups: rolewise Validation diagnostics/paths, two
matched seed repeats, and conditional longer training, plus worked LSTM and
Transformer examples inside marimo. Seed 7 then seed 123 are running sequentially
with the original 200-epoch config (only seeds changed), eight CPU threads, no
Testing evaluation. Runs validation-seed-7-2026-10-22 and validation-seed-123-2026-10-22.
Original seed-42 Validation improved 3.7% over its last 50 epochs relative to the
previous 50 and best epoch198 was recent, satisfying declared >=1% extension gate
with new best in final15. Saved outputs/training/extension_decision.json.
Validation-only extension is running from original best198 to max total400,
same optimizer/scheduler/stopping settings. Legacy source lacks RNG/scheduler
snapshot; src/training/continuation.py explicitly requires legacy opt-in, restores
weights/Adam, reconstructs scheduler from saved Validation history, restarts RNG/
shuffling and discloses warm restart. New best.pt/last.pt retain full scheduler,
Torch/loader RNG, early-stop state/history for exact CPU epoch-boundary resume.
A split-versus-uninterrupted synthetic test passed bit-for-bit; 13 code checks pass.
Do not mistake the legacy extension for exact uninterrupted training.

Original-checkpoint Validation diagnostics saved under outputs/training/
validation_diagnostics/: role/per-game metrics, nine Matplotlib trajectory plots,
actual embeddings and artificial input demonstrations. Attackers ADE/FDE
.9736/2.2557 ft; defenders .9431/2.1480; ball 3.2496/6.1783. All improve versus
constant velocity; individual forecasts can be worse. Plots selected at10/50/90th
percentile window ADE, fixed slots0/5/10; disclose selection. Matplotlib3.11.2
installed/pinned for standard figures. New notebook13 role diagnostics/plots,
14 worked LSTM/Transformer lesson with saved outputs,15 follow-up summary loader.
No Testing replay, no data reimport, no labels/classifier/language alignment.
Final seed/extension results still pending; update this log when they finish.

## Validation follow-up completed — 22 October 2026

All three authorized follow-ups finished. Matched 200-epoch runs for seeds42/7/123
use identical data/split/config except seed, core source hashes, Torch version and
eight-thread settings. Selected epochs198/197/196 respectively. Validation
MSE7.3206/7.3803/7.4200; ADE1.1666/1.1627/1.1754 ft; FDE2.5633/2.5565/2.5743 ft.
Mean +/- sample SD across seeds: MSE7.3736 +/- .0500, ADE1.1683 +/- .0065 ft,
FDE2.5647 +/- .0090 ft. Scores are stable on this split; no game-level significance
or embedding/classification quality is established. This is not an ensemble.

Conditional seed42 warm restart from original selected198 added80 epochs/23,360
updates and stopped at278 using15-epoch meaningful-improvement patience. Numeric
best epoch277; MSE7.1815, ADE1.1309 ft, FDE2.5098 ft. Tiny numeric improvements
after263 did not reset .001 patience. Compared with original: MSE improves1.90%,
ADE3.06%, FDE2.09%; modest gains support ending this extension. Old199–200 are
not part of the branch. Optimizer restored, scheduler reconstructed from old
Validation history, RNG/shuffling explicitly restarted because legacy state absent.
Native continuation snapshots now support exact CPU epoch-boundary resumption
with compatible code/data/runtime. Original checkpoints preserved.

Lowest Validation-MSE candidate: outputs/checkpoints/movement/
validation-extension-seed-42-2026-10-22/best.pt (epoch277). No new Testing score
exists for this candidate or seed repeats; Testing was not reevaluated. Historical
original seed42 Testing scores must not be attributed to new models. No language
alignment/classifier work started. Later movement-only/language comparisons should
use the same chosen movement encoder; architecture/methodology remain revisable.

Read VALIDATION_FOLLOWUP.md and outputs/training/validation_followup.json.
Notebook13: original checkpoint role diagnostics/nine selectable paths;14: real
LSTM/context outputs plus disclosed artificial examples;15: matched-seed stats,
learning curves and separately labeled continuation. All are read-only saved
outputs, with refresh gated and no auto-training. Thirteen code checks passed
(role aggregation, exact split/uninterrupted resume, original model/data checks);
static/full notebook execution verified. Matplotlib3.11.2 pinned for figures.
Final report assembler verifies matching data/config/core hashes and does not
load models or Testing data. Earlier in-progress status is superseded.


## Frozen encoder selection — 22 October 2026

User authorized saving the selected encoder for later language alignment.
Exported epoch 277 from the seed-42 Validation extension to
`outputs/checkpoints/encoders/movement-epoch-277-v1/encoder.pt` (local, ignored).
173,504 parameters: shared LSTM, role projection, Transformer; forecast heads
and optimizer/resume state excluded. All source checkpoints preserved.
Selection: lowest observed Validation velocity MSE, 7.181462, with ADE 1.130925 ft
and FDE 2.509789 ft. This is movement selection, not proven best tactic/language
features. No additional Testing evaluation; original Testing scores do not apply.
Read FROZEN_ENCODER.md and outputs/training/frozen_encoder_manifest.json.
`src/models/frozen_encoder.py` loads with requires_grad=False, eval mode maintained
when a parent trains, and no-gradient feature extraction; future connector gradients
remain enabled outside the encoder. Outputs individual/context/pooled preserved.
Round-trip equality and connector-only gradient test passed, plus exact feature
match to source on one real Training sample. Notebook section 16 explains the
selection, code, freezing and later use; it reads saved documentation only.
Language alignment, choice of pooled versus object features, and classifiers
remain unimplemented and require a subsequent explicit experiment design.


## Frozen-embedding inspection and probe — 22 October 2026

User explicitly authorized building/running inspection and a diagnostic probe.
Read EMBEDDING_PROBE.md, configs/embedding_probe.json and
outputs/training/embedding_probe_v2/report.json. New reusable code is
src/evaluation/embedding_probe.py; no new dependencies. Only Training and
Validation source exports read. Encoder epoch277 remains frozen and unchanged;
no new Testing evaluation or language alignment. This supersedes statements
that no diagnostic classifier has been trained, but no final tactic model exists.

Closed provider-family picks-versus-handoffs probe; picks includes pick-and-pop,
not strict P&R. Exclude saved combined/opposite-center flags, choose earliest
clean event per possession regardless of class: Training565 (450/115),
Validation184 (135/49), six/two whole games. Uses all565 Training labels and184
Validation labels; all supervised IDs recorded. These are now consumed supervision,
not a low-label result. Ten input offsets12..39 step3 from existing complete51-frame
windows, event approximately centered, first-to-last1.08s. Retrospective diagnostic,
no future prediction targets or event metadata as features. Eligibility follows
existing2s exports, not additional H10 future/3s-possession pretraining constraints.

Fixed Training-only standardization, class-weighted linear logistic probe with
L2=.01, LBFGS max500; no Validation tuning/stopping/threshold selection. V1 Adam
objective oscillated; V2 optimizer chosen for Training convergence supersedes V1,
even though trained-feature Validation score is lower. Both versions preserved.
Final fits61–77 objective evaluations, maxabsgradient<3e-5. Encoder-only artifact
hash unchanged. Four focused tests pass (selection, scaling/metrics, permutation
invariance, Training-only fit/convergence).

Final Validation balanced accuracy: trained pooled70.33%; random encoders
seeds42/7/12370.61/70.24/73.30%; simple113-dimensional coordinate features78.78%;
shuffled-label controls45.77/48.45/47.44%; majority50%. Trained macroF169.66%,
confusion rows actual picks/handoffs [[110,25],[20,29]]. Trained Training balanced
accuracy94.69%; per-game Validation79.15%/61.04%, versus geometry79.66%/76.30%.
Conclusion: selected data have label-associated signal, but this probe does NOT
show tactic-classification benefit from movement pretraining. No claim of expert
label accuracy, semantic understanding, significance or generalization to new tactics.

Nearest-neighbor retrieval uses Training-standardized Euclidean features, Validation
queries against Training references. Four saved2x4 scene figures, one temporal-median
query per Validation game/class selected without scores. Class-balanced same-label
fraction among3 neighbors: trained58.8%, random42 54.8%, geometry61.2%; descriptive,
not independent evidence of tactic understanding. Notebook17 explains final probe,
metrics/confusion/per-game results and detailed code flow;18 selects saved figures.
Opening/browsing never fits probes. Local weights/features under ignored
outputs/checkpoints/probes/embedding-probe-v2/. Explicit run opt-in; no overwrite.

Discuss pooling/object representations and temporal coverage before a large
alignment run. Pooling loss, window duration, objective and game differences are
hypotheses for the limits, not established causes. Further experiments are not
authorized merely by this diagnostic; retain honest baselines and learning-first pace.


## Interpretation and progress log clarified — 22 October 2026

User requested recording completed work and our discussion in the notebook.
Added read-only section19: chronology, measured forecasting results, frozen probe,
supported claims, NETS comparison and proposed language-alignment stage. Opening
it does not train or evaluate anything. EMBEDDING_PROBE.md interpretation updated.

Key clarification: forecasting context features support better-than-constant-velocity
prediction; this does not establish preservation of all input details, equivalent
information in pooled vectors, or classification benefit. Our frozen linear probe
is not NETS's downstream encoder fine-tuning. NETS sections6–7/Figure6 show that
classification fine-tuning follows pretraining and describe indistinct clusters
from prediction-only features. Do not frame our probe as a failed replication.
No pretrained-versus-random encoder fine-tuning comparison has been performed.

We do not need to reproduce NETS or prove classification transfer before trying
language alignment. Existing forecasting evidence justifies that exploratory
next stage; do not present further probes/fine-tuning as prerequisites. Keep
current negative probe result and baselines for later matched-label comparisons.
Pooled/object feature choice, factual description rules, model/hardware and the
alignment experiment remain open. No new implementation, training, audit,
Testing evaluation or language alignment was authorized by this documentation
request. Continue at the user's learning-first pace.


## One real trajectory–text example — 22 October 2026

User authorized generating a representation example inside the running experiment
notebook. Added read-only section20 in notebooks/movement_pretraining.py. It
selects the first Training H10 history (114086:614:h10), frames614–641, ten
samples every.12s, first-to-last1.08s; independent of browsing controls and tactic
labels. Loads the saved epoch277 encoder with hash/source-manifest verification
and inference only. Uses input_xy exclusively, not future_xy or target_velocity.

Displays source/frame traceability, A1 positions and distances, eleven actual
96-value Transformer-context vectors (six-value previews; full vectors/xy in an
expandable record), three proposed QA targets and their numerical evidence,
formulas/code explanation, and a schematic identified-object-prefix interface.
A1..A5/D1..D5 are window-local slot names. Object-level11x96 features are a proposed
starting point for alignment, not a finalized choice or demonstrated improvement.
No projector, LLM, optimizer, loss or alignment collection implemented; no training
or Testing evaluation. Ordinary example display computes one frozen inference
and elementary observed-coordinate facts; it performs no writes/rebuild/audit.

Actual example: A1 dx=-6.98ft,dy=1.72ft,path7.20ft,average6.66ft/s; A1–A2
separation32.53/31.76/31.49ft at0/.48/1.08s; ball–A1 sampled distance.86–2.09ft.
Targets use fixed wording and rounded measurements, not unreviewed near/stationary
thresholds. Bounds apply to sampled planar distances only, not intermediate times
or possession inference. Three questions reuse one observed movement; not three
independent samples. Audit facts are not intended as language-model input hints.
Full notebook execution/static check and actual sample shapes/answers verified.
Future text generation rules, model/hardware and training remain to discuss.


## Complete eleven-object alignment example — 22 October 2026

User requested expanding notebook section20 beyond A1 to cover A1–A5, D1–D5
and Ball. Same fixed Training source114086:614:h10 and frozen epoch277; same
observed inputs only. Replaced the three-question preview with full-scene coverage:
11 movement QA records,55 unique unordered-pair relationship QA records
(10 offense–offense,10 defense–defense,25 offense–defense,10 player–ball), and
one whole-scene summary explicitly naming all eleven objects:67 QA records
about ONE history, not67 independent movements.

Displays all11 movement summaries/QA,110 observed positions,11 actual96-value
context vectors with explicit slot/name bindings, all55 relationship measurements
and expandable QA, full-scene target and complete auditable record. The proposed
prefix lists every identified object vector explicitly; every focused/scene
question uses the same full11-vector scene. Text markers are extra language
tokens, not additional measured movement vectors. Projector/LLM remain schematic,
not instantiated. All-text targets derive from coordinate formulas, never from
LLM output, target labels or future positions. No training, Testing, raw audit,
new packages or full alignment-collection generation.

Verified67 unique questions,all11 object bindings and finite96-value vectors,
all pair-family counts,all path lengths/speeds and550 pair distances independently
with math.dist. Full notebook execution and static check passed. Guide updated.
This exhaustive demonstration does not fix training expansion at67 questions:
future sampling should balance object/question families. Anonymous names are
local to each window. Sampled distances/paths are planar; nearest player is not
possession or a defensive assignment. Prior A1-only example description is
superseded by this full-scene example.


## Apple GPU compatibility confirmed — 22 October 2026

User asked how to confirm GPU compatibility. Hardware screenshot confirms Apple
M4 Pro MacBook Pro14-inch(Nov2024),24GB memory,macOS27.0.1; do not retain serial.
Project Python3.11.15/torch2.14.1 on arm64 reports MPS built=True. Availability
is False inside the restricted execution sandbox but True outside it. Escalated
compatibility check allocated a float32 matrix on mps:0, performed matrix
multiplication and a scalar loss, backpropagated and synchronized successfully.
Loss223.0; finite gradients exactly matched the expected [[38,54],[86,122]].
Basic GPU computation/autograd is confirmed; this does not establish that every
LLM operation, dtype or memory/batch configuration is supported or fits. A real
selected-LLM forward/backward check remains necessary before alignment training.
No installs, model downloads, optimizer updates or research training occurred.
Future GPU commands may require the same host access; do not interpret a
sandbox-only mps_available=False as incompatible hardware.


## Local LLM setup completed — 22 October 2026

User explicitly authorized setting up the LLM. Installed/pinned Transformers4.57.6,
huggingface_hub0.36.2,safetensors0.8.0 plus locked dependencies; existing torch2.14.1
unchanged. Downloaded public Qwen/Qwen3-0.6B at exact revision
c1899de289a04d12100db370d81485cdf75e47ca under ignored outputs/checkpoints/llm/.
Apache-2.0 model card; token=False download and trust_remote_code=False loading.
configs/language_model.json records revision/cache/settings. Loader is local-only;
explicit CLI download restoration is available, never automatic on notebook open.
Read LLM_GUIDE.md and outputs/llm/setup_verification.json.

Added src/models/language.py: frozen local backbone/tokenizer loading, greedy
text-only generation through inputs_embeds, proposed shared96→512→1024 projector,
and explicit11-object prefix/answer-mask assembly. Only marker text identifies
A1–A5,D1–D5,Ball; no team pooling. src/evaluation/language_setup.py verifies the
interfaces with no optimizer. Disposable random projector was NOT trained/saved.
This is setup scaffolding, not an implemented alignment training procedure or
an automatically generated QA collection. No new Testing evaluation occurred.

Actual M4 Pro MPS check used float32/eager attention. 596,049,920 frozen LLM
parameters; input vectors1024. Ordinary IDs versus embedding-table input logits
matched exactly(maxdelta0). Real Training history114086:614:h10 context[1,11,96]
was projected to[1,11,1024]; all4 projector parameter tensors and all11 object
vectors received finite nonzero gradients through the frozen LLM. Answer tokens
only supervised; prefix masked-100. Projector values unchanged, LLM parameter
versions unchanged/no parameter grads, epoch277 artifact checksum unchanged.
Optimizer updates0. No learned alignment checkpoint exists. The movement encoder
ran on CPU for this check; projector/LLM forward/backward ran on MPS.

Observed text generation correctly defined trajectory; worded arithmetic,
France-capital and repeat-ready responses worked. Numeric 'What is 2 + 2? Answer
with only the number.' returned '2'; retain this failure. CPU/MPS and ID/embedding
diagnostics agreed, while 'What is two plus two?' returned four. These are simple
sanity checks, not a model benchmark. Treat0.6B as an integration candidate,
not a proven final research backbone. Explicit use_model_defaults=False and
do_sample=False prevent Transformers from substituting model sampling defaults.

Final warm-cache timing: load1.70s, five text previews together1.11s, one full
forward/backward.277s, whole check3.80s including file hashes. End-of-check MPS
allocated2.24GiB/driver4.02GiB, not peak or a full-training/batch capacity guarantee.
19 unit checks, pip dependency check, marimo static/full notebook execution passed.
Notebook21 reads saved checks/guide; a run-button-gated text-only preview loads
cached weights and frees model references after generation. Preview receives no
movement data and is not an aligned basketball interpreter. Opening/browsing
never loads the LLM automatically or starts training. No additional packages
or model downloads are needed merely to read saved results.


## Prompt wording and preview lifecycle clarified — 22 October 2026

User requested documentation updates and a GitHub push of current changes.
Recorded the completed paired inference check in outputs/llm/prompt_wording_check.json
without rerunning inference: same pinned Qwen3-0.6B, MPS, greedy settings.
'What is 2 + 2? Answer with only the number.' returned '2'; user-suggested
'What is 2 + 2? Answer only with the sum of the numbers.' returned
'The sum of 2 + 2 is 4.' New wording fixes this arithmetic instance but not
answer-only formatting. Original prompt remains valid; do not claim wording
fully explains/remedies model reliability. Preserve original setup report.

LLM_GUIDE.md/notebook21 now explain this result and lifecycle: preview is one
standalone question, no retained conversation or movement input; explicit button
loads cached weights, then deletes model reference, collects Python garbage and
clears unused MPS cache. Framework/driver allocations may remain visible; do not
promise every byte is immediately released. Marimo server/kernel can remain
running independently; closing a browser tab does not necessarily stop them.
No persistent LLM service or login/boot service was configured. Model files stay
on disk. No new downloads, training or optimizer updates for this documentation.


## Worked alignment-training record in notebook — 24 October 2026

User requested editing the experiment notebook to show a complete training example,
calculations and text representation. Extended section20 with worked view I,
preserving all11 object/55-pair coverage. Uses the same fixed Training history
114086:614:h10 and existing context features. Creates3 concise draft QA records:
A1 individual movement, A1–D1 relationship and A1–Ball relationship. Every record
references the complete eleven-vector scene, not isolated object inputs.

Shows exact observed coordinates, distance formula, all10 distance samples,
endpoint differences and wording derivation. Draft endpoint tolerance0.5ft and
individual-axis dominance1.5 are explicitly illustrative, uncalibrated and NOT
approved generation/preprocessing rules. Endpoint statements do not assert
monotonic motion, possession or tactics. Sampled path7.20ft becomes 'about7feet'
only in the text; original features remain unrounded. No final QA sampling ratio,
corpus, optimizer settings or alignment training policy has been selected.

Local cached tokenizer only (no LLM weights) computes official chat formatting,
real text token IDs, all11 numerical-vector placeholder positions, attention mask,
and answer-only labels. Prefix labels-100 ignore direct loss but not attention;
answer+EOS labels supervised. Explains causal shifting, teacher forcing versus
generation, frozen parameters versus gradient flow, and loss/backward/optimizer
roles. A complete annotated future training-step sketch is displayed as Markdown,
not executed. Full records/batch specification are expandable. No projection,
LLM loss, backward pass, optimizer updates, model download or Testing evaluation
occurs in this view; existing frozen encoder inference is unchanged.

Notebook static/full execution passed. Compared token layout, all11 bindings,
attention mask and every loss label against src/models/language.py's existing
assemble_movement_prompt with a lightweight shape-only embedding stand-in:
exact match without loading an LLM or updating weights. Documentation updated.
Notebook server can be started for reading; LLM preview stays explicitly gated.


## First language-alignment pilot completed — 24 October 2026

User explicitly authorized a quick real training check. Read ALIGNMENT_PILOT.md,
configs/alignment_pilot.json and outputs/alignment/alignment-pilot-2026-10-24/results.json.
New src/data/alignment_text.py builds coordinate-derived draft QA; explicit
src/training/alignment.py trains only the shared 96→512→1024 projector on MPS.
Epoch277 movement encoder and pinned Qwen3-0.6B remained frozen/unchanged.
12 Training histories (2 per each6 games),8 Validation histories (4 per each2),
3QA/history: individual/opponent/player–ball,36/24records,not independent scenes.
Evenly spaced selection,no tactic annotations/future inputs/Testing source reads.
Draft .5ft endpoint tolerance and1.5axis dominance adopted for this pilot only.

Three fixed epochs/108AdamW updates/lr1e-4 completed in70.34s. Save final epoch,
no Validation-based selection. All4 projector tensors changed; finite gradients
and frozen checks passed. Training answer-token NLL2.2705→1.1868(-47.7%);
Validation2.3821→1.6346(-31.4%). Validation swapped2.3625→1.6142,zero2.3787→2.2830.
Swapped is slightly better than matched: no evidence yet of correct-scene semantic
translation despite actual optimization. Six fixed generated examples remain
factually unreliable; zero exact target matches,not representative accuracy.
Loss is teacher-forced,answer+EOS token-weighted. Imbalanced tiny targets (10/12
Training opponent answers farther apart); singular '1 feet' wording retained in
run provenance for correction in future version. No tactic/classification claim.

Initial/final projector,optimizer/scenes saved locally under ignored
outputs/checkpoints/alignment/alignment-pilot-2026-10-24/; last.pt is a diagnostic
artifact,not best/validated connector. Notebook22 reads saved scores,controls,
examples,epoch history,parameter evidence and beginner explanation; no auto-training.
22 unit checks passed. No further run or full corpus authorized by this pilot.
Earlier no-alignment-training statements describe pre-pilot history and are
superseded only by this small run; full alignment and downstream remain future work.

Post-pilot verification: notebook static check and complete HTML execution passed;
22 unit checks and Git whitespace checks passed. Updated read-only notebook is
served manually on localhost:2722. Training process exited; no background training.


## Larger balanced alignment pilot authorized/running — 24 October 2026

User requested a somewhat larger, distinct training after the tiny pilot. Added
configs/alignment_balanced.json,src/data/alignment_balanced.py and explicit
src/training/alignment_balanced.py. Read ALIGNMENT_BALANCED.md. Fresh seed42
projector, same frozen epoch277 encoder/Qwen,8 fixed epochs,288QA histories/epoch,
2,304 planned AdamW updates,lr1e-4. No Testing source reads/tactic labels/future input.
32 question groups:11 x-direction,11 y-direction,10 attacker–defender/ball pairs.
Each group balanced3 examples/answer inTraining,1/answer inValidation;3answers.
Training288 distinct histories across6games (46/48/50/50/48/46),Validation96 across
2games (48/48). Each history used once;0.5ft unchanged/strict>1ft directional
margin with ambiguousband excluded. Provisional selected controlled-vocabulary
endpoint task,not open prose translation; losses not comparable to tiny pilot.

Controls substitute same-question scene with different known answer; selection
checks passed for every swap. Evaluate token NLL,3-option answer likelihood
accuracy and strict free-generation accuracy on all96 Validation records. Initial
matched generation; final matched/swapped generation. Question-only chance33.3%.
No Validation stopping/selection; save final8th epoch. 24unit checks passed.
Notebook23 added to read saved final report only,never trains. Run currently
active; results pending. Update this status after actual completion.


## Larger balanced alignment pilot completed — 24 October 2026

Supersedes the running status above. Eight fixed epochs/2,304 updates finished
in1,125.97s (18.8min). Read ALIGNMENT_BALANCED.md and saved results.json under
outputs/alignment/alignment-balanced-2026-10-24/. Initial/final loss Training
1.5855→.2604;Validationmatched1.4983→.7663. Final Training option accuracy
213/288=73.96%,Validation33/96=34.38% versus initial35/96=36.46%,constant baseline
33.33%. Final contrasting scene29/96=30.21%,zero32/96=33.33%. Free generation
matched initial31/96→final33/96;contrasting29/96. Matched/contrastinggap4examples
is not evidence of useful semantic translation with matched near chance.
Final Validation x13/33=39.39%,y10/33=30.30%,separation10/30=33.33%;games21/48
and12/48. Lowest recordedValidationloss epoch3 .5873,final .7663 as Trainingloss
fell: consistentwithoverfitting/fluctuations,not cause established. No per-epoch
factual accuracies or posthoc best selection. Do not claim a positive held-out
alignment result merely from the loss decrease. This does not invalidate earlier
forecasting results or prove the architecture cannot work.

All4projector tensors changed;frozen encoder/Qwen checks passed. Finalepoch8
last.pt reloaded strictly,574,976finite parameters. Initial/finalweights andfeatures
localignored under outputs/checkpoints/alignment/alignment-balanced-2026-10-24/.
NoTesting/tacticlabels/backboneupdates/additionaltraining. All384 selected answers
independently recomputed;everyquestionbalanced;allcontrasting swapsverified.
24unitchecks passed. Notebook23 shows fullresults/curve/96generatedanswers,
pertype/game accuracy,beginnerexplanation and explicit limitations;readonly.
Next possible diagnostic (not run): simple readout of same coordinate facts from
frozen objectfeatures to test accessibility before a much longer LLM alignment run.
No further run authorized or queued. Completed training process exited.

Final verification:24 unit checks, notebook static check, complete HTML execution
and Git whitespace checks passed. Curve inspected visually; final checkpoint
strict reload passed. Updated notebook served manually at localhost:2722.


## Direct movement-fact diagnostic completed — 24 October2026

User explicitly authorized the proposed diagnostics. Read ALIGNMENT_DIAGNOSTIC.md,
configs/alignment_diagnostic.json,src/evaluation/alignment_diagnostic.py and
outputs/alignment/alignment-fact-diagnostic-2026-10-24/{results,controls}.json.
Reused exactly balanced alignment's288/96 histories/questions/answers,6/2games.
No Testing,new raw audit,Qwen loading,encoder/Qwen/projector updates. Rechecked
all384targets; recomputed context equals original alignment input exactly(maxdelta0).

Question-aware readouts explicitly select queried object(s),with separate x/y/
separation heads. Directions use1vector;pair questions concatenate2. Variants:
context96/object,individualLSTM64/object,engineered10-value x/y/distance sequence,
shuffled Training labels within family. Training-only standardization,linear
multiclass LBFGS500 L2=.01,small MLP32hidden500fixed full-batch epochs AdamW.005
wd.01,seed42. All variants/decoders fixed in advance;noValidation tuning/selection.
24fits took2.23sCPU;linear maxabsgrad<7e-6. 26unit checks passed.

Validation linear/MLP: context57/96=59.38% /55/96=57.29%;individual51/96=53.13%
/49/96=51.04%;coordinate83/96=86.46% /92/96=95.83%;shuffled25/96=26.04%
/30/96=31.25%. Constant baseline33.33%;prior Qwen33/96=34.38%. Contextlinear
Training284/288=98.61%,MLP100%;shuffled also fits Training strongly (89.24%/100%).
Contextlinear Validation x21/33,y20/33,separation16/30;games28/48and29/48.

Contrasting scene controls derived without new inference/fitting from saved donor
predictions under identical question/objects/family. Contextlinear57→14/96,
contextMLP55→14/96;shuffledlinear25→35/96. Targets remain ORIGINAL history's answer;
low contrasting scores mean following contradictory content,not bad donor accuracy.

Conclusion: some desired endpoint facts are accessible in frozen features; evidence
narrows attention toward alignment/interface/data-learning difficulty,not a proof
that the projector alone is the cause. Readouts receive explicit binding and
separate family heads,a simpler problem than Qwen's eleven-vector prefix. Tiny
selected subset/one seed/two development games;not all information preserved,
no pretraining advantage/random-encoder comparison,no tactical-semantic claim.
Coordinate features deliberately task-engineered,not a fair encoder benchmark.
This is an auxiliary diagnostic,not replacement for SensorLLM-inspired pipeline
or a required paper stage. Recommended (NOT run):one-object/one-fact-family
language alignment before restoring all11objects/pair relations;validate content
sensitivity. No extra alignment training authorized by diagnosis request.

Saved ignored readout weights/scalers under outputs/checkpoints/probes/
alignment-fact-diagnostic-2026-10-24/readouts.pt. Notebook24 explains terms/code,
main conclusions,controls andall96 direct-vs-Qwen answers;readonly,neverfits.

Final diagnostic verification:26 unit checks passed; notebook static and complete
HTML execution passed;24 saved readouts reloaded strictly with finite weights
and valid scalers;Git whitespace checks passed. Notebook24 is served manually
at localhost:2722. Diagnostic process exited;no training is running.


## Focused single-player alignment authorized/running — 24 October2026

User accepted the proposed one-object/one-family alignment experiment. Added
ALIGNMENT_SINGLE_OBJECT.md,configs/alignment_single_object.json,
src/{data/alignment_single_object.py,models/single_object_language.py,
training/alignment_single_object.py}. Existing balanced_records gains optional
specs list;old default behavior unchanged. No old weights overwritten.

600 distinct Training histories (20/player/answer),150 Validation (5/player/answer),
10 player slots A1–A5,D1–D5;net x only,toward/away/unchanged,same.5/1ft margins.
No Ball question targets. Full11-object scene encoded first,then selectONE96-value
context vector for Qwen,with explicit player-name text. Fresh shared96→512→1024
projector;frozen epoch277/Qwen unchanged. Six fixedepochs,batch4=900updates,
lr1e-4,wd.01,clip1.0. Full fixed Training/Validation NLL each epoch;finalepoch6,
noValidationselection/Testing. One-to-one same-player/question contrast donors
with different true answer;all150donorsusedonce. Matched donor outputs reused
exactly for deterministic contrast scores/generation;zero evaluated once/player.

Direct decoder references fit on exactly600/150 selected vectors:linear Validation
72.67%,MLP67.33%,shuffledlinear26.67%. Training-only scaling,prior fixedreadout
settings. No readout result tunes projector config. Fresh Qwen projector initial
Validation33.33%. 28unit checks passed includingonevector binding,causal loss,
variableanswerpadding,batch/individual loss equality,gradientflow,frozenparams,
player-onlyselection,distincthistories and bijectivecontrasts. Notebook25 added
for saved results only;run active,finaloutcome pending. No extra run queued.


## Focused single-player alignment completed — 24 October 2026

Supersedes running status. Read ALIGNMENT_SINGLE_OBJECT.md and
outputs/alignment/alignment-single-object-x-2026-10-24/results.json.
600 Training /150 Validation distinct histories;10player slots x3answers,
20/5 per slot-answer;6/2 whole games. ONE selected96-value context vector
projected to1024 with explicit name/question;fullscene still encoded upstream.
Fresh projector,same frozen epoch277 and Qwen. Six fixed epochs,batch4,
900AdamWupdates finished in888.24s (14.8min). Finalepoch6 saved,not best selected.
Checkpoint strictreload passed,574,976finiteparams;all4tensorschanged;
frozen LLM/encoder checks passed. Source snapshots saved with verified hashes.

Before→after Training NLL2.8355→.2563,Validation2.8165→.3714. Training option
accuracy420/600=70%. Validation option AND generated accuracy50/150=33.33%→
93/150=62.0% (+43answers,+28.7percentagepoints). Option contrast32/150=21.33%,
generated contrast31/150=20.67%,zerooption50/150=33.33%. Constant baseline33.33%.
Same-example directdecoder linear109/150=72.67%,MLP101/150=67.33%,shuffledlinear
40/150=26.67%;linear contrast14/150=9.33%. DirectlinearTraining494/600=82.33%.
Validation games43/75=57.33% and50/75=66.67%. Perplayer15cases: A1..A5 correct
8/10/14/10/10,D1..D5 correct8/8/9/8/8. Lowest recorded Valloss epoch2 .3601,
final.3714;lossfluctuations andno convergence claim. No per-epoch factualaccuracies.

Conclusion: positive evidence for LIMITED input-dependent net-x movement-to-word
mapping,not full prose translation/multiobjectrelationships/tacticrecognition or
statisticalsignificance. One seed,two previouslyused developmentgames,engineered
margins,57/150 wrong generated answers;still10.7percentagepoints behind linear
readout. Data volume/task/prefix/batch changed together,so no causal claim that
objectbinding reduction alone produced gain. No randomencoder/pretrainingadvantage
comparison. No Testing/newdataaudit/rawdownload/backboneupdates/additionaltraining.

Contrasting outputs exactly reuse deterministic donor predictions for the same
player/question;donors bijective. Zero scores reused per identical playerprompt.
All750labels independently rechecked;selectionbalance/uniquehistories/donorsverified.
Notebook25 reads saved scores,curve,all150 before/after/direct/contrast answers,
actualTrainingxtrace,per-player/game scores and beginnercode guide. No auto-training.
Localignoredweights/readouts/scenes/source snapshots under outputs/checkpoints/
alignment/alignment-single-object-x-2026-10-24/. Diagnosticandearlierweights preserved.
28unit checks passed before run. No further alignment run is queued.

Final focused-run verification:28 unit checks passed; notebook static and complete
HTML execution passed;finalepoch6 checkpoint strictreload/finiteweights passed;
source snapshots verified;figure visually inspected;Git whitespace checks passed.
Notebook25 served manually at localhost:2722. Training process exited;no further
training is running or queued.


## Joint x/y alignment authorized and running — 24 October 2026

User authorized the next incremental step: add y questions while retaining x.
Read ALIGNMENT_XY.md and configs/alignment_xy.json. Extended existing single-object
trainer with --config, warm-start provenance, per-axis scores/losses and balanced
joint batching; selector adds y and exact x replay. Encoder/Qwen and prompt/model
architecture unchanged. Start projector weights from saved x epoch6; fresh AdamW,
lr5e-5,wd.01,clip1.0,seed42. Four fixed joint epochs,batch4 (2x+2y),1,200 updates.
Finaljoint epoch4,not Validation-selected and not exact optimizer resume.

Replay all original600xTraining/150xValidation records verbatim. Add600yTraining/
150yValidation,each distinct from x and from each other within partition. Total
1,200/300 histories/questions,6/2samegames;20/5 examples per player/axis/answer.
No Ball questions,relationships,tacticlabels,Testing source reads,newdataaudit or
download. Same .5ft unchanged and strict>1ft direction margins. Donors bijective,
same axis/player/question,different truth. All1,500coordinate labels,source x
replay,balancedcounts,donors anduniquehistories independently verified.

Fixed directdecoder Validation x linear72.67%,MLP67.33%,shuffled26.67%; y linear
80.67%,MLP76.67%,shuffled40.0% (report actual control,not exactlychance). References
use per-axis Training-only scaling and do not tune projector. Before/after Qwen
option/generated accuracy,contrasts,zeros andxretention measured separately.
30unit checks passed. New notebook26 prepared to display saved final report only.
GPU run active;finaloutcome pending. No additional experiment queued.


## Joint x/y alignment completed — 24 October 2026

Supersedes the running status. Read ALIGNMENT_XY.md and saved report under
outputs/alignment/alignment-single-object-xy-2026-10-24/results.json.
Warm-started x epoch6 projector only;fresh AdamW,lr5e-5. Four joint epochs,
1,200 updates (batch4=2x+2y),1,200 Training/300 Validation distinct histories,
exact600/150xreplay plus600/150newy. Finished in1,466.11s (24.4min). Finaljoint4
saved,not chosen posthoc. No Testing/tactics/relationships/Ballquestions;encoder
andQwenfrozen. Source x checkpoint SHA unchanged;finalstrictreload passed.

Qwen option AND generated Validation x93/150=62.0%→98/150=65.33%;y51/150=34.0%
→86/150=57.33%. Combined144/300=48.0%→184/300=61.33%. Final optioncontrast
x22/150=14.67%,y35/150=23.33%;generatedcontrastx22,y34/150=22.67%. Zero50/150
=33.33%each. Directlinearrefs x109/150=72.67%,y121/150=80.67%;MLP101/115;
shuffledlinear40/60 (26.67%/40.0%). No seed search/Validation tuning.
Training option x486/600=81.0%,y397/600=66.17%. Validation games x50/75and48/75;
y46/75and40/75. Y remains substantially behind its directdecoder reference.

Xretention isaggregate:76previouscorrect stayedcorrect,17becamewrong,22errors
corrected (+5net). Y56newcorrect/21newwrong (+35net). All300final generated
answers withinperaxisvocabulary;errorsarewrongclass,not paraphrasepenalties.
Xrecalltoward34/50,away30/50,unchanged34/50. Ynegative28/50,positive36/50,
unchanged22/50. Ypositivebias/remainingsmallchangemistakesdescriptive,notcause.

FinalTrainingNLLx.1806,y.3523;Validationx.3764,y.4730. JointValloss1..4:
.4351,.4381,.4679,.4214;finaljointlowestrecorded butxbestepoch1,ybestepoch2.
Accuracy measuredbefore/after only,no per-epoch best factual/convergenceclaim.
InitialxValNLL.3714 ended.3764 despiteaccuracygain;loss!=accuracy.

Conclusion: learned LIMITED y-direction-to-word mapping while preserving useful
aggregatexperformanceonthisselecteddevelopmentset;not everyoldanswerretained.
Notfulltrajectorylanguage/relationships/tacticclassification/lowlabelbenefit or
statisticalgeneralization. One seed,two previouslyusedgames,engineeredmargins.
Separate x/y histories,not a combined description ofone trajectory. No random
encodercomparison. Uniqueauto-factTraininglabels1,200;currentjointpresentations
2,400eachaxis;oldxstage3,600additional (lifetimex6,000,y2,400),not equalhistory.

Notebook26 showsperaxisbefore/after,correct/contrast/zero,readoutrefs,formatcheck,
all300answers,pergame scores,curve andbeginnercode guide. Saved readonlyoutputs;
openingnevertrains. Initial/finalprojector,readouts,features,verifiedsourcesnapshots
under ignored outputs/checkpoints/alignment/alignment-single-object-xy-2026-10-24/.
All1,500targets/sourcexreplay/balance/donors verified. 30unitchecks passed before
run;frozen/source-preservation andfinalcheckpoint strictreloadpassed. Oldxweights
preserved. No moretraining running or queued.

Final joint-run verification:30 unit checks passed before training; notebook
static and complete HTML execution passed; final joint4 checkpoint strictreload
and finiteweights checks passed; frozen/source hashes and source snapshots
verified; curve visually inspected;Git whitespace checks passed. Notebook26
served manually at localhost:2722. Training process exited;no continuation queued.


## Alignment-v1 relationship candidate authorized/running — 25 October 2026

User authorized adding relationship training and evaluating first alignment version.
Read ALIGNMENT_V1.md and configs/alignment_v1.json. Added data/alignment_relationship.py
and models/relationship_language.py; extended existing staged trainer with 1/2 queried
vectors and task-specific flattened direct references. Same MLP parameters, shared
separately across objects,no pooling. Direction prompt unchanged;relationship prompt
binds explicit attacker/defender names to two vectors. Frozen epoch277/Qwen.

Warm-start savedxyjoint4 projector,freshAdamW,lr5e-5,wd.01,clip1.0,seed42. Four fixed
epochs,batch6=2x+2y+2separation,300updates/epoch=1,200total. Finalepoch4,notValidation
selected. Exact old1,200/300 x/y replay;600/150newrelationship histories,all25 A–D
pairs with8/2histories perpair/answer. Total1,800/450 distinct histories/questions,
6/2games. No Ball/same-team questions,rawaudit,repreparation,Testing,tacticlabels or
futureinputs. Same .5ft unchanged/strict>1ft direction/separation margins.

All2,250targets independently recomputed;replay,balance,distincthistories andbijection
ofsame-question/different-answer donors verified. Traininggames296/299/303/304/301/297;
Validation225eachgame. Directrelationship refs:linear44.67%,MLP54.67%,shuffled36.0%;
xrefs72.67/67.33/26.67,y80.67/76.67/40.0%. Fixedbeforetraining,notprojectortuning.
32unit checks passed,includingmixed1/2-objectpadding,causal-loss equality,bothvector
gradients throughfrozenLLM,pairbindings,all25specs,exactreplay,donoroffsets and3-task
balancedbatches. GPUrun active;session43756,finalresults pending. Ordinarynotebook
willreadsavedoutputs;no automatictraining. No otherexperiment queued.


## Alignment-v1 relationship candidate evaluated — 25 October 2026

Supersedes running status. Read ALIGNMENT_V1.md and outputs/alignment/
alignment-v1-relationships-2026-10-25/{results,alignment_v1_manifest,evaluation_details,example}.json.
Four fixed epochs/1,200updates on1,800Training/450Validation histories finished
in2,184.40s (36.4min). Sourcexyprojector warm start,freshAdamWlr5e-5,batch6=2each
ofx/y/separation. Shared MLP separately projects1/2 selectedvectors,no pooling.
Frozenencoder/Qwen/source-checkpoint checks passed. Source/data/projection snapshots
and originalcheckpoints preserved. No Testing,tactictraining,newdataaudit ordownload.

Generated Validation x98/150=65.33%→97/150=64.67%;y86/150=57.33%→105/150=70.0%;
separation51/150=34.0%→63/150=42.0%. Optionseparation52/150=34.67%→64/150=42.67%.
Combined option266/450=59.11%,generation265/450=58.89%. Contrastoption x23/150
=15.33%,y16/150=10.67%,separation45/150=30.0%;generatedrelcontrast46/150=30.67%.
Zero50/150=33.33%each. Directseparation linear67/150=44.67%,MLP82/150=54.67%,
shuffled54/150=36.0%;x/yrefs unchanged72.67/80.67linear,67.33/76.67MLP.

Trainingoption x505/600=84.17%,y472/600=78.67%,rel386/600=64.33%. Validationgames
x47/75and50/75,y56/75and49/75,rel30/75and34/75. All450finalgeneratedoutputsare
allowedtaskwords,notrejectedparaphrases. Relgeneratedrecallcloser25/50,farther16/50,
unchanged22/50 (optionunchanged23/50). Fartheroftenconfusedwithcloser(22/50).

Xretentionnotstrict:no-netpreservationguarantee,xlostoneanswer overall.87priorcorrect
stayedcorrect,11becamewrong,10errorscorrected. Y76stayedcorrect,10lost,29corrected.
Rel23stayedcorrect,28lost,40corrected. Directionabilitiesremainuseful;yimproves,
relationshipstillweak. Aboveconstant/contrast alone isnot significance orvalidated
reliability. No general semantic/relationshipreasoning,tactics,lowlabelbenefit or
pretrained-vs-random superiority claim. One seed,two alreadyuseddevelopmentgames.

JointValloss1..4=.4045,.3901,.3803,.3831;finalepoch4 selectedbydeclaredfixedrule,
notlowestloss. Finalper-taskVallossx.3666,y.3503,rel.4234. No convergenceorbest
factual-epochclaim;onlybefore/afteraccuracy. No extraepoch/seedsearch/posthocselection.

Exported ignored projector-only connector.pt (574,976params,~2.2MB),nooptimizeror
backbonecopies,under outputs/checkpoints/alignment/alignment-v1-relationships-2026-10-25/.
Manifest identifies matched encoder/Qwen,hashes,scopeandweakrelationassessment,status
'evaluated_candidate'. One/two-objectrealprojection outputs matchedsource exactly
afterroundtrip;finalcheckpoint strictreload/finitecheckpassed. Source snapshots
verified. Actual firstTrainrel example hasrawqueryxy,10distances,two96vectorsand
projectionpreviews,target onlynotclaimedprediction. Confusions/pairedchanges derived
fromsavedpredictionswithoutnewfit/inference. No followingexperiment queued.

32unit checks passed beforetraining;all2,250labels/replay/counts/uniquehistories/
donors independentlyverified. Notebook27 readsonlyreports,curve,all450outputs,
actualexample,pergame/classerror/retentiontables andmanifest. Oldnotebooks/results
preserved. The firsttraining/evaluationcycle iscomplete;validated fullalignment
isnotestablished. Decide nextresearchstep with user,at learning-firstpace.

Final v1 verification:32 unit checks passed before real training; notebook static
and complete HTML execution passed; finalcheckpoint strictreload/finiteweights,
frozen/source preservation,connector1/2-vector real-input roundtrip and source
snapshot hashes passed;curve inspected after layout repair;Git whitespace checks
passed. Notebook27 opened manually at localhost:2722. Trainingprocess ended;
no further training,Testing evaluation or downstream classifier queued.
