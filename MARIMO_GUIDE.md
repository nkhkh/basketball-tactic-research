# Using the research workspace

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


## Ball relationship text checks and V2 design — 27 October 2026

Completed Training-only text checks: thinking mode gave23/24Ball-direction and
27/30player–ball-distance answers on54new histories; unchanged short-answer mode
failed. See BALL_RELATIONSHIP_V2_PLAN.md, configs/alignment_ball_v2_plan.json and
read-only notebook46. Proposed sequence: small Ball-interface pilot, then Ball
movement plus old replay, then player–ball QA plus all replay. Only a copied
original V1 MLP would learn; encoder/Qwen stay frozen. Thinking bridge/preflight
still need implementation and verification. No MLP training, Testing, download or
automatic continuation launched. Full limitations and exact budgets in the plan.


## Small-Qwen investigation — section31

Completed read-only account of1253 repeated diagnostic responses. No inference or
training starts on open. Shows elementary skills, exact-prefix output-budget
extension,CPU system/precision/loading controls and the A/B/C follow-up. Main
adaptive text score114/150=76%; promising A/B/C thinking2048 screen22/24 and fresh
Training confirmation28/30=93.3%,all30finished. These are text-reader checks,not new
alignment scores. Read QWEN_LLM_INVESTIGATION.md. No larger model was evaluated;
its download remains stopped. Existing connector/defaults unchanged.

## Frozen Qwen text sanity check — section 29

Displays saved explicit-distance text-test results and full prompts/answers;
never loads Qwen or trains. Original question33.3%, simpler32.7%, supplieddelta33.3%
on150balancedTraininghistories. CPU/GPU and token/embedding controls agree for
three illustrative prompts. See QWEN_RELATIONSHIP_TEXT_TEST.md. This is a negative
sanity result for current Qwen3-0.6B non-thinking setup, not a fair comparison with
the connector's Validation score or proof of the sole alignment bottleneck.

## Relationship investigation — section 28

Read-only inspection of saved v1 predictions: exact relationship question,
all25A–D pairs, class/distance/game tables, all150Validationcases and fixed-rule
path plots. No model is loaded or trained by this section. See
RELATIONSHIP_INVESTIGATION.md. All600Train/150Val relationshiptargets recompute
correctly; farther remains weak (Qwen16/50 versus directMLP33/50). Endpoint
unchanged is not absence of intermediate motion. Sixcases/pair cannot establish
special-pair competence. Prompt wording as a cause remains untested.

The user chose marimo on 10 October 2026 as the interface for learning, exploring data, and gradually developing the research project.

## Start the notebook

From a terminal in this project folder:

```bash
.venv/bin/marimo edit notebooks/research.py
```

This starts the local editor and opens it in a browser. Keep that terminal running while using the notebook. Press Control+C in that terminal to stop the server. The dataset is already local; do not rerun the importer to start marimo.

The Python file `notebooks/research.py` is the notebook. Marimo presents its functions as editable code cells with outputs below. The code you see and save in the editor is the code in this file.

## The files introduced by this setup

| Part | Purpose |
| --- | --- |
| `.venv/` | Project-local Python environment, based on installed Python 3.11 |
| `pyproject.toml` | Declares the project, direct marimo dependency, and execution settings |
| `requirements.lock.txt` | Records exact installed dependency versions for this setup |
| `notebooks/research.py` | The main interactive research notebook |
| `MARIMO_GUIDE.md` | These starting instructions |

The environment contains marimo and PyTorch 2.14.1, authorized on 11 October 2026. See PYTORCH_GUIDE.md for the model preview and training safeguards.

The existing raw-data folder and documentation stay in place. Import/inspection/audit scripts remain as earlier utilities. The notebook is the main user-facing entry point and does not invoke those utilities.

## First use

1. Open the editor using the command above.
2. Click **Run all** to execute the starter cells.
3. Read the explanation next to each section's code and output.
4. Choose a game. The default is game 114099.
5. Changing the game or window automatically refreshes dependent exploration results after the first run.
6. Examine the event counts, first pick annotation, and its corresponding player-coordinate table.
7. Expand **Original frame dictionary** to compare the original nested record with the readable table.
8. In **5. Explore multiple two-second windows**, select a labeled event or choose **Starting frame** and enter any nonnegative frame index. Previous/Next moves the window by the selected step; a 25-frame step gives a one-second overlap. Changing event/start resets navigation.
9. Use Play/Pause or the viewer's frame slider. Blue markers are home players, red away players, and orange is the ball. Trails follow IDs; jersey numbers label players. Hollow markers indicate extrapolated positions. The table and ball height update without rerunning Python. The quality summary reports incomplete snapshots, absent source frames, lineup changes among complete snapshots, and period boundaries. Missing coordinates are not interpolated; trails break at gaps. All event centers in the window are listed, including overlapping annotations.

Runtime settings keep the first execution manual: `auto_instantiate = false` prevents startup execution in the editor. `on_cell_change = "autorun"` then refreshes dependent exploration cells when controls change. This was changed from lazy mode to make multi-window browsing interactive. Restart an already-running server to load the updated project configuration. Any future training cells must have explicit execution gates. See the official [runtime configuration](https://docs.marimo.io/guides/configuration/runtime_configuration/).

## What each starter section does

- Imports the few Python libraries needed for local file reading and display.
- Locates the existing dataset relative to the notebook file.
- Creates a selector from the game IDs and team names.
- Reads the selected game's metadata and event lists.
- Counts event records for a table.
- Selects the first pick and reads tracking only until its referenced frame is reached.
- Displays player positions, ball position, and the original frame record.
- Reads 51 frame slots spanning two seconds around the chosen annotation or from an entered starting frame. Exposes incomplete frames, source gaps, and lineup changes for preprocessing exploration instead of rejecting these windows. Streaming late windows may take longer because gzip must be read from the start.
- Embeds `notebooks/assets/tracking_viewer.html`, a small browser viewer with no external libraries. Python supplies the window; HTML/JavaScript draws and animates it. This asset is loaded by the notebook, not a separate script to run.

There is no whole-game audit, trajectory tensor construction, training, or automatic download in this notebook. The methodology remains open. We will add sections gradually, with explanations and code walkthroughs.

## Inventory and split exploration

Section **6. How much usable data do we have?** reads the saved all-game two-second half-court audit. It does not rescan tracking on startup or on game/window changes. **Recompute inventory — all ten games** explicitly runs the reusable streaming function in `src/data/window_audit.py`; the output is `outputs/data_inspection/two_second_halfcourt_audit.json`. Read `TWO_SECOND_HALFCOURT_AUDIT.md` there for definitions and interpretation.

The split preview assigns whole games to Training/Validation/Testing and recomputes candidate counts. The default sorted-ID 6/2/2 example is not a frozen split. These controls neither save partitions nor start training. Labeled counts still need a class policy and overlap handling; movement windows are not automatically assigned 'other'. Restart a non-watching presentation server to load the newly added notebook section.

## Presentation view

To show the notebook as an application with code hidden:

```bash
.venv/bin/marimo run notebooks/research.py
```

Application mode executes the notebook to provide its outputs; the editor's startup-execution setting does not apply there. The same local data is required. This is a local application, not a published site. Future training cells should be gated explicitly before we add them to a presentation workflow.

## Recreate the environment if needed

The current environment already exists. For recovery on a machine with Python 3.11:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
```

The pinned versions reflect this installation on macOS with Python 3.11. Recheck dependency compatibility when changing the Python version or platform.

## Valid prepared data

Sections 7–8 now save and browse normalized valid-only samples. Read
DATA_PREPARATION.md for the rules and output structure. Existing exports load
without recomputation. Section 7's run button rebuilds them using section 6's
preview assignments; it does not start model training. Section 8 colors attackers
blue and defenders red and always puts the attacking basket to the left.

## Movement-learning preparation notebook

Keep `notebooks/research.py` for exploration. Open the separate first-trial
notebook with `.venv/bin/marimo edit notebooks/movement_pretraining.py`. It uses
NETS's ten-position input, .12s spacing and H=10 default future velocity targets.
Read MOVEMENT_PRETRAINING.md. Cached data already exist; no rebuild is needed
for browsing. Sections 7–8 now provide gated tensor conversion and an untrained
model preview; section 9 explains the prepared training function. The first five-epoch movement training completed on 22 October 2026.
Section 10 displays its saved results without rerunning training. Read FIRST_TRAINING.md.

Section 11 now embeds a detailed beginner guide to tensors, epochs, batches,
weights, LSTM/Transformer, gradients, loss, optimizers, stopping and metrics.
Section 12 displays the completed 200-epoch run and final Testing comparison,
reading saved files only. Read FULL_TRAINING.md. Opening the notebook or using
Refresh does not restart training or repeat Testing evaluation.

Sections 13–15 add the authorized Validation follow-up: separate attacker,
defender and ball errors; nine saved trajectory plots with a selection control;
worked examples showing actual LSTM and Transformer outputs; seed-repeat and
conditional-continuation results. Section 14 changes one input history or a
defender position artificially to explain the architecture; these are teaching
examples, not new observed plays or claims of causal basketball understanding.
All results are read from saved files. The follow-up does not reevaluate Testing.


Section16 explains the saved epoch-277 frozen encoder. Sections17–18 now display
the completed frozen-feature probe and nearest-neighbor inspection, using saved
outputs only. Read EMBEDDING_PROBE.md for selection, supervision counts, controls,
results and code explanations. Trained pooled features did not outperform
untrained controls; simple coordinate features performed best in this diagnostic.
The expandable explanation defines every new method/metric. No language alignment
was started, and no Testing inference was repeated.


Section19 is the current research progress/interpretation log: completed stages,
what forecasting and the frozen probe establish, the distinction from NETS
classification fine-tuning, and the proposed language-alignment experiment. It
clarifies that reproducing NETS or further classification work is not required
before exploring alignment. This is explanatory documentation only.


Section20 presents one real Training-history example of the proposed alignment
pairs covering all eleven objects. It shows all movement summaries,110 observed
positions,eleven context vectors and explicit name/slot bindings. The full-scene
demo contains11 individual,55 pairwise and1 whole-scene QA targets, with complete
evidence. Every question shares the full eleven-vector input;67 questions reuse
one movement. No LLM, projector or training is run, and no future targets or
Testing examples are used.


Section21 documents the pinned local Qwen3-0.6B setup, actual Apple GPU/interface
checks and the retained small-model arithmetic limitation. Saved results load
without loading the LLM. An explicit Run text-only LLM preview button loads the
local cache for a short question; it never downloads/trains or receives basketball
features. Read LLM_GUIDE.md. Projector code exists as setup scaffolding only;
no alignment connector has been trained.


The section21 LLM preview is stateless: edit the question, keep MPS selected and
click Run text-only LLM preview. Each request loads cached weights and releases
its model reference/unused GPU cache afterward; framework memory may remain.
The notebook server/kernel continues separately and was not installed as a boot
service. The guide records that the user's sum-specific arithmetic wording
produced the correct sum but still an extra sentence; the original failure remains.


Section20 worked view I (24 October) demonstrates three concise draft QA records
from the real shared scene, coordinate-to-word calculations, the full eleven-object
LLM input, actual local token IDs and answer-only masking. The expanded batch
specification and displayed training-step sketch explain what would be trained.
Only tokenization/frozen encoder inference runs; no LLM or training is invoked.
The example's0.5ft/1.5 dominance wording rules remain provisional, not agreed
corpus-generation rules.


## Quick alignment pilot — 24 October 2026

Notebook section22 now displays a completed three-epoch projector-only pilot.
Read ALIGNMENT_PILOT.md for data, code, saved weights and interpretation. Training
and Validation losses fell, but swapped-scene controls and incorrect generation
mean meaningful movement-to-language translation is not yet demonstrated. The
LLM/encoder remained frozen; only the projector trained. Opening the notebook
reads saved results and never trains. Earlier setup-only statements above refer
to the pre-pilot stage. No full alignment or further training is queued.


## Larger balanced alignment pilot — 24 October 2026

Notebook23 reads the completed eight-epoch,288-Training/96-Validation factual
alignment diagnostic. See ALIGNMENT_BALANCED.md. Only the projector trained;
frozen encoder/Qwen unchanged. Training option accuracy73.96%,Validation34.38%
versus33.33% constant baseline,contrasting inputs30.21%. Loss fell but held-out
factual translation was not demonstrated. Full scores,all96 generated answers,
controls,curve and source provenance are saved. This is a diagnostic checkpoint,
not a ready translator. No further training is running or queued. Notebook open
never trains; the gated text preview in21 still uses text only,not this connector.


## Direct fact-readout diagnostic — 24 October2026

Section24 explains the completed diagnostic on the same288/96 alignment histories.
Context linear decoder59.4% Validation versus33.3% constant baseline and34.4%
projector/Qwen. Contrasting scenes14.6%;shuffled-answer linear26.0%. Some movement
facts are accessible with explicit object binding;the full LLM interface still
needs investigation. This does not prove a sole cause or broad semantic ability.
Read ALIGNMENT_DIAGNOSTIC.md. No Qwen loading or encoder/LLM updates;readout fitting
is a separate explicit CLI action. Notebook displays saved results only. No new
alignment training queued.


## Focused single-player alignment — 24 October 2026

Notebook25 shows the completed six-epoch run on600 Training/150 Validation
histories,one selected player context vector and net-x question per example.
Qwen option/generated accuracy improved33.3%→62.0%;contrasting vectors21.3%
option accuracy,zero33.3%;direct linear readout72.7%. This supports a restricted
input-dependent movement-to-word mapping,not complete translation or tactics.
Read ALIGNMENT_SINGLE_OBJECT.md. Finalepoch6 projector saved locally;encoder and
LLM stayed frozen. No Testing use or queued training. Notebook reads saved
results;section21 text preview still does not load this connector.


## Joint x/y alignment — 24 October 2026

Notebook26 shows the completed incremental run: shared projector warm-started
from x-only weights, four fixed joint epochs, exact x replay and new y data.
Validation x62.0%→65.3%, y34.0%→57.3%; contrasts14.7%/23.3%,zero33.3%.
Generated accuracy matches these overall per-axis scores;all words permitted.
Aggregate x improved,but17previouscorrect answers regressed and22errors improved.
Read ALIGNMENT_XY.md for precise results and limitations. This is restricted
individual direction mapping,not relationships or tactics. Oldx andnewjoint
checkpoints both preserved locally. Notebookonlyreads reports;no auto-training,
Testing use or queued continuation.


## Alignment-v1 candidate — 25 October 2026

Notebook27 displays the completed first three-task candidate. Generated Validation
x64.7%,y70.0%,separation42.0% (option42.7%). X declinedonecase,yimproved;
relationshipstillweakversus directMLP54.7%. All finalwordsarepermitted;errorsare
factualclasses. Read ALIGNMENT_V1.md. Projector-onlyconnector.pt and manifest
exported with matchingencoder/Qwen dependencies,sourcehashes andlimitations.
This is an evaluatedcandidate,not validated completedalignment or a tacticmodel.
Notebookreads results only;no training or LLM service starts onopen. No Testing,
queued continuation or downstreamclassifier.

## Saved-connector interface comparison — 25 October 2026

Section32 reads the inference-only comparison under
outputs/alignment/connector-interface-2026-10-25/. All150 original relationship
Validation examples are compared with their historical63/150baseline. The saved
MLP and both backbones stay frozen; only prompt/answer format and decoding change.
Read CONNECTOR_INTERFACE_TEST.md. No automatic inference, training, download or
Testing evaluation occurs on notebook opening. The drafted two-step training
runner remains unexecuted; the user currently requested this comparison first.

The interface test was stopped by user after28cases:8/28new versus15/28old on
samecases. Section32 now reports this partial result,24C/4B/0Aoutputs,validuncapped
finals,5/25paircoverage,and122not evaluated. No training followed; no inference
remains active. It does not show a completed150-case score.

## V1-first downstream research plan — 25 October 2026

Section33 records the proposed order: evaluate saved V1 for direct activity
prediction and classification from Qwen hidden states; consider V2 alignment
training afterward. It explains why movement-fact accuracy is an intermediate
measure, the group-input interface still to define, and matched downstream
controls. Read-only documentation; no experiments, V2 or download started.

## First V1 activity classification — 25 October 2026

Section34 reads the completed classifier reports and full beginner explanation in
ACTIVITY_CLASSIFICATION_V1.md. All565 Training scenes,184Validation,178Testing;
only linear heads trained on frozen V1/Qwen representations. Primary balanced
accuracy64.0%Validation/60.6%Testing, below movement+ball70.3%/72.7% and geometry
78.8%/82.0%. Training100% does not establish generalization. Testing evaluated once
after saved heads; no tuning or new V2. Section displays class counts, all baselines,
confusion matrices, inspected summary figure, histories, source labels/provenance
and actual Testing predictions. Opening does not load Qwen, infer, fit or evaluate.
Reports: outputs/classification/activity-v1-2026-10-25/. Local features/heads remain
under ignored checkpoints/classification/. Direct LLM activity answers untested.

## V1 paper-guided investigation — 25 October 2026

Section35 reads Training/Validation-only source review/diagnostics and
ACTIVITY_V1_INVESTIGATION.md. Important distinction: SensorLLM's official task
stage also trains its projector; our original head-only test was restricted.
Shows Training-gameCV choices, readout/input controls, ordering fragility,
scale control and the matched copied-MLP task diagnostic (68.5%Validation vs64.9%
frozen control, still below stronger references). Original V1 preserved, no new
Testing or V2 alignment. Opening never trains or loads Qwen. Completed reports
under outputs/classification/activity-v1-investigation-2026-10-25/.

## Alignment usefulness control — 25 October 2026

Section36 compares the task-trained aligned start68.5%Validation balancedaccuracy
with fresh-connector task-only59.0%, same trained movementencoder/frozenQwen and
8epochbudget/all565Traininglabels. Handoffs25/49vs11/49; ordinaryaccuracy76.6%vs76.1%
(nearlyequal). Shows initial evidence under this schedule, not general significance
or superior languagepipeline vs movement+ball70.3%/geometry78.8%. See
ALIGNMENT_USEFULNESS_CONTROL.md and comparison.json under outputs/classification/
activity-no-alignment-2026-10-25/. No Testing, V2, new download or queued experiments.
Notebook opening only reads saved data; original models preserved.

## Labeled-data encoder/joint fine-tuning — 25 October 2026

Sections37and38 present the two SEPARATE completed runs requested by the user.
NETS-style encoder+pooled head: bestepoch10/stopped18,Validation balancedaccuracy
76.2%,handoffs34/49. Joint encoder+V1MLP+head with Qwen fixed: bestepoch6/stopped14,
64.95%,handoffs23/49. Both use565Training/184Validation, independent original starts,
max30/patience8 with Validation selection; no Testing. Separate histories/plots/
confusions/game scores/provenance and full explanation ACTIVITY_FINETUNING.md.
Opening reads reports only, never trains. Original checkpoints preserved, new
fine-tuned weights are activity-supervised and cannot be called label-free starts.
Joint run is our extension, not exact SensorLLM. No further run/download queued.

## Encoder adaptation with the translator frozen, and experiment overview

Section39 reads ACTIVITY_FROZEN_MLP.md and the separately saved frozen-MLP run.
The encoder/classifier learn; V1 MLP/Qwen stay frozen, with gradients passing
through their operations. Section40 groups all saved activity/probe comparisons,
including the initial random-encoder controls and the exploratory diagnostics.
It reads activity-experiment-overview-2026-10-25.json; it never runs models,
optimizers, data preparation or Testing. Historical Testing is kept in its
original report rather than assigned to later checkpoints. Start training only
through the explicit authorized CLI, not opening the notebook.

## Diagnostic sequence: sections 41–44

Section41 compares linear access to activity information at the original encoder,
V1 MLP and Qwen, with the same Training-game classifier selection and optional
fold-fitted PCA32. Geometry with/without direct ball features is a separate control.
Section42 browses24deterministically selected disagreement examples; trajectories
and player–ball distances are descriptive coordinate evidence, not possession labels.
Section43 reads the reduced-label aligned/fresh comparison: three nested LABEL
SUBSET seeds at58/140/281scenes, fixed8epochs, frozen encoder/Qwen, original V1 or
fresh MLP plus identical fresh head. The100%point reuses the original eight-epoch
pair. Error bars describe subset variability only, not confidence across games.
Section44 embeds ACTIVITY_DIAGNOSIS_SEQUENCE.md with methods, actual findings,
tracking-quality caveats and a proposed targeted V2. No automatic V2 is started.
All cells read saved JSON/images; no model/optimizer/data rebuild or Testing runs.


## Section 45: next-chat V2 plan

Section 45 records the 27 October 2026 decision to plan V2 from the original
V1 MLP, keeping the movement encoder and Qwen frozen initially. It explains the
results motivating this choice, replay of old QA, ball/temporal relationship
examples, text sanity checks before training, and matched downstream controls.
It is documentation only. The next task is designing questions and calculating
real Training examples; no V2 training starts when the notebook is opened.
