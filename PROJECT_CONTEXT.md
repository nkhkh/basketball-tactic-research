# Project understanding and proposed technology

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
