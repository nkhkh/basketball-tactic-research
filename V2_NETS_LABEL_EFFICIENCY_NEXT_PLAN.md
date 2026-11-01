# Classification hypothesis and NETS comparison — 31 October 2026

Design/research only. No additional training, data expansion or Testing evaluation launched. User clarified the primary objective: establish activity-classification gains and labeled-data efficiency from language alignment relative to a NETS-style trajectory model; geometry is secondary, and reliable generated descriptions are not the central hypothesis.

## What the current evidence supports

All16 completed classifiers use the same nine temporal/team vectors, 565Training labels and fixed178Testing scenes. B head-only Testing balanced accuracy79.37% versus originalV2 head-only68.09%: +11.28percentage points. B joint82.76% versus originalV2 joint74.54%: +8.22points. OriginalV2 is an older individually language-aligned MLP, not a no-language or no-alignment baseline. Thus the current result supports the new group/temporal alignment recipe over the old alignment under the matched classification interface. It does not isolate language alignment from extra pretraining exposure, wording, pooling or temporal windows. Only one alignment seed was used; the Testing split has23handoffs across2games. Bjoint82.76 versus Aencoder_head82.44 differs by one correctly classified pick, so no robust-winner claim.

Historical local NETS-style Validation76.18 used the same565labels but ten observed snapshots and288-dimensional pooling, versus current17observedtimestamps/threeH10windows. It has not been matched to this new context or evaluated alongside these models onTesting. Published NETS scores are neither this local baseline nor the same metric/task.

## Geometry in plain language

The geometry baseline calculates team-centroid coordinates, team spread, Ball position, nearest Ball-to-offense/defense distances, closest opposing-player distance, and average speeds directly from observed coordinates. A small classifier learns to map those calculated numbers to provider picks/handoffs. It bypasses the learned trajectory encoder, alignment MLP and Qwen. It is a hand-engineered-feature sanity baseline, not the primary NETS comparison. Source:src/evaluation/embedding_probe.py:geometry_features.

## Primary paper reread

Hauri and Vucetic, Group Activity Recognition in Basketball Tracking Data—Neural Embeddings in Team Sports(NETS), https://arxiv.org/pdf/2209.00451 (sections4,6;Tables2,5;retrieved31October2026).

Paper data:632games,113760possessions,869905playsequences; weak labels45802pick-and-roll/15251handoff/808852other. Ten observed steps at.12seconds. Classification downsamples Training other plays to the pick-and-roll count. They manually annotate1800balanced samples,900fine-tuning/900Testing, and combine future-velocity pretraining, weak-label tuning and manual-label tuning. Table5 reports per-class F1 .951/.938/.902 after sequential weak/manual tuning. These are3-class per-classF1, not our binary balanced accuracy. Their Table2 weak-labelTestingF1 .856/.768/.988 is a separate evaluation; do not mix those results or data budgets. Our labels are provider pick-family(includingpick-and-pop)andhandoff, noother, no independently verified manual-label set. Therefore no claim of beating the published paper by comparing82.76 to a paper F1 number. Our encoder96width/2Transformerlayers differs from their256width/8layers; refer to our control as NETS-style, not an exact reproduction.

## Proposed primary experiment

Measure a classification label-budget learning curve, e.g.10/25/50/100percent of eligible Training labels, using identical nested stratified subsets across methods, disjoint games for Validation, and repeated subset/head seeds. Explicitly report actual counts/classes/games and whether a point averages label draws, classifier seeds or independent alignment seeds. Freeze the alignment dataset and amount of label-free tracking exposure across this sweep; vary one data budget at a time.

1. Matched NETS-style no-language baseline: same original encoder277, same17timestamps/threewindows, same contextual team/Ball grouping, concatenate all nine96-wide groups into864features and classify directly. Test frozen encoder+head and trainable encoder+head. Preserve original single-window NETS-style as a contextual reference. Classifier-capacity and compute differences need reporting; a modest matched-capacity non-language head is a useful control so Qwen's larger representation is not the only explanation.
2. Same encoder→fresh random projector→frozenQwen→classifier, with no QA alignment. This isolates the added alignment stage more directly than originalV2, which was already aligned.
3. B alignment-only MLP→frozenQwen→classifier, with frozen-backbone head-only and task-adapted encoder/MLP/head variants. All runs start from the original encoder and alignment-only copies independently, never an activity-tuned checkpoint.

Keep observation context, source games, activity-label budget, class weighting, checkpoint-selection policy and reasonable optimization opportunity matched. NETS-style must have its intended trainable-encoder comparison, not only an artificially frozen weak baseline. Same Training-only preprocessing rules, no Validation fitting. Reusing an encoder/MLP trained on all565activity labels for a10percent point would invalidate the low-label claim. At each budget, start from activity-label-free checkpoints. Data-budget curves normally use independent fits from the same starts; a true cumulative-label adaptation study is a separate schedule and must account for repeated exposure/compute.

Useful eventual claim: aligned models outperform matched NETS-style at the same activity-label count, or attain a target classification score with fewer activity labels. This is labeled-data efficiency, not proof of less total data/compute: Qwen has external language pretraining and alignment adds trajectory-derived supervision. Count activity labels, unique tracking scenes, QA pairs and repetitions separately.

Do not automatically scale to80690QA first. Lock a strong matched baseline/no-alignment control and label-efficiency design, then consider full-Training alignment as a distinct data-scale experiment while preserving a frozen question distribution and counting reader reservations. All G1/G2/G3 remain mixed from the first epoch. No further wording/model/thinking sweep is implied.

## Prediction versus generated language

Our deployed classification path already uses encoder→MLP→frozenQwen hidden representation→binary head; it does not generate descriptions or thinking. Generated QA can remain an auxiliary alignment diagnostic and be omitted from the main classification inference path and main claims. Qwen itself is still part of the classifier; removing it is another ablation, not the same as removing answer generation. Do not claim faithful natural-language explanations, reasoning or temporal-description mastery. Retain weak QA results honestly in analysis/limitations if relevant to the alignment mechanism.

## Evaluation boundary

The existing Testing results are now disclosed. They remain valid results of the16fixedpreselected classifiers, but subsequent model decisions informed by them cannot use the same split as an untouched confirmation set. For a stronger follow-up use genuinely fresh held-out games or a locked game-level validation/confirmation design with transparent reuse history. Our narrow binary event-centered task also differs from continuous-game detection and a3-class manual-label benchmark. A manual annotation/quality audit and eventual other class strengthen claims about real tactics rather than provider-label agreement; these are separate from simply increasing QA count.

No model promotion, training, new Testing access, download or push authorized by this design document. Next concrete deliverable is an executable matched NETS-style/no-alignment label-budget protocol and data inventory, before any new optimizer run.
