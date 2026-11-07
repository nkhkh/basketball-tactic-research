# Testing on additional games: feasibility and protocol

Researched3November2026. Read-only research; no raw game download, provider message, new labeling, model training or evaluation was launched.

## Finding

The public SkillCorner basketball release contains raw tracking and Dynamic Events for10games, plus season-level aggregates over293games. The ten public game IDs exactly match our6Training/2Validation/2Testing assignments:114086,114099,114169,114234,114243,178442,179612,184439,188630,191313. There is no unused game in that published list. Aggregate CSVs do not contain the frame-level histories required by this classifier. Sources: [official repository](https://github.com/SkillCorner/opendata-basketball), [published match folders](https://github.com/SkillCorner/opendata-basketball/tree/main/data/matches), [primer](https://github.com/SkillCorner/opendata-basketball/blob/main/docs/PRIMER.md). Local evidence: configs/data_preparation.json and README.md.

## Route1: additional SkillCorner games, recommended

SkillCorner advertises basketball tracking and Dynamic Events beyond the public sample. Its repository invites research inquiries, but no guaranteed free academic-access program, price, delivery time or specific additional-game entitlement was verified. Request several additional ACB games in a compatible export. This is a possible access route, not data already obtained. Sources: [official basketball offering](https://landing.skillcorner.com/sports/basketball), [repository contact section](https://github.com/SkillCorner/opendata-basketball#contact-us).

Ask for full tracking, game/roster metadata, possession boundaries and Dynamic Events including picks and handoffs, with timestamps and compatible schema. Prefer several whole games, e.g.3–5as a practical initial request, rather than one favorable game; this is not a statistical power guarantee. Select games using a predetermined date/availability rule, never model performance. Ensure none occur in any encoder training, QA alignment, supervised fitting, validation or earlier evaluation artifacts. Enough handoffs matter more than an arbitrary total scene count; report the actual support and uncertainty rather than promising significance.

The existing label target is provider-generated picks (including pick-and-pop) versus handoffs, not expert-adjudicated activity truth. New same-provider data can preserve that target. Sources: [pick definition](https://github.com/SkillCorner/opendata-basketball/blob/main/docs/data_dictionary/picks.md), [handoff definition](https://github.com/SkillCorner/opendata-basketball/blob/main/docs/data_dictionary/handoffs.md), [event-generation description](https://github.com/SkillCorner/opendata-basketball/blob/main/docs/PRIMER.md).

Possible request text, **not sent**:

“We have completed a basketball tracking study using your10-gameACB open dataset. We would like to evaluate fixed models on3–5additionalACB games excluded from the public sample, for academic research. Could you provide compatible full tracking, game metadata and Dynamic Events/possessions including picks and handoffs, or advise on academic access and publication permissions? We would use these games exclusively for a locked external evaluation, acknowledge SkillCorner and report results regardless of outcome.”

## Route2: public NBA SportVU archives, feasible but a larger project

Public repositories list downloadable archived games and provide player/ball visualization code. Example: [NBA-Player-Movements data directory](https://github.com/linouk23/NBA-Player-Movements/tree/master/data/2016.NBA.Raw.SportVU.Game.Logs), and [BasketballData](https://github.com/rajshah4/BasketballData). I verified listed archive entries and documented formats, not downloaded/decoded a game. File completeness, usable timestamps and permitted reuse must be checked before adopting a particular archive. The [Moment parser](https://raw.githubusercontent.com/linouk23/NBA-Player-Movements/master/Moment.py) exposes player/ball positions and game clocks, in a different schema from our SkillCorner files.

A SportVU evaluation requires a separate adapter: reconstruct continuous time without repeated/overlapping event segments; verify sample rate and coordinates; centre/rotate to the existing convention; identify offense/defense and stable lineups; check tenplayers+ball coverage and halfcourt eligibility; reproduce the fixed51-frame histories/17observations/threewindows. NBA versus ACB and optical versus broadcast-derived tracking introduce domain changes. Freeze deterministic conversion rules before scoring; do not tune coordinate transforms or thresholds to improve new-game results.

I did not verify an accompanying ready-made, compatible pick/handoff annotation set. Tracking/event IDs or ordinary play-by-play are not sufficient evidence of those labels. Unless verified annotations are found, annotate actions/possession boundaries and event centres independently, preferably with basketball-knowledgeable reviewers and adjudication, blinded to all model predictions. Preserve our pick-and-pop inclusion/combined-event exclusions. If labels are manually adjudicated rather than provider-derived, report that label-source change explicitly. Do not generate “ground truth” using the same geometric rules/models being evaluated. This route tests cross-dataset generalization, not an interchangeable extension of the current benchmark.

Video-only action datasets are not immediate substitutes: our input requires physical-court trajectories for all ten players and the ball, plus compatible event labels. Building tracking from broadcast video is outside the current research completion scope.

## Locked evaluation after data access

1. Register additional game IDs, provenance, inclusion/exclusion and label definitions before predictions. Preserve all eligible selected plays and disclose exclusions; do not select clean-looking/correctly classified examples. A separate engineering pilot may be used, but if its model performance informs changes it must be excluded from confirmatory scoring.
2. Hash selected source checkpoints now: primary3000QA alignedQwen and matchedNETS, with all three saved classifier seeds. These are the primary confirmation models fixed from existing development evidence, not winners selected after new scores. Component models can be prespecified secondary comparisons.
3. Keep the original Training-fitted scalers, heads, class mappings, decision rule and preprocessing. No new-game normalization fit, QA alignment, encoder update, fine-tuning, calibration or checkpoint/seed selection.
4. Run inference only. For full-data primary comparison this is6savedmodels (NETS/ours ×3seeds), not6trainingfits. To confirm label efficiency, apply all30existingNETS/ours checkpoints across5budgets×3seeds to the same new games. All four component conditions plusNETS across all budgets would be75inference branches; choose this scope before outputs, not after.
5. Save raw logits/labels/predictions, both-class precision/recall/F1, macroF1, balanced/ordinary accuracy, support, confusion matrices and per-game results. Report each seed and paired differences. Uncertainty should account for shared games/possessions; three seeds on the same scenes are not independent samples. With few newgames, describe game-level uncertainty and avoid overconfident significance statements.
6. Audit all predictions and confirm unchanged checkpoint/scaler/source hashes. Report negative as well as positive results, then freeze the final paper tables. If the new evaluation leads to method changes, it becomes development data; it cannot also be presented as untouched confirmation of the revised method.

Inference can reuse our selected models; the hard part is obtaining compatible tracking and labels. A fresh same-provider evaluation would address the current developmental reuse ofTesting; it cannot guarantee a positive result.

## Existing-data fallback

No existingTraining/Validation game can be renamed an unseen test for our present models. A proper new game-held-out cross-validation study on these ten games would refit all data-dependent stages (trajectory learning, QA alignment, supervised classification and selection) without the heldoutgame. Reusing encoders/MLPs already trained on it would not be clean inductive confirmation. This is a heavier retraining extension, not new independent data, and is not launched by this research.

## Recommendation

Prioritize a request for additional same-schemaSkillCornerACB games. In parallel the manuscript can proceed using the current developmental-testing limitations. SportVU is a public fallback if the annotation/adapter effort fits the project scope. Neither route is an immediate unused-game download from our current release, and no provider contact was sent.

## Follow-up search: public forks and additional releases checked3November

Performed a deeper public-data search at the user’s request. Machine-readable metadata/receipts are under outputs/research/skillcorner-extra-games-2026-11-03/. Official repository metadata has onebranch, no tags/releases; inspected all23listedfork default-branch file trees without truncation, plus14relevant independent basketball project inventories/README sources. None yielded a verified additional tracking/game-events file set outside the original tenIDs. Several projects download the same public release; the college-guard sample is simulated data, not an independent SkillCorner game. HuggingFace’s SkillCorner search returned the official football body-pose dataset, not basketball. These checks do not claim to inventory private or unindexed provider data.

A newly verified **conditional access route** is the official AnalyticsCup2rules: selected finalists may receive additionalACB data under an EULA after finalists are announced8January2027. It is not an immediate free download and selection/access is not guaranteed. The additional10trackinggames advertised in the public football track are football, not basketball. [Official event page](https://pysport.org/analytics-cup/editions/analytics-cup2). Registration/eligibility for this existing project was not assessed, and no entry was made.

Provider API delivery needs authorized credentials, not just an open-source downloader. [Official pipeline prerequisites](https://github.com/SkillCorner/SC_cloud_pipeline_template#what-you-need). The current public contact route is [SkillCorner contact form](https://www.skillcorner.com/contact-us), with contact@skillcorner.com published on the [officialGitHuborganization](https://github.com/SkillCorner). A specific local request is prepared in SKILLCORNER_ADDITIONAL_GAMES_REQUEST.md. No external message, registration, purchase or rawgame download occurred. Extra games obtained:0.
