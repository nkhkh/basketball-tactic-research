# Controlled temporal/team wording investigation

**COMPLETE.** Read V2_TEMPORAL_TEAM_WORDING_CONTROLLED_RESULTS.md and notebook58. Working answer forms: fullsentences forG1/G2, short ordered sentences forG3. ExactG3question phrasing remains sensitive to grading. No training launched.

The earlier wording recommendation is withdrawn. Its raw outputs remain preserved as a limited diagnostic. User authorized a redesigned investigation; no MLP training.

## Fixed design before inference

- Answer form: compact named categories, short factual sentences, full factual sentences. All preserve the same role/quantity/window facts; rich targets retain all three windows.
- Question form: direct versus explicit last-to-first comparison. Output instructions are separate, so the question comparison does not change answer format.
- Screen:162fresh Training histories,9per family across18families. Basic categories balanced3each. All6question/answer combinations see the same histories and trend-card facts:972generations.
- Lock one combination perG1/G2/G3 using usable correctness (facts plus requested output-form compliance), then semantic correctness, claimF1, caps, target-token cost and declared order. No confirmation-based choice.
- Confirmation:216fresh Training histories,12per family. Basic categories balanced4each. Run selected combination on three paired evidence levels: trend cards, signed changes, endpoint values:648generations.
- Total1620generations from378histories; repeated presentations are paired comparisons, not1620independent examples. Greedy, non-thinking, max256output tokens, batch4, pinned frozenQwen1.7B. No new model/download/training/Validation/Testing.

## What these controls do and do not establish

Trend cards intentionally supply thresholded qualitative facts (up/down/steady). They test language rendering, roles, chronology and output following only. They are an oracle diagnostic and cannot demonstrate motion inference or MLP trainability. Signed changes remove subtraction but retain category/threshold reasoning. Endpoints require subtraction and threshold reasoning. All three use only the queried quantities, not a long unrelated statistics table. None of these reader facts may enter the embedding training prompt.

Answer forms and question forms are crossed, so we can inspect each factor while holding the other fixed. The screen chooses a practical wording combination per module. It does not establish the best downstream MLP or classifier; those remain empirical budgeted training experiments.

Source histories exclude the fixed3000Training budget, the108previous temporal reader histories, and raw intervals overlapping recorded priorH10reader probes. Screen and confirmation have disjoint raw source intervals and stable game partitions. These are still development examples from the same Training games, not an independent benchmark. New378reader histories are reserved for this study; future full-data training exports must account for them. Existing full/budget artifacts are not rewritten.

Fixed conservative scoring separates facts, exact target, role/window identity, order, completion and output caps. Partial recognized facts still receive partial credit if a later window is missing. Unrecognized paraphrases remain unscored. All1134canonical target/rendering checks and4meaningful unit tests passed before model inference. Prompts/cases never changed after outputs. A scoring omission was corrected after448screen responses: the predeclared up/down/steady ontology now receives semantic credit, while requested output-form compliance is separate. Original scores/responses/protocol are archived. No choice or confirmation existed; the amendment was locked before resuming. This is exploratory scorer development before held-out confirmation, not blind preregistration.

Status: final hostsession23362 completed exit0; all1620responses saved and independently audited; all448earlier responses retained. Locked configuration configs/temporal_team_wording_controlled.json; source src.evaluation.temporal_team_wording_controlled. Output outputs/alignment/alignment-v2-temporal-team-wording-controlled-2026-10-29. Stop after saved-only audit/report; no automatic MLP training or next sweep.
