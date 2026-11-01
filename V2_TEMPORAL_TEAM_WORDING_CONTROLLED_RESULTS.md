# Controlled QA wording investigation

**No MLP training. Frozen Qwen1.7B, greedy non-thinking.** The previous wording recommendation is withdrawn. This study separates question phrasing, answer form and numerical reasoning.

## Design and interpretation

Screen:162fresh Training histories,9per family; three answer forms crossed with two question forms on the same facts (972responses). Basic categories have three examples each per family. Rich cases span multiple temporal patterns. One combination per module is selected before confirmation. Confirmation:216new Training histories,12per family, with three paired evidence levels (648responses). Total1620saved continuations from378histories, not1620independent examples.

**Trend cards deliberately supply the qualitative fact (up/down/steady).** They test rendering, terminology, roles/order and instruction following. They cannot establish numerical reasoning, movement understanding or embedding alignment. Signed changes remove subtraction but retain threshold handling. Endpoints require both subtraction and threshold handling. Only requested quantities are supplied. No reader evidence is permitted in the eventual embedding input.

Source intervals are outside the fixed3000Training budget and disjoint from recorded earlier reader intervals, screen versus confirmation and each other. They still come from existing Training games. The378histories remain part of the raw full inventory; a future full-training export must exclude them if retaining the reader reservation. No Validation or Testing was used.

## Screen: facts versus requested form

“Semantic” credits recognized equivalent meanings, including up/down/steady. “Usable” requires all requested facts plus output-form compliance. Compact categories that simply copy the oracle words can be factually faithful while failing the requested canonical vocabulary. Exact target text, completion, order and caps are separately recorded.

| Module | Question | Answer form | Semantic correct /54 | Form compliant /54 | Usable /54 | Claim F1 |
|---|---|---|---:|---:|---:|---:|
| G1 | direct | compact | 28 | 0 | 0 | 51.9% |
| G1 | direct | short_sentences | 40 | 54 | 40 | 74.1% |
| G1 | direct | full_sentences | 54 | 54 | 54 | 100.0% |
| G1 | explicit_comparison | compact | 8 | 0 | 0 | 14.8% |
| G1 | explicit_comparison | short_sentences | 47 | 21 | 20 | 87.0% |
| G1 | explicit_comparison | full_sentences | 52 | 5 | 5 | 96.3% |
| G2 | direct | compact | 19 | 0 | 0 | 35.2% |
| G2 | direct | short_sentences | 37 | 35 | 32 | 68.5% |
| G2 | direct | full_sentences | 46 | 49 | 45 | 85.2% |
| G2 | explicit_comparison | compact | 6 | 0 | 0 | 11.1% |
| G2 | explicit_comparison | short_sentences | 45 | 36 | 35 | 83.3% |
| G2 | explicit_comparison | full_sentences | 54 | 11 | 11 | 100.0% |
| G3 | direct | compact | 48 | 0 | 0 | 93.7% |
| G3 | direct | short_sentences | 36 | 52 | 36 | 86.0% |
| G3 | direct | full_sentences | 24 | 49 | 24 | 69.8% |
| G3 | explicit_comparison | compact | 34 | 0 | 0 | 66.0% |
| G3 | explicit_comparison | short_sentences | 33 | 53 | 33 | 82.1% |
| G3 | explicit_comparison | full_sentences | 24 | 52 | 24 | 72.2% |

## Screen-selected choices

| Module | Question form | Answer form |
|---|---|---|
| G1 | direct | full_sentences |
| G2 | direct | full_sentences |
| G3 | direct | short_sentences |

Ties use semantic correctness, then claimF1, caps, canonical token cost and declared candidate order. A selected combination can be a tie-break choice; the entire screen table is retained rather than claiming a unique superior wording.

## Paired confirmation on the selected choices

| Evidence | Module | Semantic correct /72 | Usable /72 | Claim F1 | Caps |
|---|---|---:|---:|---:|---:|
| trend_cards | G1 | 72 | 72 | 100.0% | 0 |
| trend_cards | G2 | 58 | 57 | 80.6% | 0 |
| trend_cards | G3 | 47 | 47 | 86.4% | 0 |
| signed_changes | G1 | 17 | 0 | 23.6% | 0 |
| signed_changes | G2 | 34 | 15 | 47.2% | 0 |
| signed_changes | G3 | 4 | 3 | 52.5% | 0 |
| endpoints | G1 | 37 | 2 | 52.8% | 1 |
| endpoints | G2 | 37 | 7 | 51.4% | 2 |
| endpoints | G3 | 8 | 8 | 56.7% | 0 |

These paired evidence levels distinguish rendering from numerical processing; the confirmation did not select or retune the wording. They are not the trained MLP’s QA scores.

## Secondary clause audit (post-hoc, choices unchanged)

The primary parser can combine two comma-separated quantities into one polarity set. For example, “defensive centre x increases, defensive spread decreases” is correct for two different quantities, but the primary parser can mark the spread ambiguous. A secondary audit treats a comma before an explicit offensive/defensive/Ball subject as a clause separator. It changes no words, facts or window labels. This is a post-hoc structural correction; it does not replace primary scores, select another winner or constitute fresh confirmation. Both sets of scores and every changed case are saved.

| Evidence | Module | Clause-audited semantic correct /72 | Clause-audited usable /72 |
|---|---|---:|---:|
| trend_cards | G1 | 72 | 72 |
| trend_cards | G2 | 58 | 57 |
| trend_cards | G3 | 60 | 60 |
| signed_changes | G1 | 17 | 0 |
| signed_changes | G2 | 34 | 15 |
| signed_changes | G3 | 4 | 3 |
| endpoints | G1 | 37 | 2 |
| endpoints | G2 | 37 | 7 |
| endpoints | G3 | 8 | 8 |

The clause-audited screen gives the same module choices as the original screen: False. This is a robustness check only; original choices remain fixed. Answer-form choices remain unchanged for all three modules. G1/G2 retain direct questions. For G3, the clause-audited screen favours explicit-comparison questions with the same short-sentence answer form. The G3 question-phrasing choice is therefore not robust; only the originally locked direct prompt was confirmed. Do not promote the alternative as confirmed or call the direct G3 phrasing uniquely best.

Qualitative inspection of the remaining trend-card G3 rejections found further conservative-parser misses, including “Ball distance to offensive team centre remains steady”, which expresses unchanged but is missed because of quantity word order. Two outputs gave the correct Earlier/Middle/Later category sequence without the requested named-quantity sentences. One inspected Ball-motion answer genuinely changed the later y-trend incorrectly. Another distance answer added an unsupported x/y-coordinate gloss. These are post-hoc assistant review notes, not a blinded new score. Do not treat every unrecognized description as a factual model error.

## What this supports

The working recipe is direct questions with full factual sentences for basic movement/relationships, and shorter named-quantity sentences for ordered temporal descriptions. Keep the direct temporal prompt as the confirmed reference, with exact G3 question phrasing unresolved. This is supported as a rendering/instruction-following choice, not as the best proven MLP objective. Numerical evidence remained much weaker, including when signed changes were supplied. Endpoints did not consistently underperform signed changes, so the gap cannot be attributed solely to subtraction. Numerical representation, threshold handling and output following remain mixed limitations. The selected temporal answers had no cap hits on any confirmation evidence level; current numerical temporal errors cannot be dismissed as truncation. The actual budgeted alignment must test whether the pooled embeddings can convey these qualitative facts.

## Concrete selected QA examples

**G1** — offense_x

In the middle window, what is the net x-direction of the offensive team centre?

> The offensive team centre moves in the negative x direction.

**G2** — offense_spread

From the first to the last observation of the earlier window, how does the offensive team spread change?

> The offensive team becomes more compact.

**G3** — offense_motion_spread

Describe the offensive team centre x-direction and team spread within the earlier, middle, and later windows, in that order.

> Earlier: Offensive centre x unchanged; Offensive spread decreases. Middle: Offensive centre x increases; Offensive spread decreases. Later: Offensive centre x increases; Offensive spread decreases.

## Scoring amendment and limits

After448screen responses, the initial scorer omitted the predeclared up/down/steady ontology and wrongly treated those synonymous meanings as unknown. The run was interrupted before selection/confirmation. Original protocol/code/answers are archived. The correction separates semantic truth from form compliance; primary selection uses both. All448prompts and response text/tokens were retained unchanged and rescored consistently; no prompts/cases changed. The updated scorer/selection was frozen before resuming and before any confirmation. This is a disclosed exploratory scoring amendment, not blind preregistration. One interrupted batch may contain up to four unretained partial attempts; the1620figure counts saved complete continuations only.

The parser remains conservative and may miss unfamiliar paraphrases. Basic answers are scored for the requested category; rich answers explicitly score roles, quantities, window identity and order. No confidence or significance claim is made from repeated presentations or within-game correlated histories. No text-only screen can establish the best MLP objective; a controlled alignment run is still required.

## Next step

Review the selected examples and the rendering-versus-numerical confirmation together. selected_wording.json records the per-module renderer/question choices without rewriting the existing datasets. Before any optimizer run, create a versioned dataset export with the selected wording, agree sum-vector scaling and loss weighting, and lock the measured training budget. No alignment, classification fit, thinking, model switch, download, promotion or push followed this investigation.
