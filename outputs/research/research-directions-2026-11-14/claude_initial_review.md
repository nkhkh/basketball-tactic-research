# Initial Claude Opus 5.5 review: archival draft

This is an unedited independent review, preserved for provenance. It is NOT the final recommendation. Parent review identified factual and inferential problems: SensorLLM is not a three-class task; 3000-versus-5400 QA is a treatment comparison, not a noise estimate; fixed-epoch retraining cannot make the four previously used games fresh evaluation; the cited geometry comparison needs protocol matching; a three-of-four-game rule is not statistical evidence; a null difference is not equivalence or proof of an input-conditioning mechanism. Refer to the final research-directions report for the corrected synthesis.

+# Research directions: critique of the current study and options for next steps

Everything here was read-only: I launched no runs, fitted no models, made no contact, downloaded nothing and changed no project files. To read the two PDFs I extracted their text with macOS PDFKit into scratch files under `/private/tmp/claude-501/-Users-nadimkhamis-Documents-ChatGPT-RESEARCG-PROJECT/6db7baef-290c-49ce-a54a-1ac95d465e36/scratchpad/pdf/`. The per-game numbers below are means over the three seeds, which I computed from the `by_game` fields in the saved `results.json`/`Testing.json` files. They are not in any report yet.

## 1. Where the study stands relative to the two source papers

**What we replicated or adapted (not a contribution in itself):**
- **From NETS:**
  - An LSTM, then a Transformer, then team-sum pooling, pretrained on velocity forecasting with L=10, Δt=0.12 s and H=10/20/40 (NETS p.3–5, §3.3, §4.1, Figs. 3–5).
  - The idea that pretraining helps activity recognition (Table 3, p.7).
- **From SensorLLM:**
  - A frozen LLM with a trainable MLP alignment module (§3, p.3).
  - Question–answer alignment generated automatically from templates (§3.1–3.2, p.3–4).
  - A classifier on the final hidden state (§3.3, p.5).
  - The "task-only" ablation that skips alignment (Table 3, p.7).

  Our "aligned Qwen beats unaligned Qwen" result is essentially SensorLLM's Table 3 repeated in a new domain.

**Where we differ from both papers (to disclose, and in places a real difference):**
- Both papers are 3-class problems with an "other" class:
  - NETS: 869,905 sequences, 1,800 manual labels, weak rule-based labels (p.5 §4.2; Table 5, p.7).
  - SensorLLM: subject-independent splits across 5 datasets (§4.1, p.5).
- We classify **only provider-detected events, centred on the provider's timestamp**, as pick vs handoff, with no detection and no "other" class.
- SensorLLM freezes its time-series encoder (p.3); ours is trainable during fine-tuning.
- NETS's best result depends on weak labels before manual labels. Without them, its manual-only fine-tuning reaches F1 .784/.813/.844, below its own rules at .869/.874/.893 (Table 5, p.7). We have no weak-label arm, so we compare against a weaker NETS regime than the one the paper recommends.

**What the current data support:**
1. **The no-Qwen bypass cells are new.** SensorLLM's Chronos+MLP baseline (Table 2, p.7) is only an unaligned bypass; it never tests an aligned bypass. Our 2×2 adds that.
2. **The alignment effect only appears through the LLM.**
   - Without Qwen, aligned ≈ unaligned: Testing 75.05 vs 75.41, Validation 77.60 vs 79.91.
   - Through Qwen, aligned > unaligned, consistently across all four non-training games at 100% labels:
     - 179612: 82.7 vs 81.5 (+1.2)
     - 184439: 78.2 vs 73.0 (+5.2)
     - 188630: 84.4 vs 80.0 (+4.4)
     - 191313: 93.5 vs 86.9 (+6.6)
   - So the aligned MLP is not a better feature extractor on its own. It is better *as Qwen input*.
3. **Factual checks contradict the "reasoner" framing.** SensorLLM judges its generated text with BLEU, ROUGE, SBERT and GPT-4o ratings (Table 1, p.6) and calls the model a "sensor learner, reasoner, and classifier" (abstract, p.1). Our exact factual scoring of temporal (G3) answers gave about 1–2% full accuracy, yet the downstream gains appeared anyway. That gap between alignment quality and downstream usefulness is a modest, defensible methodological point.

**New claims that are possible but not yet supported:**
- That the alignment benefit depends on the *semantic content* of the question–answer pairs.
- That the full pipeline beats NETS-style learning beyond our two Testing games.

**Speculation (do not write these as findings):** LLM reasoning about plays, language grounding, open-set discovery of activities, transfer across leagues.

## 2. The most serious objection to reconsider

The headline "aligned Qwen 87.99 vs NETS 76.51" is effectively a result of one partition: the two Testing games.

- **Validation contradicts it.** The Validation games hold more than twice as many handoffs as Testing (49 vs 23). There, aligned Qwen, NETS and the unaligned bypass are tied: 80.16, 80.19 and 79.91.
- **Per game, the picture is mixed:**

  | Game | Partition | Handoffs | Aligned Qwen | NETS | Difference |
  |---|---|---:|---:|---:|---:|
  | 179612 | Validation | 27 | 82.7 | 88.0 | −5.3 |
  | 184439 | Validation | 22 | 78.2 | 71.5 | +6.7 |
  | 188630 | Testing | 15 | 84.4 | 72.0 | +12.4 |
  | 191313 | Testing | 8 | 93.5 | 84.6 | +8.9 |

  Aligned Qwen loses on the game with the most handoffs. In game 191313 a single handoff moves that game's balanced accuracy by about 6 points.
- **We already have a noise estimate, and it is as large as the headline gap.** The 3000-question and 5400-question alignment runs should be nearly interchangeable. They differ by 5.5 points on Testing (87.99 vs 82.52) and by about 0.1 on Validation. That gap is the same size as aligned vs unaligned Qwen on Testing (5.1).
- **The seed standard deviations understate the uncertainty.** They exclude variation across games and across alignment runs; there was only one alignment/projector seed.

**Two compounding problems:**
- **Hidden labels at low budgets.** All 184 Validation labels choose the stopping epoch at every budget. At the 28-label point that means 212 labels in total.
- **A simple baseline does better at low budgets.** The hand-crafted geometry logistic baseline uses no Validation-based selection, yet scores above every neural pipeline on Validation:

  | Training labels | Geometry | Aligned Qwen |
  |---:|---:|---:|
  | 58 | 68.51 | 64.24 |
  | 140 | 72.83 | 70.86 |
  | 281 | 77.50 | 75.09 |

  The label-efficiency claim is currently made against NETS-style learning, not against the strongest cheap baseline. This mirrors NETS, whose own rules were hard to beat (Table 5).
- **The low-budget gains partly come from where the classifier draws its decision line.** At 28 labels on Testing, aligned Qwen's balanced accuracy (61.13) comes with ordinary accuracy of 59.18, pick F1 of 70.47 and the lowest macro F1 of all five conditions (49.71).

**Validity of the task itself:**
- The labels are model-generated provider events (picks include pick-and-pop). The clips are centred on the provider's event time.
- A handoff means a change of ball possession, but the ball positions are extrapolated: ball-detection flags were false throughout.
- So the task is "recover the provider's pick/handoff decision near its own event timestamp." It is not action recognition, and certainly not discovery.

**Second objection: "language alignment" may be the wrong name for the effect.** The robust part (aligned > unaligned, through Qwen only) is equally consistent with alignment simply producing inputs that suit Qwen's input distribution. We measured projected embedding norms of about 10.5 against about 0.94 for Qwen's vocabulary embeddings. Nothing so far separates semantic content from this kind of input conditioning.

## 3. Candidate directions, ranked

### A. Content or conditioning? *(most distinctive; directly challenges SensorLLM's reading of its Table 3)*
- **Question:** does the alignment benefit require the right pairing between each trajectory and its text?
- **Minimal falsifiable test:** two cheap new starting points, each followed by 100% and 25% labels × 3 seeds = 6 fits per arm, scored on all four non-training games.
  1. A fresh MLP rescaled, without any text, so its outputs match the aligned MLP's mean, norm and covariance on Training histories.
  2. An MLP aligned on answers shuffled within each question family: same text, same exposure, wrong pairing.
     - Ideally the shuffle covers the whole lineage (individual stages plus the group B stage). Starting the shuffle from the V2 checkpoint would leak the real individual alignment.
- **Reading the outcome:**
  - **Semantic content matters if** aligned clearly beats both new arms in at least 3 of 4 games.
  - **Conditioning explains it if** the moment-matched or shuffled arm comes within about 1 handoff-equivalent of aligned. The honest conclusion is then "the benefit is explained by Qwen-compatible initialisation; semantic grounding is not supported." That is a publishable critique of the SensorLLM interpretation.
- **Cost:**
  - Arm 1 costs no alignment compute.
  - Arm 2 costs one alignment run of about 2.4 h for the B stage (estimate), plus the V2 lineage if it is shuffled too; check the saved runtimes.
  - About 12 Qwen fits.
  - No annotation.

### B. Selection-free, four-game replication *(highest value for credibility; feasible now)*
- **Question:** do the rankings survive without Validation-based early stopping, with all four non-training games treated as equally held out?
- **Test:**
  - Fix the training length in advance (e.g. final epoch of a prespecified schedule; never pick it from Validation results).
  - Conditions: aligned Qwen, unaligned Qwen, unaligned bypass and NETS, plus the geometry baseline.
  - At 25% and 100% labels × 3 seeds: about 24 fits, roughly 3–5 h based on the component study's 5.16 h for 45 fits.
  - Report per-game results, ROC-AUC from logits, and the 3000 vs 5400 gap as the noise floor.
- **Honest conclusion if null:** "The advantage over NETS depends on Validation-label early stopping and is not robust across games." It also removes the hidden 184-label cost from the label-efficiency claim.
- **One caveat to verify:** the epoch-277 encoder was chosen by Validation forecasting loss. That is minor, but disclose it.

### C. Is language needed to deliver this supervision? *(distinctive, cheap; second priority)*
- **Question:** if the same coordinate-derived facts are given as plain prediction targets on the encoder/MLP, with no LLM, do we get the same gain?
- **Test:** pretrain with one categorical head per question family, then fine-tune jointly through the bypass and NETS heads, under protocol B.
- **Interpretation:** the aligned bypass already suggests "no." A confirmed "no" would sharpen the main finding: the gain lives in the frozen-LLM pathway, not in the information content.
- **Cost:** about 1–2 h, no Qwen forward passes during pretraining.

### D. Label-validity audit *(construct validity; annotation cost, little compute)*
- **Test:**
  - Blinded tracking-replay review, using the existing viewer, of all 72 Validation+Testing handoffs plus 72 class-stratified picks drawn without looking at predictions.
  - Ideally a second annotator.
  - Report agreement with the provider labels and rescore on the agreed subset.
- **Value if negative:** if more than a few handoffs are ambiguous, differences of about 2 points are below label noise. That reframes every result.
- **Cost:** a few person-hours.
- **Limit:** tracking only, with extrapolated ball positions. This is not expert video adjudication.

### E. Leave-games-out cross-validation, or a 3-class detection version *(gold standard / NETS-like; out of the bounded scope)*
- Proper cross-validation means re-running forecasting pretraining, alignment and classification for each fold. Rough estimate: multiple days of GPU time, over the 12-hour cap.
- Adding "other" windows moves the task toward replicating NETS and brings back label-definition problems: no provider event does not mean no action.
- Pursue only if the thesis timeline allows, or if external games arrive. Those games would serve as a locked confirmation of frozen models.

## 4. Recommended bounded path and when to stop

0. **Analysis only, no GPU:**
   - Tables for the four games with per-game uncertainty.
   - ROC-AUC from saved logits.
   - The 3000 vs 5400 gap as the noise floor.
   - Geometry at all budgets in the main matched table (tiny CPU fits; disclose the extra Testing use).
   - Write the decision rules down before running B:
     - A claim against NETS needs wins in at least 3 of 4 games under B and must not rely on Validation stopping.
     - A claim about alignment needs aligned > unaligned in at least 3 of 4 games under B.
1. **Run B** (≤12 h).
2. **Run A** (≤12 h) only if aligned > unaligned Qwen survives B. Do arm 1 first; do arm 2 if time allows. Add C only if A is ambiguous.
3. **Stop** after step 2 whatever the outcome:
   - No new readouts, more question–answer scaling, other LLM sizes or architecture sweeps.
   - D can run alongside if an annotator is available.
   - If B turns the comparison with NETS into a tie, write a mixed or negative pipeline study. Its contributions would be the 2×2 interaction, the gap between alignment quality and downstream usefulness, the selection-label accounting, and the advantage of the geometry baseline.

None of these steps promises significance or acceptance. With four games, report each game's result and the direction of the differences, not p-values.
