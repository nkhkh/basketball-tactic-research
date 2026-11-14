# Claude Opus 5.5 follow-up: archival draft

This independent response is preserved verbatim. Use the parent synthesis for the final recommendation. In particular, the statement below that all four conditions tie on Validation overstates the table: aligned Qwen and NETS are numerically close, while the other component cells differ. No equivalence test was performed. Runtime estimates below are unverified extrapolations.

+I've finished the review. The parent's confound is real, but a key fact is missing from it: the NETS-style baseline that already exists keeps the team/Ball roles separate. That changes what a new control can add, so I've revised the ranking below. I made no edits and launched nothing.

## Checked in code

- **The confound exists, and the parent was right to say role information isn't erased.** `src/models/activity_component_ablation.py:9` computes `cat(mean(projected[:, :3]), mean(projected[:, :6]), mean(projected[:, :9]))`.
  - A linear head can still recover each window's sum by subtracting one prefix mean from the next. So the order of the three windows is kept.
  - What collapses, for a linear head, is which vector is Offense, Defense or Ball inside a window. The head only sees the sum of their projected vectors.
  - Some role information can still come through. Teams are scaled by /5 and Ball is not (`temporal_team_language.py:13-17`), and the shared 96→512→2048 MLP is nonlinear, so a sum of three 2048-wide vectors is not obviously lossy. The claim to make is "reduced linear accessibility", not lost information.
  - The parent is also right that the same 6144 width and gradients reaching all nine vectors do not mean the same ability to tell roles apart.
- **The Qwen path reads three positions, not nine.** `activity_three_ball.py` keeps only the final hidden states at the three Ball positions (2, 5, 8). It does keep separate named slots and causal order, so the comparison is the asymmetry the parent described.
- **The NETS-style baseline already keeps roles and order.** `activity_label_budget.py:7-10` flattens the nine scaled 96-wide vectors (Offense, Defense, Ball for each window, in order) into 864 values. That goes into an 864→512→ReLU→2 head with a trainable encoder.
  - So a compact non-language model that keeps team/Ball roles and temporal order is already in the table.
  - At 565 scenes on Validation it ties aligned Qwen (balanced accuracy 80.19 vs 80.16) and the role-collapsing unaligned bypass (79.91).
  - On the already-inspected Testing games it scores 76.51, against 87.99 for aligned Qwen (`QWEN_ALIGNMENT_COMPONENT_RESULTS.md`).

## Where I agree, and my remaining objection

**I agree with the parent that:**
- The question should be "beyond preserving structure", not "language semantics".
- New fits must not be read as fresh Test evidence.
- Shuffled group QA would only test the incremental group stage, because the inherited individual alignment stays in place.
- The 5400 vs 3000 runs are different treatments, not a noise estimate.

**My objection:** the proposed baseline is not new as a "role-preserving compact non-language model". NETS-style already fills that role, and it already ties aligned Qwen on Validation. The only thing a new cell can separate is the bundle that distinguishes NETS from the bypass cells: the aligned 96→2048 projector initialisation and the wide linear head, under a readout that keeps roles.

That makes it a repair of my own ablation's readout, not a new scientific question. Two problems with the parent's suggested "small shared projection → 6144":
- It adds a new fresh trainable layer and design choices that would need justifying.
- A simpler prespecified version exists: the aligned MLP applied per vector (unchanged), then the ordered 9×2048 = 18432 values, then a linear 2-way head.
  - It adds no hidden layer.
  - Head parameters go from about 12k to about 37k, which is small next to the encoder (173k) and MLP (1.1M) but should be disclosed.
  - Use the same L2, learning rates, selection rule and patience as before.

## Recommended order (smallest useful set)

1. **Analysis of saved results (no new compute; do this first).** Per-game, per-class (handoff recall is where aligned Qwen gains), paired per-seed differences against NETS and each ablation, plus the cost of the 184 Validation labels and the auxiliary QA/LLM compute. State explicitly that the four conditions tie on Validation at 565 scenes while differing by 11.5 points on Testing. That is heterogeneity between the Validation and Testing games, not proof of overfitting.
2. **One structured control: aligned projector + ordered 18432 concatenation, no Qwen.** Budgets 140 and 565 × seeds 42/7/123 = 6 fits, with the same splits and locked selection.
   - The unaligned version (6 more fits) is optional. Its value is low, because NETS already covers "role-preserving, no alignment", even though it uses a different head.
   - **How to read the result:**
     - If it roughly matches aligned Qwen: the Qwen pathway's benefit isn't shown beyond keeping roles and order with the aligned projector.
     - If it roughly matches aligned bypass and stays below Qwen: the role-collapsing readout doesn't explain the bypass deficit. That is consistent with the frozen-LLM pathway contributing something, but not semantics.
     - A small difference, or none, is not equivalence unless a margin is fixed in advance. With 23 Testing handoffs, one handoff moves balanced accuracy by 2.17 points.
3. **Shuffled group QA from the same pre-group V2 warm start (third, optional).** It needs a new 3000-QA alignment run plus Qwen joint fits, and still only tests the group stage.
4. **Local relational QA:** a new dataset design, out of scope for a course.
5. **Reliability-only checks:** good for the write-up. Within-team permutation should leave predictions unchanged by construction. A lateral reflection check only makes sense under the documented canonicalisation. Temporal scrambling measures sensitivity to out-of-distribution input and is not a counterfactual with a known correct answer.

**What adds most for a course beyond NETS/SensorLLM?** The completed component study plus item 1 already answers the course-level question. That question is whether an aligned frozen-LLM pathway beats a matched NETS-style pipeline and specified ablations under a label budget, with the limits disclosed. Item 2 is the one cheap addition, because it closes a known flaw in my own ablation. Item 3 is the only one that touches the alignment claim itself, but its scope is narrow and it costs more.

## Compute (rough, not a guarantee)

The component study's 45 fits took 5.16 h, about 7 minutes per fit, and the no-Qwen fits are cheaper than the Qwen ones. Six no-Qwen fits are plausibly under an hour on the M4 Pro.

For shuffled QA, the estimate is 3000 QA × 4 epochs × the earlier measured 0.469 s per QA, about 1.6 h of alignment before evaluation, plus 6 Qwen joint fits. That totals roughly 2.5–4 h. It should be benchmarked before launch, as with the earlier runs.
