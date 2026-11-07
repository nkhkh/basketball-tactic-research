# Completing the research: decision-based plan

**Scope clarification, 1 November:** the agreed primary claim is a matched pipeline/label-efficiency comparison against NETS-style learning. The next planned scaling step is full Training-QA alignment and the same downstream joint budget study; see `FULL_QA_ALIGNMENT_TOMORROW_PLAN.md`. A no-alignment control strengthens an isolated causal attribution but is not a mandatory prerequisite for every pipeline-comparison claim. The earlier section2 below is retained as a proposed optional causal extension, not an automatic next-run requirement.

Prepared 1 November. This document is a plan; it launches no additional training, downloads, labeling or publication actions. The authorized three-Ball joint study continues independently.

## 1. Finish the current matched joint comparison

Complete the 15 new three-Ball joint fits, then automatically evaluate their Validation-selected checkpoints on the existing Testing set and run the saved-only audit. Combine them with the 30 immutable NETS-style/single-output joint references. Keep the earlier frozen-feature experiment in a separate section.

Report all five Training-label budgets and all three seeds. Include balanced accuracy (the unchanged primary metric), both class recalls, precisions and F1 scores, macro F1, ordinary accuracy, per-game results, confusion matrices and paired scene differences. The full 184 Validation labels are additional annotation cost at every budget; Training percentages do not describe total labeling cost.

Decision: establish whether the three-output pipeline has a repeatable benefit under matched joint adaptation. Mixed or negative results must remain in the report. A balanced-accuracy improvement accompanied by lower F1 supports a class-recall trade-off, not universal classification superiority.

## 2. Run the essential no-alignment control

The same encoder, Qwen, three-output readout, classifier, input windows, Training subsets, seeds, optimization and selection policy should be used, with the movement-to-language MLP starting without movement-QA alignment. Keep Qwen frozen and permit the same supervised encoder/MLP/head adaptation. Document and control initialization; never use full-label adapted starts at low-label points.

For the claim of an alignment-driven label-efficiency curve, the full five-budget, three-seed control matrix is the cleanest extension: 15 fits. Preserve the fixed alignment/trajectory pretraining budgets and disclose their costs and Qwen pretraining. This is proposed, not launched or queued by this plan.

Decision: if aligned and unaligned language pathways perform similarly, do not attribute gains to language alignment. The existing old-single versus new-three-output comparison tests readout choice; both models are already language-aligned.

Additional larger models, thinking mode, extra QA scaling and unrelated representation sweeps are outside this minimum completion plan. Revisit them only to answer a specific unresolved result, as separate studies.

## 3. Freeze the method and obtain credible final confirmation

Current Testing data have repeatedly informed diagnostics and representation choices. Keep them explicitly development-informed. After selecting the final method using the development protocol, preselect additional whole games for a final confirmation set, if available, and lock the protocol before evaluating model outputs. Include enough examples of both classes, particularly handoffs; the current set contains only 23 handoffs across two games. Do not select games based on favorable model results or retune on final confirmation scores.

Audit label quality with a blinded, class-stratified sample drawn from correct and incorrect predictions, using source video or qualified review when available. Provider labels and inferred ball coordinates are not expert-adjudicated mechanics. Review does not automatically authorize changing labels or dropping difficult scenes; any revised dataset requires a separate version and explicit protocol.

If fresh games cannot be obtained, a development study can still be reported honestly, but claims of robust generalization should remain correspondingly limited. Three optimizer/subset seeds are not three independent data sets. Quantify game-level variation and avoid unsupported significance claims from two games.

## 4. Final analysis and paper

Write the data, methods, related work and experimental protocol now; those do not depend on a favorable result. Once experiments close, complete the results and discussion from the frozen tables.

The central comparison is a paired, within-dataset test of language-aligned trajectory representations against a NETS-style baseline under limited Training activity labels. Published NETS scores come from different data, three classes and a trajectory/weak-label/manual-label training sequence; our current pipeline does not reproduce that complete published protocol.

Include one main label-efficiency figure, full per-class tables, matched readout/no-alignment ablations, per-game uncertainty, selection rules, pretraining and annotation budgets, computational cost, data-quality limits and reproducibility artifacts. Treat alignment-derived explanations or LLM reasoning as separate claims requiring their own evidence.

Decision: write the strongest claim actually supported. If gains are concentrated in recall/balanced accuracy, state that. If alignment provides no measurable benefit beyond the same unaligned pathway, revise the causal claim. Do not promote the highest Testing seed as the final result.

## Current execution boundary

Only the previously authorized 15-fit three-Ball joint study and its automatic Testing/audit are running. No no-alignment control, new game download, annotation change, paper submission, checkpoint promotion or GitHub push is launched by this plan.
