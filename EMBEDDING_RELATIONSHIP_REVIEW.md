# Frozen embedding review — 1 November

**Classification follow-up completed:** see `THREE_BALL_CLASSIFICATION_COMPARISON.md`. The user subsequently authorized classifier training; 54 fits and Testing evaluations are complete. The no-activity-training statements below describe the earlier embedding-review stage.

This review measures whether existing embeddings allow simple readouts to recover coordinate-derived ball/player relationships. All original research-model weights remain fixed. **These are not new pick/handoff classification accuracies.**

## Main findings

Team pooling is **not supported as the main point of failure** by these recovery probes. The pooled representations perform better than flattened individual contexts on the measured invariant scene targets. Precise local geometry is weakly recoverable even before Qwen, and is less recoverable from the single final Qwen readout than from the nine projected inputs. A coarse nearest-attacker-change cue often survives. The token-readout comparison below checks whether keeping more Qwen positions helps; none has been promoted or used to train a new activity model.

## What was run

- Original trajectory encoder277 + alignment-only B projector, plus all six selected 100%-label models: NETS and ours, seeds 42/7/123.
- 565 Training scenes from 6 games;184 Validation scenes from 2 different games. Testing was not loaded by these diagnostics.
- 31 stage/control representations, then 28 Qwen readouts across the 4 language checkpoints.
- Targets calculated only from the 17 actual input timestamps: sorted nearest-two/other-three attacker distances to the ball at each window's endpoints; nearest defender distances; separation of the two attackers nearest the ball; team-centroid distances; within-window nearest-distance changes; five nearest-attacker continuity indicators. No new activity labels supplied to the probes.
- Linear and nonlinearRBF kernel ridge readouts. Six leave-one-Training-game-out folds choose regularization per target family; all normalization and kernel bandwidth are fitted inside each fold. Refit on565 Training, measure184 Validation. Alpha grid 1e-6…0.1, no Validation-based hyperparameter selection.
- A deterministic Training-target permutation control, plus explicit-target positive control. Positive-control linear distance R² rounds to 1.000 and cueAUC to 1.000. All saved probe metrics independently replayed; three targeted tests passed.

Upstream activity-adapted checkpoints already used all 565 Training activity labels: the six game folds hold out scenes only from the diagnostic readout fit, not from upstream encoder learning. The 184 Validation scenes were also previously used to select those upstream checkpoints, so this is reused development analysis, not a fresh generalization guarantee.

An important probe limitation: the raw-coordinate inputs contain enough information to calculate the targets exactly, yet the chosen linear/RBF readouts recover their sorted nearest-distance targets poorly (R² about -0.003/-0.006). Thus **poor probe recovery is not proof of missing information**. Comparisons below concern ease of recovery by these readouts. The explicit-target positive control checks numerical fitting, not whether the probe can calculate Euclidean distances and sorting from arbitrary coordinates.

The earlier fixed-strength exploratory run is preserved under `diagnostics/embedding_retention`. It showed excessive shrinkage/strength sensitivity, motivating the Training-game-CV follow-up. The follow-up is **not blind to those earlier Validation results**; it remains exploratory development analysis.

## How to read the scores

**Distance R²** measures how much endpoint-distance variation the probe predicts on Validation:1 is perfect;0 matches a Validation-mean baseline; negative is worse. It is not an accuracy percentage. The local-distance group includes both nearest and second-nearest attacker, all three windows and both endpoints (12 targets).

**Nearest-attacker change AUC** measures whether the probe ranks scenes with any nearest-attacker change above scenes without one:0.5 is chance ranking;1 is perfect. Training has177/565change scenes; Validation63/184. This is not a verified ball-possession transfer or handoff target. Ordinary passes also change nearest identity.

Linear results are the declared main readable view; RBF results and null controls are retained in the CSV and JSON rather than selecting whichever kernel looks best.

## Stage comparison: original and three language seeds

| Model | Stage | Near-ball distance R² | Centroid distance R² | Nearest-attacker change AUC |
|---|---|---:|---:|---:|
|original_alignment|context_before_pool|0.062|0.474|0.721|
|original_alignment|team_ball_pool|0.146|0.649|0.826|
|original_alignment|projected_9tokens|0.152|0.696|0.875|
|original_alignment|Qwen_last_input|0.072|0.499|0.797|
|ours_seed42|context_before_pool|0.055|0.487|0.734|
|ours_seed42|team_ball_pool|0.132|0.664|0.883|
|ours_seed42|projected_9tokens|0.138|0.666|0.853|
|ours_seed42|Qwen_last_input|0.045|0.509|0.866|
|ours_seed7|context_before_pool|0.063|0.471|0.726|
|ours_seed7|team_ball_pool|0.141|0.649|0.839|
|ours_seed7|projected_9tokens|0.146|0.701|0.886|
|ours_seed7|Qwen_last_input|0.119|0.576|0.827|
|ours_seed123|context_before_pool|0.061|0.475|0.723|
|ours_seed123|team_ball_pool|0.144|0.644|0.880|
|ours_seed123|projected_9tokens|0.149|0.660|0.872|
|ours_seed123|Qwen_last_input|0.077|0.542|0.793|

![Frozen stage recovery](outputs/classification/activity-nets-language-label-budget-2026-11-01/diagnostics/embedding_retention_stages.png)

The projection MLP does not cause an obvious collapse: local-distance recovery remains close to the pooled input. After Qwen, precise-distance recovery drops across all four language checkpoints in both linear and RBF probes. However, the coarse change cue does not decline uniformly: seed 42 retains strong cue ranking, and a nonlinear readout can recover more of it in the original alignment. A lower recovery score is a limitation of this family of probes, not a proof that information is absent.

## NETS pooled endpoint

| Model | Stage | Near-ball distance R² | Centroid distance R² | Nearest-attacker change AUC |
|---|---|---:|---:|---:|
|nets_seed42|team_ball_pool|0.142|0.647|0.849|
|nets_seed7|team_ball_pool|0.138|0.654|0.838|
|nets_seed123|team_ball_pool|0.144|0.641|0.846|

NETS and ours have broadly similar pooled geometric recovery. This is not an isolated language-alignment benefit: our selected encoder has also undergone supervised activity adaptation, and NETS uses a different downstream classifier. No random-unaligned-Qwen control has been run here.

## Qwen token positions and layers

| Model | Stage | Near-ball distance R² | Centroid distance R² | Nearest-attacker change AUC |
|---|---|---:|---:|---:|
|original_alignment|last_input_replay|0.072|0.499|0.797|
|original_alignment|nine_vector_hidden_concat|0.119|0.625|0.845|
|original_alignment|three_ball_hidden_concat|0.126|0.595|0.845|
|original_alignment|last_ball_hidden|0.090|0.460|0.794|
|original_alignment|mean_nine_vector_hidden|0.093|0.580|0.834|
|original_alignment|layer14_last_input|0.109|0.584|0.832|
|original_alignment|layer21_last_input|0.089|0.538|0.803|
|ours_seed42|last_input_replay|0.045|0.509|0.866|
|ours_seed42|nine_vector_hidden_concat|0.106|0.624|0.861|
|ours_seed42|three_ball_hidden_concat|0.117|0.560|0.850|
|ours_seed42|last_ball_hidden|0.076|0.436|0.799|
|ours_seed42|mean_nine_vector_hidden|0.059|0.605|0.862|
|ours_seed42|layer14_last_input|0.116|0.644|0.834|
|ours_seed42|layer21_last_input|0.076|0.580|0.880|
|ours_seed7|last_input_replay|0.119|0.576|0.827|
|ours_seed7|nine_vector_hidden_concat|0.119|0.630|0.855|
|ours_seed7|three_ball_hidden_concat|0.124|0.587|0.843|
|ours_seed7|last_ball_hidden|0.081|0.439|0.806|
|ours_seed7|mean_nine_vector_hidden|0.095|0.565|0.857|
|ours_seed7|layer14_last_input|0.105|0.623|0.826|
|ours_seed7|layer21_last_input|0.119|0.573|0.836|
|ours_seed123|last_input_replay|0.077|0.542|0.793|
|ours_seed123|nine_vector_hidden_concat|0.135|0.649|0.863|
|ours_seed123|three_ball_hidden_concat|0.123|0.599|0.854|
|ours_seed123|last_ball_hidden|0.063|0.506|0.793|
|ours_seed123|mean_nine_vector_hidden|0.105|0.595|0.848|
|ours_seed123|layer14_last_input|0.095|0.618|0.855|
|ours_seed123|layer21_last_input|0.084|0.581|0.826|

![Qwen readout recovery](outputs/classification/activity-nets-language-label-budget-2026-11-01/diagnostics/embedding_token_readouts.png)

The three-Ball concatenation improves the measured nearest-two-distance R² over the current last-input embedding in all four language checkpoints (including the alignment-only start). Nine-vector concatenation also improves three seeds substantially or approximately ties seed7. Middle-layer14 improves three of four, so it is not a universal winner. On the coarse change cue, the best readout depends on checkpoint and kernel.

The final-layer vector-position outputs are contextual Qwen states at the nine injected vectors, not raw MLP outputs. Because Qwen is causal, earlier vector positions do not see later windows. Concatenation increases width 2048 to 18432, and three Ball outputs to 6144; benefits cannot be attributed solely to a better semantic readout at equal capacity. Middle-layer readouts keep 2048 dimensions but use different transformations. These comparisons measure geometry recovery only.

## Same-width follow-up controls

All four following controls have2048features: mean of three contextual Ball outputs; a fixed seededGaussian projection of the three Ball outputs; a fixed projection of all nine Qwen outputs; and a fixed projection of all nine pre-Qwen MLP outputs. They are additional posthoc diagnostics after inspecting the token results. The matrices are never fitted and are shared across models/partitions. These controls require no new Qwen forwards.

| Model | Stage | Near-ball distance R² | Centroid distance R² | Nearest-attacker change AUC |
|---|---|---:|---:|---:|
|original_alignment|mean_three_ball_hidden_2048|0.093|0.579|0.832|
|original_alignment|random_project_three_ball_hidden_2048|0.125|0.560|0.845|
|original_alignment|random_project_nine_hidden_2048|0.097|0.575|0.834|
|original_alignment|random_project_nine_MLP_inputs_2048|0.166|0.672|0.880|
|ours_seed42|mean_three_ball_hidden_2048|0.092|0.538|0.869|
|ours_seed42|random_project_three_ball_hidden_2048|0.112|0.519|0.840|
|ours_seed42|random_project_nine_hidden_2048|0.087|0.556|0.847|
|ours_seed42|random_project_nine_MLP_inputs_2048|0.146|0.683|0.878|
|ours_seed7|mean_three_ball_hidden_2048|0.111|0.563|0.850|
|ours_seed7|random_project_three_ball_hidden_2048|0.087|0.540|0.840|
|ours_seed7|random_project_nine_hidden_2048|0.085|0.590|0.853|
|ours_seed7|random_project_nine_MLP_inputs_2048|0.154|0.681|0.892|
|ours_seed123|mean_three_ball_hidden_2048|0.088|0.578|0.843|
|ours_seed123|random_project_three_ball_hidden_2048|0.128|0.561|0.846|
|ours_seed123|random_project_nine_hidden_2048|0.112|0.569|0.848|
|ours_seed123|random_project_nine_MLP_inputs_2048|0.167|0.659|0.882|

The fixed2048-dimensional pre-Qwen projection has better nearest-distance recovery than the current2048-dimensional Qwen last-input embedding in all four checkpoints. Thus output width alone does not explain that particular gap. Three-Ball projected-to2048 improves three of four; the simple three-Ball mean improves the coarse change-cue AUC in all four under the linear probe. These are one fixed random projection each, not repeated projection seeds or equal-complexity proof.

## Practical decision

Keep the current pooling and trained MLP as the baseline. The most directly supported representation candidate is **three contextual Ball outputs concatenated in Earlier/Middle/Later order**, alongside the current last-input reference. Each Ball output already attends to its window's Offense/Defense vectors and earlier context. This preserves6144output dimensions and explicit window slots; it requires a fresh6144-to2activity head for a proper classification comparison, not a fresh alignment MLP. Nine-token concatenation preserves all groups at18432dimensions and is a second candidate; no classification winner is declared. The2048-dimensional three-Ball mean is a useful capacity control but averages the window outputs.

Do not replace a saved production/research checkpoint based on these diagnostic scores. The existing last-input embedding still preserves coarse useful cues and can outperform some alternatives on individual seeds. This review was authorized and completed; **no new activity-classification training was launched**.

## What we can and cannot conclude

The evidence does not justify rebuilding team pooling or declaring a corrupted encoder. It does justify treating the single Qwen readout as a candidate bottleneck for detailed geometry, while retaining the successfully learned collective representation. A nearest-attacker-change cue alone is insufficient to establish screen/handoff mechanics, and precise-distance recovery is not synonymous with classification quality.

Seed 123 does not show a uniform feature collapse: its pooled/projected local geometry is comparable to the other seeds. Its final cue ranking is lower than seeds 42/7 in these linear probes, but seed 7 has the best local-distance recovery while seed 42 has the strongest prior activity result. Therefore this diagnostic does not establish the cause of seed 123's Testing decline.

No architecture, input, checkpoint, activity head, label, test threshold or published result was changed. No activity-classification gain from alternative readouts is claimed. All selections here use only existing development Training/Validation; fresh confirmation and the separate no-alignment causal control remain necessary for stronger paper claims.

## Artifacts and reproducibility

`diagnostics/embedding_review_summary.csv` includes all linear/RBF results and null controls. The four subdirectories retain protocols, full results, source archives, hashes, completion and verification receipts. Large probe coefficients, predictions and extracted feature caches are under ignored `outputs/checkpoints/classification/` paths.

Reproduce using `src.evaluation.activity_embedding_retention`, then `src.evaluation.activity_embedding_retention_cv`, then `src.evaluation.activity_embedding_token_readouts` and `src.evaluation.activity_embedding_readout_width`; completed runs refuse overwrite. Re-render this report with `src.evaluation.activity_embedding_review_report`. No runtime training source or locked experiment configuration was edited.
