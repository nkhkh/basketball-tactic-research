# Matched joint fine-tuning: three Ball outputs versus NETS and previous model

User authorized joint fine-tuning on 1 November. This comparison reuses the 30 completed, locked NETS/single-output joint fits and adds 15 new three-Ball joint fits. It is separate from the earlier frozen-feature/head-only experiment.

**Trainable components:** NETS encoder+nonlinear classifier; both language pipelines encoder+alignment MLP+linear classifier. Qwen stays frozen. The new head consumes the Earlier/Middle/Later contextual Ball outputs concatenated (6,144 dimensions), while the previous language head consumes the last input hidden (2,048 dimensions). Pooling, input windows, original starts, labeled subsets, seeds and training/selection policies match. Output width/head parameter count changes and remains a stated capacity difference.

New Training/Validation fits completed: **15/15**. New Testing evaluations completed: **15/15**.

Latest saved progress: `{"status":"complete","training_fits":15,"Testing_fits":15}`.

No new three-Ball Testing result is available until all 15 Validation-selected checkpoints are locked. Previous reference Testing results were already disclosed. All Testing here is development-informed.

## Validation: mean balanced accuracy ± sample SD

| Training budget | Scenes | NETS joint | Previous single joint | Three-Ball joint |
|---|---:|---:|---:|---:|
|5%|28|60.41% ± 4.02|66.00% ± 3.31|64.10% ± 4.23|
|10%|58|62.04% ± 3.40|62.55% ± 2.56|64.24% ± 1.49|
|25%|140|66.90% ± 2.87|62.79% ± 4.86|70.86% ± 5.13|
|50%|281|74.67% ± 1.17|74.35% ± 3.59|75.09% ± 1.35|
|100%|565|80.19% ± 1.58|79.05% ± 2.25|80.16% ± 1.41|

## Testing: mean balanced accuracy ± sample SD

| Training budget | Scenes | NETS joint | Previous single joint | Three-Ball joint |
|---|---:|---:|---:|---:|
|5%|28|55.19% ± 5.67|61.23% ± 1.38|61.13% ± 6.44|
|10%|58|55.47% ± 8.55|57.79% ± 8.98|61.55% ± 5.38|
|25%|140|64.99% ± 4.69|61.87% ± 4.92|74.63% ± 1.60|
|50%|281|78.06% ± 3.22|76.77% ± 2.36|80.18% ± 4.91|
|100%|565|76.51% ± 0.65|78.52% ± 7.00|87.99% ± 2.00|

## Data and execution

Training: 565 scenes / 6 games; Validation: 184 / 2 games; Testing: 178 / 2 games with 155 picks / 23 handoffs. Actual selected Training counts 28/58/140/281/565 with 22/46/112/224/450 picks and 6/12/28/57/115 handoffs. All methods use the exact same nested indices for each budget/seed. Full 184 Validation labels select every budget, disclosed as additional annotation cost. Each new fit resets original encoder 277 and alignment-only B MLP, never a 565-label adapted checkpoint. Seeds 42/7/123 vary subset, head initialization, shuffling and dropout; they are not independent alignment seeds or Testing games.

The inherited policy is Adam encoder/MLP LR 1e-5, head LR .001; explicit head Linear-weight L2 .01, per-component gradient clip 1, batch 8 / micro 4 subject to recorded preflight memory result, maximum 30 epochs, patience 8, meaningful BACC delta .001, exact selection ties lower weighted CE. Fit/scaling/class weights use selected Training labels only. Each fit's original selected-Training mean/population std stays fixed. Recovery every 10 updates and epoch preserves Adam/shuffle/CPU + MPS RNG/patience; partial accumulation is discarded on interruption. A process lock prevents duplicate trainers.

All 15 new Validation checkpoints must be locked before new Testing inference. Testing never fits/calibrates/selects a new model. Completion automatically triggers a separate CPU saved-prediction/checkpoint/source audit and this comparison report. Original 30 reference fits are reused unchanged and hashed before new optimizer steps.

## Reading recall, precision, F1 and balanced accuracy

For handoffs, **recall** is the fraction of real handoffs found. **Precision** is the fraction of predicted handoffs that are real handoffs. **F1** combines precision and recall: finding most handoffs does not produce high F1 if many picks are falsely called handoffs. It equals 2TP/(2TP+FP+FN).

**Balanced accuracy** averages pick recall and handoff recall, giving the two classes equal weight. **Ordinary accuracy** counts all scenes equally; this dataset contains many more picks. **MacroF1** averages the two class F1 scores; it also incorporates false-positive reliability. These metrics answer different questions and all will be reported, without choosing the favorable metric afterward.

The earlier classifier-only full-data three-Ball run averaged about 21 correct handoffs, 2 missed handoffs and 32 picks falsely called handoffs per seed. Handoff recall was about 91%, precision 40%, F1 about 55%; pick recall 79% yields balanced accuracy 85%. Those are earlier head-only results, not new joint results.

No statistical significance, fresh-final-Test confirmation, activity-label reasoning or isolated language-alignment causality is claimed. One Testing handoff changes BACC by 2.17 points. This is our NETS-style adaptation, not an exact published NETS reproduction.

Independent completion audit **PASS**. The per-class CSV includes recall/precision/F1 for both classes, balanced/ordinary accuracy, macroF1 and all paired seeds.
