# Full-QA alignment plan for Monday, 2 November 2026

Prepared 1 November, Asia/Beirut. **Planning only: no new alignment or classification run is launched or scheduled by this document.** The currently authorized three-Ball joint study continues, including its automatic Testing and audit. Full alignment must not compete with an active GPU trainer.

## Purpose and paper comparison

The primary research question is whether our language-augmented trajectory pipeline achieves comparable or better balanced activity recognition with fewer activity-labeled Training examples than our NETS-style baseline.

The next scaling condition uses the entire eligible temporal/team movement-QA Training export. Compare its downstream classification with:

1. Existing joint NETS-style results: encoder + classifier learn.
2. The small-QA three-Ball joint study now running: encoder + MLP + classifier learn, Qwen frozen.
3. The new full-QA three-Ball joint study, using the identical labeled subsets, trainability and selection policy.

The previous single-output joint model is a supporting readout reference. The completed frozen-feature/head-only results remain a separate experiment. Full-QA alignment is useful to this question only if downstream activity classification improves; lower QA loss alone is not the final finding.

This study evaluates the complete pipeline and its alignment-data scaling. An unaligned-Qwen control would strengthen an isolated causal claim about alignment, but it is not an automatic extra experiment or a prerequisite for stating a carefully scoped within-dataset pipeline comparison.

## Tomorrow's sequence

1. Check the current joint job. If still active, let it finish; do not duplicate it, restart completed fits or launch a second GPU trainer. If it stopped, verify locks/checkpoints and recover it first.
2. Review its completed automatic Testing comparison once available, retaining all budgets/seeds and class trade-offs. Record conclusions before the full-QA run; do not tune against disclosed Testing predictions.
3. Audit the full QA files, reservations and feature-cache references. Implement a separate full-inventory driver/config with deterministic mixed-group scheduling and recovery, preserving all completed drivers, data, checkpoints and results.
4. Benchmark representative full-inventory batches with no optimizer steps, confirm input/target masking and gradient flow, and record realistic memory/runtime. Lock the final execution protocol before any new optimizer update. The default below is four full passes; any runtime-driven change must be explicit before launch.
5. On the user's next-session instruction to execute the plan, launch the full alignment. No automatic start or calendar reminder is created today.
6. After alignment, run the matched classification follow-up from its fixed alignment-only checkpoint and report it beside NETS and the small-QA condition.

## Data: full Training means Training only

Directory: `outputs/alignment/alignment-v2-temporal-team-descriptions-2026-10-29/`.

| Partition | QA pairs | Unique trajectory histories | G1 | G2 | G3 |
|---|---:|---:|---:|---:|---:|
| Training | 80,690 | 5,437 | 32,127 | 32,072 | 16,491 |
| Validation | 27,130 | 1,831 | 10,818 | 10,790 | 5,522 |

Read `full.Training.jsonl.gz` for alignment updates. Read `full.Validation.jsonl.gz` for evaluation only. Testing tracking, activity labels, possessions/event labels and diagnostic oracle cards do not enter the alignment inputs or target-generation selection.

Reuse the exported wording and observed-only features. Verify dataset/cache/source hashes, QA IDs, history/group references, all reservations and no missing features before execution. The export already excludes the 108 original reader histories and the additional 378 controlled-reader histories (5,610 additional QA excluded). Do not silently restore these examples.

The earlier budget had 3,000 Training QA, one history per question. Full QA contain several questions per history. Report both QA and history counts; 80,690 QA are not 80,690 independent plays. This plan scales the prepared temporal/team dataset, not every historical individual-QA artifact from every version.

## Alignment initialization and fixed model

Use the successful **B recipe: warm V2, temporal/team QA only, no individual-QA replay**. For a clean comparison with the small-QA B condition, reset the group-alignment stage to B's same pre-group V2 alignment-only start, then train the full inventory.

- Frozen trajectory encoder277: `outputs/checkpoints/encoders/movement-epoch-277-v1/encoder.pt`, SHA256 `134329d275eec9ff872a0a9b648f64c410d543087f3348e7da3aebcf522b784a`.
- Warm MLP: `outputs/checkpoints/alignment/alignment-v2-cumulative-qwen1.7b-nonthinking-2026-10-28/stage5/epoch4.pt`, SHA256 `eb4af8781f5071e19986d848e2940b9ab54c2f5844f9b151563e1a4bfe3c7e2c`.
- **MLP96→512→2048 is the only alignment-trainable component.** Its earlier individual alignment remains inherited in the warm start. The full group stage is not initialized from the already group-trained B checkpoint, a classifier checkpoint, or any activity-adapted encoder/MLP.
- Qwen3-1.7B stays frozen, non-thinking, float32/eager, pinned revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- Same 17 observed timestamps, three overlapping H10 windows, nine contextual group vectors. Team sums /5, Ball unchanged. Same prompt and answer wording; no new wording search, precision/model change or thinking mode.
- Alignment retains all nine input vectors and supervised description answers. The three-Ball **output readout is a downstream classification choice**; it does not replace the alignment inputs with three vectors.

## Proposed full-alignment schedule

Default: **four full passes**, fixed final-pass checkpoint for the primary classification follow-up, matching B's four-pass stopping convention. Save pass1/2/3/4 checkpoints for documented learning curves and recovery; do not choose a checkpoint by Testing performance or silently substitute an intermediate checkpoint as the primary result.

Use all eligible Training questions once per pass. Preserve temporal supervision throughout: every update should mix G1/G2/G3 from the start. The full counts are unequal, so the old literal two-per-group batch sampler cannot simply be reused.

Proposed deterministic scheduler: distribute shuffled QA without replacement across nominal six-question updates, with at least one item from each group in each update. Spread G3 throughout the entire pass. Merge the final remainder of two questions into the preceding six-question update, producing one eight-question final batch; no QA is dropped or duplicated. This yields **13,448 updates per pass, 53,792 for four passes**, and **322,760 QA exposures**. Test these invariants before execution.

For each update, compute each example's answer-plus-EOS token-mean cross entropy, average within each represented group, and average the three group losses with equal weight. This preserves the earlier B recipe's equal G1/G2/G3 objective despite unequal full-inventory counts. Mask every input/prefix token. Use microbatch1 and appropriate group-specific accumulation coefficients; check equivalence to the intended weighted batch objective. The eight-question final batch still includes all three groups.

Start with B's AdamW learning rate5e-5, weight decay0.01 and gradient clip1; no unplanned scheduler. Seed42, deterministic stored orders and initialization. Input shapes/wording/scaling remain fixed. The expanded inventory and within-group distribution differ from the budgeted set; this is a full-data/full-compute scaling condition, not an isolated QA-count causal test.

## Preflight, runtime and recovery

Verify all18 QA families, longest representative targets, all nine vector-gradient paths, MLP gradients, prefix/EOS masking, finite loss/parameters and unchanged frozen models. Validate scheduler full coverage, no duplicates, group mixing and group-loss weighting. Check fixed-cache feature parity and memory with actual full-inventory sequence lengths. Do not select thresholds/prompts using Testing. Where a batched full-inventory assembler is implemented, benchmark microbatch2/3/6 against microbatch1 while keeping the same effective update and group-weighted loss. Use a larger microbatch only if padding/masking, outputs and gradients pass parity checks and memory is stable; record the choice before the execution lock. The timing below is the conservative earlier microbatch1 reference, not a claim that batching cannot improve throughput.

The earlier saved median forward/backward time was approximately0.469seconds per new QA. At that rate, four full passes need **about42hours for Training alone**, plus full-Validation teacher-forced evaluation, final bounded generation, checkpoint IO and the later classification study. One full pass is about10.5Training hours. These are planning estimates, not measured guarantees for the expanded run; tomorrow's preflight must update them. Starting tomorrow does not imply completing all four passes tomorrow.

Save recovery every25updates and at pass boundaries: MLP, AdamW, exact QA order/position, loss weights, CPU+MPS RNG and source locks. Handle interruption by discarding partial accumulation and resuming from the last complete boundary. Preserve initial/source weights and all earlier results. Use a process lock, detached durable console logging and a single GPU trainer. No duplicate job or silent fresh restart.

## Alignment evaluation

- Teacher-forced loss before training and after each full pass, reported by G1/G2/G3 on all27,130Validation QA. No Validation optimizer updates.
- Final greedy descriptions on the existing fixed750Validation QA (250per group), using the same maximum256tokens and saved semantic/format scoring. Full-inventory greedy generation is not required to answer the classification research question and has substantial extra runtime.
- Save raw outputs and distinguish QA quality from activity classification. The fixed pass4 alignment checkpoint is the primary downstream source; intermediate checkpoints are diagnostic only unless a separately declared follow-up evaluates them.

## Matched classification after full alignment

Prepare **15 new independent joint fits**, five Training-label budgets×seeds42/7/123. Each starts original encoder277 plus the new fixed full-alignment MLP, and a fresh6144→2classifier. Fine-tune encoder/MLP/head; freeze Qwen. Reset per fit, never carry a label-adapted checkpoint to another budget or seed.

Reuse exact28/58/140/281/565nested Training indices;565Training scenes/6games,184Validation/2games,178Testing/2games, same observed inputs and three ordered finalQwenBall outputs. Inherit the locked current joint optimization/normalization/class-weight/early-stopping/tie policy. Selected-subset-only initial feature statistics and class weights; full184Validation labels select checkpoints at every budget and their annotation cost is disclosed.

Lock all15Validation-selected checkpoints before any new Testing inference. Testing is the same already-disclosed development set, with no threshold fitting or checkpoint selection. Reuse the completed NETS reference and small-QA three-Ball results unchanged; do not spend time rerunning identical reference fits. Never confuse frozen-feature baselines with these joint baselines.

The final table/figure should show NETS-style joint, small-QA three-Ball joint and full-QA three-Ball joint for each label budget, averaged across paired seeds with sampleSD. Report both class recall/precision/F1, macroF1, ordinary accuracy, confusion matrices and per-game behavior alongside primary balanced accuracy. Include paired scene corrections/regressions and an independent saved-only audit.

## Findings this can support

A favorable result supports a within-dataset pipeline/label-efficiency finding and an observed benefit of full QA scaling. Higher balanced accuracy with lower F1 is reported as an error trade-off. Full QA does not guarantee an improvement, and gains cannot be attributed to model size because the LLM remains1.7B. Existing Validation/Testing have informed development; this is not untouched final confirmation or an exact reproduction of the published NETS weak/manual-label sequence.

No model promotion, new download, new no-alignment control, extra model size, label changes, publication submission or GitHub push is included in tomorrow's alignment plan.
