# Next experiment: separate alignment pretraining and Qwen processing

Prepared 2 November for 3 November, after the expanded5400QA run finishes or is checkpointed at its deadline. **Plan only: no new training, timer, automatic follow-up or Testing is launched by this document.** A separate driver, CPU checks, real hardware preflight, source/reference lock and runtime feasibility check are required before execution. Preserve all current locked runners and weights.

## Questions

1. Does movement-QA alignment pretraining improve classification compared with the same randomly initialized connector, under matched supervised adaptation?
2. Does passing aligned trajectory vectors through frozen Qwen improve classification compared with a direct trajectory/MLP classifier?
3. Does alignment's benefit depend on using Qwen during classification?

The running5400-versus3000QA study measures scaling questions, histories and exposures together. It cannot answer these component questions. This follow-up is development-informed, designed after inspecting earlier results; it is not a preregistered fresh-Test confirmation.

## Fixed four-condition design

Use the **original3000QA B alignment**, fixed now regardless of how the5400condition finishes. This is the reference for the mechanism investigation, not a new performance-based source-selection step.

| Condition | MLP before supervised classification | Classification pathway | New fits |
|---|---|---|---:|
| Aligned + Qwen | Existing3000QA B epoch4 | Nine projected vectors → frozen Qwen → Earlier/Middle/Later Ball states →6144head | 0; reuse15complete joint fits |
| Unaligned + Qwen | Fixed fresh seed42 MLP; no movement-QA pretraining | Identical Qwen prompt/readout/head | 15 |
| Aligned, Qwen bypassed | Same3000QA B epoch4 | Nine projected vectors → fixed causal pooling →6144head | 15 |
| Unaligned, Qwen bypassed | Same fixed fresh seed42 MLP | Same fixed causal pooling →6144head | 15 |

**45 new independent fits**, plus15immutable aligned-Qwen reference fits. Reuse the15NETS-style joint fits as contextual benchmark; do not rerun them. The previous single-output model is a supporting historical comparison, not a necessary new fit. All four cells use the full5/10/25/50/100% curve × seeds42/7/123. No new QA alignment training and no new LLM download are needed.

The unaligned initial projector is shared across all budgets/seeds, matching the fact that the aligned condition has one fixed upstream alignment checkpoint. Classifier seeds vary subsets/head/shuffle/dropout, not independent pretraining initializations. No movement-QA pretraining means no inherited individual-QA alignment either; this control measures the entire inherited+group alignment recipe, not group-only alignment. It does not distinguish informative QA supervision from a generic pretraining/optimization effect.

## Inputs and fair Qwen bypass

All conditions retain the original encoder277,17timestamps at offsets0,3,...48, three overlapping H10windows, contextual Offense/Defense/Ball pooling, team sums/5 and unchanged Ball scale. Let Z be the nine96→512→2048MLP outputs, ordered Earlier Offense/Defense/Ball, Middle Offense/Defense/Ball, Later Offense/Defense/Ball.

Qwen conditions preserve the existing exact nonthinking prompt, model revision and final normalized Ball-token readout at injected-vector positions2/5/8. The6144-dimensional vector and linear6144→2head are unchanged.

**Bypass definition**, fixed before results: concatenate mean(Z[0:3]), mean(Z[0:6]), mean(Z[0:9]), in Earlier/Middle/Later order. Width is3×2048=6144. These fixed prefix averages expose each output to the same available earlier/current trajectory-vector prefixes as the corresponding causal Qwen Ball state, with zero additional trainable readout parameters. All nine input vectors have a gradient path to the classifier. Apply each condition's own selected-Training-only initial feature scaler.

Do not use only Z[2],Z[5],Z[8] as the primary bypass: doing so also removes the separately supplied team vectors. Do not compare6144Qwen against an unmatched9×2048head without explicitly changing the design.

This bypass is a defined alternative pooling operation, not an identical computational representation: it averages group identities, removes Qwen's textual prompt and nonlinear pretrained contextual processing, and reduces compute/frozen capacity. Therefore the contrast estimates the practical value of the **Qwen pathway relative to this specified bypass**. It cannot establish that language semantics, rather than pretrained nonlinear processing, caused the difference. A frozen-random-Transformer/capacity-matched control would address a different claim and is outside this plan. Do not call the bypass 'without AI'; its encoder and MLP are learned models.

## Exact initial sources

- Encoder: outputs/checkpoints/encoders/movement-epoch-277-v1/encoder.pt; SHA256134329d275eec9ff872a0a9b648f64c410d543087f3348e7da3aebcf522b784a.
- Aligned projector: outputs/checkpoints/alignment/alignment-v2-temporal-team-mixed-2026-10-30/B/epoch4.pt; SHA256a719d1148ff55501b6e82bb53c29e2d47a65eb3ca64cf13de5f659b0bb08ced2.
- Unaligned projector: outputs/checkpoints/alignment/alignment-v2-qwen1.7b-gradient-preflight-2026-10-28/fresh-initial.pt; SHA256f378593056bdad029e9f820066db698eb5997866355c1643fdb843d24cac4077. Load projector_state and independently reproduce seed42 initialization before launch.
- Qwen: frozen1.7B, float32/eager, nonthinking, revision70d244cc86ccca08cf5af4e1e306ecf908b1ad5e; reuse local files.
- Completed aligned-Qwen reference: activity-three-ball-joint-label-budget-2026-11-01. Its completion/audit receipts and all15selected checkpoints, evaluation files, source/subset/protocol locks must be hashed before any new optimizer step.
- NETS reference: activity-nets-language-label-budget-2026-11-01; use NETS rows only as primary contextual benchmark, preserve all original files.

No activity-adapted checkpoint is a starting model. Each fit resets original encoder and the condition's fixed MLP and gets a fresh seed-paired classifier. No chaining across budgets or methods. Qwen stays frozen; encoder, MLP and head train jointly in every condition. Bypassing Qwen does not freeze the encoder or change this into the earlier head-only experiment.

## Data, optimization and selection

Use byte-identical original subset manifests, scene labels, classes and partitions:565Training scenes/6games,184Validation/2games,178Testing/2games. Budgets28/58/140/281/565; picks22/46/112/224/450 and handoffs6/12/28/57/115. Same nested subsets per seed across all conditions. Full184Validation labels are used at every budget; disclose them as additional annotation cost. No relabeling, new data, prompt tuning or threshold calibration.

Inherit existing joint protocol exactly: Adam encoder/MLP1e-5, head.001; explicit head weight L2.01/2, no bias penalty; clip1per component; batch8, micro4 with the documented fallback only after parity/memory verification; max30epochs, patience8, meaningfulBACCdelta.001; highest ValidationBACC, exact ties lower weightedCE. Every condition uses its own **initial selected-Training-only** mean/populationstd and class weights, held fixed throughout the fit. Same6144→2head initialization rule normal(.01), bias0 and paired batch ordering. Preserve CPU/MPS precision and record device; use the matched MPS path unless a separately verified parity decision is locked before fitting.

Do not retune a baseline independently after seeing results. This tests transfer under the same adaptation policy, not each architecture's best possible tuned performance. An unaligned model struggling under the inherited low MLP LR supports a benefit under this policy; it does not prove that supervised-only learning cannot catch up under another compute/tuning budget.

## Preflight, execution and recovery

Finish/audit the current run first; one GPU job. Implement a separate driver and saved-only reporter rather than editing locked studies. Before optimization:

- Verify data/subsets/cache, all initial weights and reference hashes, random initialization reproduction, and no activity-adapted starts.
- CPU tests: causal bypass prefix availability, chronological6144shape, all9input gradients and encoder/MLP/head gradient flow; joint policy/subset/head initialization parity; weighted microbatch equivalence and exact optimizer/RNG recovery.
- Real hardware tests for each of the three new conditions: finite/nonzero parameter gradients, all three output blocks reached, frozen Qwen integrity where used, unchanged weights, batch/single feature parity, selected-only normalization, representative memory and forward/backward/Validation timings.
- Save preflight/protocol/source locks and all60cell/subset specifications, distinguishing15reused fits from45new fits.
- Lock a deterministic schedule before optimizer: seed42/7/123, ascending budget, new conditions in fixed order unalignedQwen/alignedBypass/unalignedBypass. Reuse completed results only after hash verification; never run a duplicate process.

Use10-update+epoch atomic recovery checkpoints carrying encoder/MLP/head, optimizer, batch position/order, patience, selected best, CPU/MPS RNG, scalers and source hashes. Interruptions restore the last complete saved boundary and discard partial gradients. Never restart completed fits silently.

Propose the same **12-hour wall-clock ceiling for tomorrow**, to be assessed from real preflight timing before optimizer launch. Most expensive work is15Qwen fits; the30bypass fits avoid Qwen but still require measured encoder/evaluation cost. Do not promise completion time from fit count. Save an absolute deadline that resume cannot reset, shutdown/audit reserve and a no-duplicate process lock. If the full design cannot fit, report this before launch rather than quietly reducing checks or coverage; an unexpected overrun is checkpointed and explicitly incomplete. No automatic overnight extension.

All45new Validation-selected checkpoints must be locked together before any new Testing inference. Then score all45on the same disclosed178Testing scenes without optimizer/threshold fitting, reuse15alignedQwen+NETS references and run independent CPU audits. A failed condition is diagnosed and disclosed, not removed from the average. Incomplete seed groups are not shown as complete means.

## Outputs and interpretation

Report Training/Validation/Testing metrics, both-class precision/recall/F1, macroF1, balanced accuracy (unchanged primary), ordinary accuracy, confusion matrices and per-game results. Use all three seeds and paired differences with mean/sampleSD; preserve raw logits/predictions, fixed checkpoint hashes, source archives and audit receipts. Plot all four curves and NETS together. Also disclose total parameters, trainable parameters, alignment/LLM supervision, latency and measured compute: the bypass may be useful even if its score is slightly lower.

Per budget, report three contrasts:
1. Alignment benefit with Qwen: alignedQwen minus unalignedQwen.
2. Qwen-pathway benefit after alignment: alignedQwen minus alignedBypass.
3. Alignment benefit without Qwen: alignedBypass minus unalignedBypass.
An exploratory paired interaction is (alignedQwen−unalignedQwen)−(alignedBypass−unalignedBypass). Keep metrics separate and do not turn3classifierseeds into independent games/pretraining replicates or claim significance without justified analysis.

Interpretation is conditional:
- If alignedQwen beats both controls on balanced accuracy and F1, the evidence supports both QA pretraining's transfer benefit and Qwen-pathway utility under this protocol.
- If alignedBypass matches/exceeds alignedQwen, Qwen is not necessary for the observed classification score under this bypass comparison. The aligned MLP still inherited Qwen-based supervision; this does not mean the LLM was unnecessary during pretraining.
- If unalignedQwen matches/exceeds alignedQwen, QA pretraining has not shown added benefit under this setting; pipeline-vs-NETS findings remain a separate result.
- If both aligned conditions improve over unaligned ones, alignment can transfer useful representations even when Qwen is removed at inference.
- If gains occur only in handoff recall but harm precision/F1, report the tradeoff rather than overall superiority.

## Research stopping point

Treat this as the final planned **component study**, followed by result consolidation and paper writing, not an obligation to continue until a positive result appears. Retain the3000→5400scaling result, including null/negative outcomes. Freeze the reported methods; complete reproducible tables/figures, methods/data/compute disclosures, class/game analysis and artifact audit.

The strongest defensible scope is a matched binary basketball classification/label-efficiency study of our NETS-style adaptation. Published NETS has different architecture/data/labeling/classes; do not claim direct superiority. Existing Testing is development-informed with only23handoffs/twogames. Fresh games would strengthen independent confirmation if obtainable, but this plan launches no download/labeling. If unavailable, retain that limitation explicitly; these ablations do not repair it. A complete experiment package supports drafting/submission assessment but does not guarantee acceptance or eliminate writing/reproducibility work.

No new model size, thinking mode, early-checkpoint sweep, QA expansion, extra random-Transformer control, model promotion, GitHub push or publication is included.
