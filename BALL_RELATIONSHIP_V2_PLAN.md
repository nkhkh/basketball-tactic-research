# Ball relationships: measured text checks and incremental V2 design

> **Historical proposal.** The measured text results below remain valid. The CURRENT plan for 28 October keeps V1's old, non-thinking interface and is saved in `V1_BALL_CONTINUATION_PLAN.md`. The thinking-interface training proposal below is deferred.

27 October 2026. **Text checks and coordinate preparation only. No MLP training launched.**

## Decision and evidence

The unchanged V1 non-thinking answer interface is not ready for these questions. The initial three-format text-generation check completed 432 responses and passed no family. A separate full V1-matched check scored every answer+EOS by summed log probability (252 cases / 816 candidate-answer sequences), locked one format per family, then generated 108 fresh answers. Plain wording was selected, mostly via ties; no family passed. Choice and free-generation results must not be conflated.

| Family | Fresh non-thinking choice | Fresh greedy generation |
|---|---:|---:|
| ball_direction | 8/24 | 8/24 |
| distance_change | 10/30 | 10/30 |
| relative_proximity | 10/30 | 10/30 |
| temporal_proximity | 4/24 | 4/24 |

A broader thinking exploration stopped incomplete at 88 answers because it was costly and did not match V1’s short-answer supervision. It is not a completed four-family comparison: plain screening completed for all four, compact-code screening only partly completed, and no confirmation occurred. Interrupted batch 4 answers remain separate and are not pooled. Execution batches 16/8/seeds and process recovery are archived; no optimizer existed.

The final bounded check focused on the two basic families. It completed signed-difference wording on the same 24 basic screening histories, combined those with 48 completed plain/code answers, selected one format per family, then tested 54 entirely new Training histories excluding all 324 previous case IDs. No further prompt search followed confirmation. One sampled draw; same Training games, possible adjacent-frame overlap; this is development evidence.

| Basic family | Plain screen | Compact-code screen | Difference-code screen | Selected | NEW thinking confirmation | Strict gate |
|---|---:|---:|---:|---|---:|---|
| ball_direction | 10/12 | 11/12 | 11/12 | compact_code | 23/24 (95.8%) | True |
| distance_change | 11/12 | 9/12 | 11/12 | plain | 27/30 (90.0%) | True |

Gate fixed before final confirmation: at least 90% overall and 80% per semantic role; missing final answers count wrong. Supplemental conservative answer-meaning scores are saved separately and never alter winners/gates. Reasoning enabled, max 2,048 tokens, temperature 0.6/top-p 0.95/top-k 20, final confirmation batch 4. Intermediate reasoning content was not saved. Old screening execution sizes/seeds differed, so this is not a pure wording-only causal effect.

**Supplying calculated signed differences tied but did not beat the selected formats in basic screening. Those differences are privileged text facts, not hints permitted in embedding training. Text success does not prove that the frozen embeddings expose these relationships.**

## What we will train, incrementally

Keep original V1 intact. A separate copy of its ORIGINAL alignment MLP is the only trainable component; original epoch 277 encoder and Qwen3-0.6B remain frozen. Do not initialize from activity-tuned models.

The first proposed run is a 150-update bridge pilot: 450 old QA (150 x, 150 y, 150 separation, balanced within every original question using closed contrast-donor cycles) plus 150 new QA from the first supported basic family. Two fixed epochs, effective batch 8/microbatch 1, fresh AdamW lr 1e-5/weight decay 0.01/clip 1/seed 42; final epoch only. Pilot generation evaluation uses all 450 old Validation QA plus 30 fixed balanced new Validation QA, before/after; monitor old retention each epoch. Full stages later use 150 new Validation QA per family. No pilot is ready if both basic gates fail. Ball movement comes first to introduce its named token before pair relationships, mirroring V1’s individual-to-relationship curriculum; this is a curriculum choice, not a proven activity advantage.

A thinking-only text success does NOT validate V1’s original short-answer interface. Old replay retains that original interface exactly. New tasks use the selected question/code with a thinking prefix, separately named projected objects and NO numerical hints. The proposed bridge generates Training-only reasoning from the initial copied embeddings, caches only up to the first closing marker (stripping generated final answers), masks all prefix/reasoning, and supervises only the correct final answer+EOS. At most 2,048 context tokens; explicitly close/report capped contexts rather than quietly dropping them. Generated context is untrusted, never a gold explanation. Cache only token IDs, never projected embeddings or Qwen KV states across updates; recompute the current MLP and Qwen graph for answer loss. This training mechanism remains unvalidated.

Before an optimizer run, test 1/2/3 named slots, attention/masking, gradients into the copied MLP through frozen Qwen, unchanged encoder/Qwen, and GPU memory. Evaluation regenerates reasoning from embeddings with the same settings; missing final answers count wrong. Report generation and choice likelihood separately. Never insert distances, signed changes, activity names or target-conditioned reasoning into embedding prompts.

Proposed bridge progression gate: new Validation semantic balanced accuracy improves 10 pp over initialization and exceeds both zero and same-question different-answer controls by 10 pp; no old family loses more than 5 pp. If initial frozen V1 already scores 90%+, assess whether learning is necessary. This is a development decision, not an independent confirmation. Failure stops the sequence.

After a successful bridge, full stages restart from original V1 and then proceed from each accepted candidate. Only text-supported basics appear below; relative proximity and combined temporal tasks are deferred:

| Stage | Add | Training QA | Validation QA | Effective batch | Epochs / updates |
|---|---|---:|---:|---:|---|
| 1 | ball_direction | 2400 | 600 | 8 | 4 / 1,200 |
| 2 | distance_change | 3000 | 750 | 10 | 4 / 1,200 |

Each old/new family contributes 600 Training examples per epoch, two per effective batch. Select pilot replay by closed original donor cycles so the matched contrasting history is retained; keep donor history IDs and remap only indices. Each stage has 300 updates/epoch and 1,200 total, with a fresh optimizer and fixed final epoch. Loss is summed answer+EOS cross entropy divided by total answer tokens across the effective batch; equal question counts do not guarantee equal task loss weights. More families mean more examples/tokens/compute despite equal updates. Reasoning changes token length and compute substantially; measure cache lengths, memory and wall time in the pilot before accepting full-stage cost. No automatic launch or promotion is queued.

## Dataset and representation

- Complete candidate pool: 2,400 new Training and 594 new Validation QA, balanced within each question and distinct from original replay/one another within partition. These are candidates, not a commitment to train unsupported tasks.
- All targets use only the 10 observed input frames (1.08s first-to-last), never future positions or activity metadata.
- Ball direction uses one named Ball token (encoder slot 10); player–ball change uses separate player and Ball tokens. Future relative/temporal tasks would require three separate tokens, not pooling. The same 96→512→1024 MLP is applied to each.
- Context comes from the original complete 11-object history; no separate start/end encoder runs. Extending the interface to three objects changes shape handling, not trainable MLP architecture.
- Unchanged/tie means at most 0.5 ft; signed/winner margin exceeds 1 ft; exclude the boundary band. Unchanged is a net endpoint statement, not proof of no movement throughout.
- A nearer-of-two answer is not a nearest-of-five answer. No possession, pass or handoff claims. Ball positions may be extrapolated; thresholds describe supplied coordinates, not measured physical accuracy. No new all-game tracking audit/filtering.
- Later activity comparisons need identical scenes, label budgets, classifier-only procedure and explicit Ball token/order for V1/V2, plus same-ball-input movement controls and before/after-Qwen probes. Preserve frozen-V1 low-label anchor; order augmentation separate. Better QA alone does not demonstrate activity benefit. Since new QA and the reader interface both change, a V2 gain would not isolate ball-QA content alone; a matched continuation/interface control would be a separate later arm.

## Complete real Training examples

Planar distance is sqrt((player_x - ball_x)^2 + (player_y - ball_y)^2). Every queried object is shown at every observed time below; full 11-object histories are in candidate_selection.json.gz. Named embeddings are symbolic planned inputs; no encoder inference was run for this text study.

### ball_direction: `114086:3817:h10`

Planned input: `Ball: MLP(encoder(history).context[10])`.

| Observed time(s) | Ball(x,y ft) |
|---|---|
| 0.00 | (-29.055938,1.910833) |
| 0.12 | (-30.527190,1.466606) |
| 0.24 | (-32.126599,1.111929) |
| 0.36 | (-33.602977,0.734665) |
| 0.48 | (-35.063976,0.350191) |
| 0.60 | (-36.509596,-0.015499) |
| 0.72 | (-37.883448,-0.388278) |
| 0.84 | (-39.041995,-0.821492) |
| 0.96 | (-39.534121,-1.163353) |
| 1.08 | (-39.657152,-1.462281) |

Endpoint calculation: end minus start = -39.657152 - (-29.055938) = -10.601214 ft.

Calculated evidence: `{"axis": "x", "end": -39.65715223097112, "start": -29.055938320210203}`.

Text-control prompt (numerical evidence is removed in embedding training):

Ball x coordinate (ft). Start: -29.055938. End: -39.657152. Output A if end minus start is less than -1 ft; B if greater than +1 ft; C if its absolute value is at most 0.5 ft. A means negative, B positive, C unchanged. Reply only A, B, or C.

Target meaning: **negative**. Format target: **A**.

### distance_change: `114169:94687:h10`

Planned input: `A1: MLP(encoder(history).context[0])`, `Ball: MLP(encoder(history).context[10])`.

| Observed time(s) | A1(x,y ft) | Ball(x,y ft) |
|---|---|---|
| 0.00 | (-38.626763,22.378917) | (-23.570784,-13.084912) |
| 0.12 | (-38.601132,22.427616) | (-25.990404,-12.661991) |
| 0.24 | (-38.560121,22.460938) | (-27.553929,-11.877666) |
| 0.36 | (-38.467848,22.507074) | (-28.650960,-11.111282) |
| 0.48 | (-38.375574,22.553211) | (-29.835138,-10.350025) |
| 0.60 | (-38.303806,22.599348) | (-31.003937,-9.768188) |
| 0.72 | (-38.242290,22.658301) | (-31.962557,-9.387559) |
| 0.84 | (-38.226911,22.735195) | (-32.285515,-9.040252) |
| 0.96 | (-38.288427,22.817216) | (-32.152231,-8.655778) |
| 1.08 | (-38.365322,22.894111) | (-31.890789,-8.309752) |

Endpoint calculation: end minus start = 31.868490 - (38.527466) = -6.658976 ft.

Calculated evidence: `{"end": 31.868489903900613, "start": 38.52746633919664}`.

Text-control prompt (numerical evidence is removed in embedding training):

A1 to Ball planar distance (ft): start 38.527466; end 31.868490.
Did A1 become closer to or farther from Ball from start to end? Closer means distance decreased by more than 1 ft; farther means it increased by more than 1 ft; unchanged means an absolute change at most 0.5 ft. Reply only one of: closer, farther, unchanged.

Target meaning: **closer**. Format target: **closer**.

**Deferred candidate example only: this wording has not passed confirmation and is not included in the proposed training stages.**

### relative_proximity: `114086:11630:h10`

Planned input: `A1: MLP(encoder(history).context[0])`, `A2: MLP(encoder(history).context[1])`, `Ball: MLP(encoder(history).context[10])`.

| Observed time(s) | A1(x,y ft) | A2(x,y ft) | Ball(x,y ft) |
|---|---|---|---|
| 0.00 | (-33.987451,-8.971047) | (-23.427247,0.503019) | (-41.702551,-1.314419) |
| 0.12 | (-33.931061,-8.992833) | (-23.491326,0.510869) | (-41.615404,-0.785047) |
| 0.24 | (-33.900303,-9.008212) | (-23.568221,0.515515) | (-41.369341,-0.324960) |
| 0.36 | (-33.884925,-9.015902) | (-23.637426,0.525848) | (-41.015625,0.096158) |
| 0.48 | (-33.864419,-9.005649) | (-23.709195,0.546994) | (-40.574762,0.501698) |
| 0.60 | (-33.859293,-8.977454) | (-23.786089,0.577912) | (-40.036499,0.892299) |
| 0.72 | (-33.859293,-8.937726) | (-23.878363,0.617160) | (-39.416216,1.251301) |
| 0.84 | (-33.869546,-8.891589) | (-23.970636,0.661535) | (-38.739542,1.563685) |
| 0.96 | (-33.900303,-8.845452) | (-24.070600,0.708633) | (-37.970595,1.820802) |
| 1.08 | (-33.951567,-8.799315) | (-24.178252,0.754609) | (-37.150385,2.018806) |

Distance comparison, first player minus second: start -7.495919 ft; end -1.752446 ft.

Calculated evidence: `{"end_distances": [11.28114286508551, 13.033588811904252], "start_distances": [10.86953183703949, 18.365451200447882]}`.

Text-control prompt (numerical evidence is removed in embedding training):

Distances to Ball (ft):
Start: A1 10.869532; A2 18.365451.
End: A1 11.281143; A2 13.033589.
Which of A1 and A2 was closer to Ball at the end? Choose a player only if its distance is smaller by more than 1 ft; tie means the distance difference is at most 0.5 ft. Reply only one of: A1, A2, tie.

Target meaning: **A1**. Format target: **A1**.

**Deferred candidate example only: this wording has not passed confirmation and is not included in the proposed training stages.**

### temporal_proximity: `114086:51669:h10`

Planned input: `A1: MLP(encoder(history).context[0])`, `A2: MLP(encoder(history).context[1])`, `Ball: MLP(encoder(history).context[10])`.

| Observed time(s) | A1(x,y ft) | A2(x,y ft) | Ball(x,y ft) |
|---|---|---|---|
| 0.00 | (-10.111651,-2.468960) | (-31.470431,22.122601) | (-13.953822,-10.374375) |
| 0.12 | (-9.992464,-2.333433) | (-30.763000,21.930364) | (-11.993008,-7.786868) |
| 0.24 | (-9.879685,-2.054690) | (-30.096580,21.740691) | (-10.142409,-5.849122) |
| 0.36 | (-9.791257,-1.698091) | (-29.501927,21.543328) | (-11.162545,-3.809491) |
| 0.48 | (-9.765625,-1.312977) | (-28.989296,21.363907) | (-13.592417,-0.864104) |
| 0.60 | (-9.773314,-0.940358) | (-28.558686,21.215244) | (-14.935511,2.898609) |
| 0.72 | (-9.800228,-0.596014) | (-28.266486,21.092212) | (-17.919025,7.134545) |
| 0.84 | (-9.846364,-0.293882) | (-28.194718,21.005065) | (-20.676981,11.925084) |
| 0.96 | (-9.913006,-0.039674) | (-28.374139,20.966617) | (-21.838091,15.622437) |
| 1.08 | (-9.989901,0.157794) | (-28.799623,20.935860) | (-23.880926,19.026308) |

Distance comparison, first player minus second: start -28.127628 ft; end +18.153993 ft.

Calculated evidence: `{"end_distances": [23.43035188597665, 5.27635891804909], "start_distances": [8.789644801721611, 36.91727258013154]}`.

Text-control prompt (numerical evidence is removed in embedding training):

Distances to Ball (ft):
Start: A1 8.789645; A2 36.917273.
End: A1 23.430352; A2 5.276359.
Which of A1 and A2 was closer to Ball at the start, then at the end? At each time the nearer player is more than 1 ft closer. Give the start player followed by the end player. Reply only one of: A1 A1, A1 A2, A2 A1, A2 A2.

Target meaning: **A1 A2**. Format target: **A1 A2**.

## Verification and artifacts

Saved metrics were reconstructed; all 2,994 coordinate targets were rechecked at exported and float32 encoder precision, Training/Validation games were disjoint, and original encoder/V1 checkpoint hashes matched. V1-style tail-logit scoring was checked against native masked loss on all four families. Five meaningful unit tests and notebook static checks passed; final notebook execution is recorded in the handoff.

Plan: configs/alignment_ball_v2_plan.json. Completed reports: outputs/alignment/ball-relationship-{text,likelihood,basic}-2026-10-27/results.json. Broader thinking sweep is explicitly INCOMPLETE in the reader folder. No Testing evaluation, model download, activity training or MLP update occurred.
