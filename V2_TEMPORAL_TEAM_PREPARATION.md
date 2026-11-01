# Temporal team pooling and QA preparation

**Prepared without training or Qwen inference.** The original frozen epoch277 encoder was used on CPU. No MLP was initialized or updated. This is the representation/data stage; wording has not yet been tested.

This adapts NETS-style contextual team sums and SensorLLM’s use of multiple temporal embeddings. The specific three overlapping windows are our local design, not a claim that SensorLLM uses this exact layout.

| Window | Sampled frame offsets | Span |
|---|---|---|
| Earlier | 0, 3, 6, 9, 12, 15, 18, 21, 24, 27 | 0.00–1.08s |
| Middle | 12, 15, 18, 21, 24, 27, 30, 33, 36, 39 | 0.48–1.56s |
| Later | 21, 24, 27, 30, 33, 36, 39, 42, 45, 48 | 0.84–1.92s |

Each window contains ten observations. Their union contains17timestamps. All team and Ball targets use these timestamps only. Full51-frame raw intervals are checked for stable IDs, roles, period, finite coordinates and halfcourt continuity.

For each window: contextual player vectors → sum five offense vectors / sum five defense vectors / retain Ball. The saved result is three96-wide vectors per window, nine vectors overall. The existing96→512→2048 MLP can later project each separately. Chronology is Earlier→Middle→Later; within each window Offense→Defense→Ball.

| Module | Scope | Training QA | Validation QA |
|---|---|---:|---:|
| G1 | Offense/defense centroid and Ball x/y direction |600|150|
| G2 | Team spread, Ball–team-centre distance, team-centre separation, Ball speed comparison |600|150|
| G3 | Ordered three-window descriptions, including motion plus spread and Ball x/y |600|150|

Each module has six families,100Training/25Validation questions per family. The2250questions use2250distinct source intervals. Another108distinct Training intervals are reserved for wording checks: 36screen cases with two formats, then72confirmation cases using only the screen-selected format (144generations total when separately run). The source pool contains5923Training/1831Validation intervals selected without tactic labels; no Testing tracking was opened.

## Real prepared examples

**offense_x** — `114086:100625:observed51`

In the later window, what is the net x-direction of the offensive team centre?

> unchanged

**offense_spread** — `114086:111949:observed51`

From the first to the last observation of the middle window, how does the offensive team spread change?

> increases

**ball_offense_distance** — `114086:104513:observed51`

From the first to the last observation of the later window, how does the distance from the Ball to the offensive team centre change?

> increases

**ball_speed** — `114086:111847:observed51`

Compared with the earlier window, is the mean Ball speed in the later window slower, faster, or similar?

> similar

**ball_motion** — `114086:103513:observed51`

Describe the Ball x- and y-directions within the earlier, middle, and later windows, in that order.

> Earlier: The Ball stays approximately unchanged along x; The Ball moves in the positive y direction. Middle: The Ball moves in the negative x direction; The Ball stays approximately unchanged along y. Later: The Ball moves in the negative x direction; The Ball moves in the positive y direction.

**ball_offense_sequence** — `114086:102035:observed51`

Describe the Ball distance to the offensive team centre within the earlier, middle, and later windows, in that order.

> Earlier: The distance from the Ball to the offensive team centre increases. Middle: The distance from the Ball to the offensive team centre stays approximately unchanged. Later: The distance from the Ball to the offensive team centre decreases.

## Target rules and limitations

Coordinates are in feet. The attacking basket is in the negative x direction. A team centre is the mean position of its five players. Team spread is RMS distance to that centre. Net x/y changes greater than 0.5 feet are positive, below -0.5 negative; otherwise unchanged. Distance changes use the same 0.5-foot threshold; spread changes use 0.25 feet. Compare mean Ball speeds with a 0.5 feet/second threshold. Earlier, middle and later are overlapping windows, not independent periods. Answer the question from the provided observations. For basic questions use the requested category; for descriptions give Earlier, Middle and Later clauses in order. Do not infer possession or activities.

Examples within0.02units of a threshold boundary are excluded; float64 and encoder-float32 category agreement is required. Patterns and source games are cycled during selection. Rich examples deliberately contain changing window trends; their distribution is a teaching allocation, not natural activity prevalence. Full per-family class/pattern/game counts are in inventory.json.

A decreasing Ball-to-team-centre distance does not mean the Ball approaches every player. Team sums do not identify a receiving player or establish a pass, possession, pick or handoff. The encoder was already pretrained using these games; these are development sets. Intervals are disjoint within this preparation, but nearby histories and prior studies can share source frames. Among108reserved reader scenes, 14 share at least one observed timestamp with recorded prior-reader H10 histories (597unique prior IDs found); prior_reader_overlap.json records the scope and source hashes.

Player detected fraction: 89.64%; Ball detected fraction: 0.00%. Both detected and provider-extrapolated coordinates are accepted, as in the original pipeline. All selected Ball detection flags are false; Ball-derived answers describe the supplied trajectories, not independently verified Ball motion. These draft thresholds are conventions, not estimates of tracking accuracy.

Independent scalar audit replayed 5109 target claims. Team permutation maximum embedding difference: 1.91e-06. Original encoder and original studies are preserved.

Mean vector norms: offense sum 43.31, defense sum 51.19, Ball 11.30, individual player 11.28. No scaling has been applied. This difference must be reviewed before an optimizer run, especially for a V2 warm start.

Maximum target lengths including EOS, using the installed tokenizer only: {'G1': 3, 'G2': 4, 'G3': 66}. The longest prepared target fits within the proposed128-token reader cap.

## Next step

Inspect these example targets and run the bounded Training-only wording comparison when requested. The numeric facts in reader_requests.jsonl are reader diagnostics only; embedding_layout.json supplies no per-scene statistics. No Qwen answers, wording winner, new alignment result or classification result exists yet. Training, backward/gradient preflights and the four-arm budget remain unlaunched.
