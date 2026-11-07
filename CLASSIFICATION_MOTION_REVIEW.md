# Motion review of classification errors — 1 November

**Follow-up completed:** see `EMBEDDING_RELATIONSHIP_REVIEW.md`. Frozen Training/Validation probes do not identify pooling as the main failure point; alternative Qwen readouts improve measured local-distance recovery. This supersedes the investigation recommendation below as a pending task. It does not establish a new activity-classification gain.

The actionable finding is a repeated failure to distinguish **two attackers converging while the ball stays near the same attacker** from **a change in which attacker the ball follows**. Several clear geometric cues already exist inside the current input window. Missing context or label errors should not be assumed to explain all mistakes.

This is exploratory review of already disclosed Testing data. No model was trained, no threshold selected, no label corrected, and no primary result replaced.

## What was actually reviewed

All six fixed100%-budget models (NETS/ours, seeds42/7/123) make at least one error on62distinct scenes. I visually screened all62 using three ordered snapshots at0/1/2seconds, each with the full preceding raw-frame trails. All16 review sheets are saved in `outputs/classification/activity-nets-language-label-budget-2026-11-01/diagnostics/motion_review/`. I also accessed the live notebook and examined the first shared handoff interactively at the event center. This is not continuous animation review of all62, blinded expert annotation, or original-video review.

All19 mistakes of ours42 have individual written observations below; these include all7 shared failures. The numerical proximity audit covers all178Testing scenes as context, including correctly classified scenes.

## The seven shared failures

| Window | Provider | Numerical and visual evidence | All six predict |
|---|---|---|---|
|10076|Handoff|Ball nearest #13 then #2; later the attackers come within1.25ft. Exchange-like movement is visible.|Pick|
|10080|Handoff|Nearest identity #23 then #0, but ball remains7.46ft from #0 at the end. Crowded interaction; recipient/mechanics uncertain.|Pick|
|9993|Pick|Ball remains nearest #30 throughout; #18 approaches the nearby interaction.|Handoff|
|10028|Pick|Ball remains nearest #17 throughout; #19 and defenders converge.|Handoff|
|11139|Pick|Ball remains nearest #19 throughout; #0 and defenders converge.|Handoff|
|11140|Pick|Ball remains nearest #0 throughout while #14 approaches.|Handoff|
|11180|Pick|Ball remains nearest #37 throughout while #22 approaches.|Handoff|

All five shared pick failures have the same nearest attacker at **every one of the17timestamps actually supplied to the models**, as well as all51raw frames. Both shared handoffs show a nearest-attacker change at the17model timestamps. These particular cues are not lost solely because we sample every third frame. This does not exclude loss of other fine motion/contact information.

## How frequent is that cue?

With no thresholds or smoothing fitted, using all51raw frames:

| Provider label | Same nearest attacker throughout | Nearest identity changes at least once | Total |
|---|---:|---:|---:|
|Pick|139|16|155|
|Handoff|2|21|23|

Of our42 errors,11of13picks have an unchanged nearest attacker; all6missed handoffs have a change. But the cue also occurs in correctly classified cases:128of142correct picks have an unchanged nearest attacker, and15of17correct handoffs have changes. It is a common class-related cue, not a pattern unique to errors and not an identified cause.

A switch is **not possession**, and ordinary passes can switch nearest identity too. Windows9959and11125 illustrate early pass-like movements with attackers20.04ft and13.49ft apart at the switch. The two provider handoffs with no nearest switch are10083and11226. Therefore nearest-player switching is not a substitute for validated labels or a universal classifier.

## What this changes about the next step

1. Do not discard hard plays or relabel them simply because all models disagree. There is not enough evidence for a label-cleaning correction.
2. Investigate **local ball–player and player–defender relationships**, particularly ball-relative distances, relative velocities, candidate attacker pairs and the order of their interaction. Team summaries can help collective motion while still failing to preserve/use these details. The encoder already contextualizes individual players, so this review does **not** establish that pooling erased them.
3. First measure whether those local cues can be recovered from the frozen representations on **Training/Validation**, compared with raw coordinates and pre-pooling individual features. Keep labels and checkpoints fixed. If cues are present but classification misses them, investigate readout/training; if substantially weakened after pooling/projection, investigate the representation. Any learned probe must be specified and developed on Training/Validation rather than tuned on these Testing cases.
4. Preserve the separately needed no-alignment/same-Qwen control for the paper's causal language-alignment claim. This visual review cannot replace that control or explain seed123's optimization instability.

No new probe, training, label changes, longer-context extraction or video download has been launched. This review narrows the question; it does not prove a cure.

## Individual observations: all19ours42 mistakes

### Window 10076

Ball begins near #13, becomes nearest #2 at 0.72 s, and follows #2 afterward. The two attackers subsequently pass very close (minimum center distance 1.25 ft). This is consistent with a local ball exchange, despite all six pick predictions; physical possession/contact is not verified.

### Window 10080

#23 carries the nearby ball into a crowded interaction with #0 and defenders. Nearest attacker changes to #0 late, but the ball is still 7.46 ft from #0 at the end. Treat the recipient/transfer as uncertain; this is less clear than window10076, and nearest-player identity alone is insufficient.

### Window 9993

The ball remains nearest attacker #30 for all51 frames and all17 model timestamps. #18 approaches the local ball/defender area as #30 moves along the wing. Convergence is visible, but no nearest-attacker exchange supports the unanimous handoff prediction.

### Window 10028

The ball remains nearest #17 throughout; #19 and defenders cluster near the moving ball carrier. Screen-like local interaction, with no nearest-attacker exchange. All six models nevertheless call handoff. Contact cannot be established from the plot.

### Window 11139

The ball follows nearest attacker #19 throughout. #0 and defenders converge behind/alongside that path. The local approach resembles patterns seen in handoffs, but no nearest-attacker exchange occurs; all six predict handoff.

### Window 11140

The ball stays nearest attacker #0 throughout. #14 moves into the same local area while #0 turns and continues. The ball is not reassigned to #14 by nearest-distance geometry. All six predict handoff; the visible continuation is compatible with the provider pick label.

### Window 11180

The ball stays nearest #37 throughout as #22 approaches and the ball path bends into a crowded defender area. All six call handoff despite no nearest-attacker exchange. This is another local-interaction distinction missed consistently.

### Window 9958

Ball stays nearest #2 throughout while #19 converges nearby and defenders follow. Ours42/7/123 all predict handoff; NETS7/123 predict pick. The two-second trajectories contain continuity of the same nearby attacker.

### Window 9959

An early ball movement between widely separated attackers looks pass-like: nearest identity changes #21 to #25 at0.16s, when their centers are20.04ft apart. Ball then remains nearest #25. This shows why any change of nearest attacker must not automatically be called a handoff.

### Window 9960

The ball stays nearest #0 as #14 and defenders converge; #0 turns around that local interaction. All our seeds call handoff whereas all NETS seeds call pick. A local ball-continuity cue is present.

### Window 9973

Ball stays nearest #12 through a curved route alongside #13 and nearby defenders. All NETS seeds call pick and all our seeds call handoff. This directly useful disagreement is not explained by missing coordinates.

### Window 10011

Ball stays nearest #2 as #14 approaches the ball/defender cluster; #3 moves away on another route. All our seeds call handoff. There is no nearest-attacker exchange within the observed interval.

### Window 10095

Ball changes nearest attacker from #18 to #12 at0.60s and follows #12 afterward. The visible routes are consistent with an exchange; ours42/123 miss it while ours7 recognizes the provider handoff label. Contact/possession remains unverified.

### Window 10040

Ball stays nearest #17 while #44 and defenders converge; #44 later separates. All our seeds call handoff, while two NETS seeds call pick. No nearest-attacker exchange occurs.

### Window 10097

Ball changes nearest attacker #19 to #17 at1.04s, near the provider event center; the two attackers come within2.75ft later in the interval. All our seeds call pick although the ball-player relationship changes.

### Window 10101

Ball changes nearest attacker #27 to #12 at0.84s, then follows #12 through the defender cluster. All our seeds call pick. This is another exchange-like geometric cue missed by the representation/classifier.

### Window 11125

Ball starts away from attackers, changes nearest identity #4 to #47 at0.08s with13.49ft between those attackers, and then follows #47. The initial change is pass-like, not evidence for a close handoff. Ours42 nevertheless calls handoff.

### Window 11179

Ball remains nearest #19 as #8 approaches and defenders track the turn. Ours42 calls handoff; ours7/123 call pick. Same input evidence, different learned decisions.

### Window 11228

Ball begins well away from the nearest attacker (8.6ft), then nearest identity changes #00 to #0 at1.04s as those attackers approach. Later ball follows #0. Exchange-like movement is visible, but the early airborne segment and inferred ball coordinates make exact mechanics uncertain.

## Limits and provenance

Plots show supplied2Dcoordinates, not body orientation, contact, hands or verified possession. Ball detection flags are false on these selected records; coordinates are available but are not direct ball detections. Close or apparently overlapping trajectories must be interpreted accordingly. A screener/receiver identity is not asserted as ground truth. The automated summaries are geometry only.

Reproduce with `.venv/bin/python -m src.evaluation.activity_label_budget_motion_review` from the project root. `inventory.json` records all178coordinate summaries and62plot IDs; `visual_notes.json` distinguishes written visual judgments from numeric summaries; `verification.json` verifies the original saved Testing-prediction hashes and unchanged processed sources. Original results and model weights are preserved.
