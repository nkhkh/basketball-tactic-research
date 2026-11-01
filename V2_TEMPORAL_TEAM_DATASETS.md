# Expanded temporal/team Training and Validation inventory

**Data generation and frozen-encoder preparation complete. No alignment training or Qwen inference.** The initial1800/450draft and its108reserved Training reader histories are preserved.

| Set | Training QA | Unique Training histories | Validation QA | Unique Validation histories |
|---|---:|---:|---:|---:|
| Full eligible inventory | 86,300 | 5,815 | 27,130 | 1,831 |
| Fixed budget subset |3,000|3,000|750|750|

Every eligible source history is represented in the full inventory:5815Training histories, plus108Training histories reserved for wording screen/confirmation, account for all5923available Training intervals. All1831Validation intervals are represented. Whole-game splits are unchanged. No Testing tracking was opened. Different questions can share one history; QA count is not independent-trajectory count.

| Module | Full Training QA | Full Validation QA | Budget Training / Validation |
|---|---:|---:|---:|
| G1 | 34,359 | 10,818 |1,000 /250|
| G2 | 34,298 | 10,790 |1,000 /250|
| G3 | 17,643 | 5,522 |1,000 /250|

G1 teaches offense/defense-centre and Ball directions. G2 teaches spread, Ball–centre distances, team-centre distance and speed comparison. G3 teaches chronological descriptions, including combined motion/spread and Ball x/y. Eligibility follows the original draft: near-threshold cases are excluded, float64/float32 labels must agree, and G3 requires a varying trend across windows. This deliberately enriches temporal changes; it is not natural pattern prevalence. All current draft wording/thresholds are retained; final wording and training weights remain undecided.

## How to use the two sets

First finish the bounded Training-only text reader investigation using the previously reserved36screen/72confirmation cases. Numerical reader facts never enter the continuous-embedding alignment input. For the initial learning comparison, keep a predeclared3000/750subset so data volume is controlled; a separately declared larger-data experiment can then test coverage. Generating the full inventory does not commit to feeding every question at natural frequency.

The fixed subset contains1000Training/250Validation questions per module,166–167Training questions per family, and one distinct history per question. It retains every initial draft question with identical fields, wording, targets and evidence. The subset is nested in the full inventory, allowing exactly the same750Validation questions for a later small-versus-large training comparison. The remaining Validation inventory can be reported as a separately declared broader development evaluation; it must not become a prompt-search pool.

Matching3000questions to old V1/V2 controls final QA count only. The new representation has longer observations, nine grouped tokens and richer answers. Old V1/V2 used five incremental stages; the new draft has three. Updates, answer-token exposure and runtime are not equal automatically. A representation-only comparison would additionally require matched observations/targets and newly fitted controls; old results remain historical until that experiment is specified.

## Artifacts and verification

Files are in `outputs/alignment/alignment-v2-temporal-team-inventory-2026-10-29/`: full.Training.jsonl.gz, full.Validation.jsonl.gz, budget3000.Training.jsonl.gz, budget3000.Validation.jsonl.gz, scenes.jsonl.gz, inventory.json, reader_reservation.json and receipts. The frozen feature cache is separately saved under outputs/checkpoints/alignment. Both sets use the same earlier/middle/later windows and offense-sum/defense-sum/Ball order; nine96-wide vectors before the shared MLP.

Independent scalar reconstruction verified 196,651 target claims. All dataset IDs, split membership, nested subsets, initial draft records, pooled feature equations, source hashes and 2,250 reused feature rows were checked. No pooling scaling, MLP/LLM updates, task labels, new download or classification fit was introduced.

Tracking-quality limitations remain: all selected Ball detection flags in the initial audit were false, and answers describe supplied provider trajectories. Overlapping windows do not form three independent phases. The data comes from the same source games used by encoder pretraining; these remain development results.

**Training is unlaunched.** Word choice, pattern balancing, per-scene weighting, rich-versus-short-answer weighting, sum-vector magnitude handling and a measured optimizer budget must be fixed before training. The larger inventory is not a runtime promise.
