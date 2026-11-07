# Expanded QA alignment for 2 November: preserve methodology, cap at 12 hours

**This supersedes the proposal to use80,690QA with fewer evaluation checks or classifier budgets.** Use the accepted 5,400 Training QA and retain the completed B experiment's methodology. Plan only: data have been prepared, but no alignment/training job is launched or scheduled today. The existing joint study continues.

## What changes

| Item | Existing B alignment | Tomorrow's expanded condition |
|---|---:|---:|
| Training QA | 3,000 | **5,400** |
| Distinct Training histories | 3,000 | **5,400** |
| Movement / relationship / temporal QA | 1,000each | **1,800 each** |
| QA per each of 18 families | 166 or 167 | **300** |
| Alignment epochs | 4 | **4** |
| Alignment updates | 2,000 | **3,600** |
| Validation QA | 750 | **Same 750** |
| Old individual-QA retention loss panel | 750 | **Same 750** |
| Final generated new Validation answers | 750 | **Same 750** |
| Downstream label budgets | 5 | **Same 5** |
| Seeds per label budget | 3 | **Same 3** |
| Joint classifier fits | 15 | **Same 15** |

This is a 1.8 times increase in questions and distinct histories. It is **expanded alignment**, not full 80,690-QA alignment. There are 5,437 eligible unique Training histories in the full inventory;5,400distinct histories cover about 99% of that history pool, while supervising one selected question per history. This is not equivalent to learning every available description for each history.

## Prepared dataset

Directory: `outputs/alignment/alignment-v2-temporal-team-budget5400-2026-11-02/`.

- `budget5400.Training.jsonl.gz`: all previously prepared 4,500 rows preserved unchanged, including the original 3,000, plus 900 existing source questions from distinct unused histories. Exactly 300 per family and 1,800 per group; one question per unique history globally. Relative to the original 3,000budget this adds 2,400 histories.
- `budget5400.Validation.jsonl.gz`: a byte-identical copy of the previous 750 Validation QA.
- `manifest.json`, `selected_QA_ids.json`, `verification.json` and archived preparation source record deterministic selection, game coverage, source/feature-cache hashes and read-back checks.
- Selection uses only the existing source inventory, seed 42 and available families/games, without activity labels or classifier performance. Scarce temporal families are allocated first; the first 1,500 additions cycle across available games. The final 900 use a deterministic seed 42family-to-history matching to add exactly 50 per family while retaining global history uniqueness. No model result enters this allocation. Every question, answer, claim, threshold and input field exactly matches the audited source export.
- Original source files remain unchanged. Reader reservations remain excluded. Training and Validation games remain disjoint. All 5,400 Training and 750 Validation feature references were checked for finite 9×96 vectors, without any model forward.

Preparation sources: `src/data/temporal_team_budget_expansion.py` (preserved 4,500 base) and `src/data/temporal_team_budget5400.py` (900 nested additions). Verification is PASS. No new wording, targets, features, source tracking, Testing data, scaler or optimizer was created by preparation.

## Same alignment method

Use B's original pre-group V2 MLP warm start, `outputs/checkpoints/alignment/alignment-v2-cumulative-qwen1.7b-nonthinking-2026-10-28/stage5/epoch4.pt`, SHA256`eb4af8781f5071e19986d848e2940b9ab54c2f5844f9b151563e1a4bfe3c7e2c`. This preserves inherited individual alignment; no individual-QA replay is added. Do not start from the current group-trainedB or an activity-adapted copy.

Only the 96→512→2048 MLP learns during alignment. Keep original encoder 277 and pinned Qwen3-1.7B frozen, nonthinking float32/eager. Same 17 timestamps / three H10 windows, nine contextual team/Ball inputs, team sums /5 and Ball unchanged. Three ordered Ball output states are used later for classification, not as a replacement for the nine alignment input vectors.

Train four epochs with six questions per update, exactly two from each G1/G2/G3. All 5,400 questions appear once per epoch. Temporal descriptions are mixed from the first update. Same per-example answer+EOS token-mean cross entropy averaged over the six examples, prefix masking, AdamW 5e-5, weight decay 0.01, clip 1, microbatch 1 and seed 42. There is no variable group weighting or final partial batch:5,400 divides by 6 exactly. There are 900 updates/epoch, 3,600 total and 21,600 QA exposures.

Keep the fixed final epoch 4 checkpoint as the primary classifier source. Save every epoch and recover every 25 updates with optimizer, order/position, CPU+MPS RNG and source locks. Create a separate inventory-sized driver; do not edit the locked 3,000-QA/current joint drivers.

## Keep every existing check

Retain all 18 new-family/input checks, the 5 old-individual-family gradient checks, all 9 vector-gradient checks, finite MLP gradients, prefix/EOS masking checks, frozen model integrity, batch/individual parity where applicable, real memory/runtime preflight, source hashes and deterministic coverage/order/recovery verification.

Run teacher-forced loss on the **same 750 new Validation QA plus the same 750 old individualValidation QA before training and after every epoch**. The old panel measures retention only; recipe B still has no old-QA Training replay. Generate and score **all 750 final Validation answers** with the same greedy decoding, maximum 256 tokens and primary/secondary scorers used previously. Save raw responses. The former 90-question generation shortcut is cancelled. Validation remains evaluation-only. Do not retune prompts/scorers or select the checkpoint on Testing.

The full 27,130-question Validation inventory remains untouched. The shared 750-question panel is the same complete evaluation panel used in the existing budgeted experiment; it is not being reduced for the time cap.

## Keep the complete matched joint comparison

After alignment, run all 15 new joint fits:5/10/25/50/100%Training budgets × seeds 42/7/123. Use exact original 28/58/140/281/565 nested selected indices and original 565 Training / 184 Validation / 178 Testing scene partitions.

For each fit, reset original encoder 277 and the new fixed expanded-alignmentMLP, initialize a fresh 6144→2 head, and fine-tune encoder/MLP/head with Qwen frozen. Keep the same learning rates, selected-Training-only initial mean/std and class weights, batch 8 micro 4, max 30 epochs / patience 8 / min BACC delta .001/tie policy. No chaining or full-label starts at low-label budgets.

Reuse completed NETS-style joint results and the current small-QA three-Ball joint results unchanged. Lock every new Validation-selected checkpoint before any new inference on the already-disclosed 178 Testing scenes. Keep both class precision/recall/F1, macroF1, ordinary accuracy, BACC, confusion/per-game metrics, paired seed differences and the full independent saved-only audit. The former two-budget/six-fit shortcut is cancelled.

## Budget and execution gate

The earlier 0.469 seconds/new QA estimate implies about **2.82 hours of alignment Training** for 21,600 exposures. Allow additional time for the unchanged QA evaluation/checkpointing and approximately 5–8 hours for the full classifier matrix, depending on early stopping. A provisional total is **roughly9–12hours**, not a guaranteed completion time. Re-estimate from the latest completed joint fits and representative QA preflight before any optimizer launch.

Apply a strict 12-hour cap; record an absolute deadline that resume cannot reset. The QA count is reduced to preserve methodology and checks, not to promise that every possible30-epoch classifier runtime fits any hardware slowdown. If measured timing does not fit with an evaluation/audit reserve, resolve the allocation before launch. If an unexpected overrun reaches the cap, checkpoint and mark remaining work incomplete. Never skip checks, alter ongoing epoch/patience policy, drop hard examples or favorable/unfavorable seeds, or call incomplete averages complete.

Tomorrow first finish/recover the current joint job and automatic Testing/audit; one GPU trainer only. Then verify this dataset, implement/test the separate driver, lock the four-epoch protocol and deadline, and execute only on the user's next-session instruction. Draft the paper's stable sections while GPU work runs; audited comparative results determine the final claims.

No newmodel size, thinking mode, no-alignment control, downloads, label changes, model promotion, publication submission or GitHub push is included. These remain development-informed experiments, and QA/external LLM supervision costs must be disclosed separately from activity-label budgets.
