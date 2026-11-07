# Expanded QA alignment for 2 November: preserve methodology, cap at 12 hours

**This supersedes the proposal to use80,690QA with fewer evaluation checks or classifier budgets.** Reduce Training data to4,500QA and retain the completed B experiment's methodology. Plan only: data have been prepared, but no alignment/training job is launched or scheduled today. The existing joint study continues.

## What changes

| Item | Existing B alignment | Tomorrow's expanded condition |
|---|---:|---:|
| Training QA | 3,000 | **4,500** |
| Distinct Training histories | 3,000 | **4,500** |
| Movement / relationship / temporal QA | 1,000each | **1,500each** |
| QA per each of18families | 166or167 | **250** |
| Alignment epochs | 4 | **4** |
| Alignment updates | 2,000 | **3,000** |
| Validation QA | 750 | **Same750** |
| Old individual-QA retention loss panel | 750 | **Same750** |
| Final generated new Validation answers | 750 | **Same750** |
| Downstream label budgets | 5 | **Same5** |
| Seeds per label budget | 3 | **Same3** |
| Joint classifier fits | 15 | **Same15** |

This is a1.5times increase in questions and distinct histories. It is **expanded alignment**, not full80,690-QA alignment. There are5,437eligible unique Training histories in the full inventory;4,500distinct histories cover about83%of that history pool, while supervising one selected question per history. This is not equivalent to learning every available description for each history.

## Prepared dataset

Directory: `outputs/alignment/alignment-v2-temporal-team-budget4500-2026-11-02/`.

- `budget4500.Training.jsonl.gz`: all existing3,000rows preserved unchanged and in the original order, plus1,500existing source questions from previously unused histories. Exactly250per family and1,500per group; one question per unique history globally.
- `budget4500.Validation.jsonl.gz`: a byte-identical copy of the previous750Validation QA.
- `manifest.json`, `selected_QA_ids.json`, `verification.json` and archived preparation source record deterministic selection, game coverage, source/feature-cache hashes and read-back checks.
- Selection uses only the existing source inventory, seed42 and available families/games, without activity labels or classifier performance. Scarce temporal families are allocated first; additions cycle across available games. Every question, answer, claim, threshold and input field exactly matches the audited source export.
- Original source files remain unchanged. Reader reservations remain excluded. Training and Validation games remain disjoint. All4,500Training and750Validation feature references were checked for finite9×96vectors, without any model forward.

Preparation source: `src/data/temporal_team_budget_expansion.py`. Verification isPASS. No new wording, targets, features, source tracking, Testing data, scaler or optimizer was created by preparation.

## Same alignment method

Use B's original pre-group V2 MLP warm start, `outputs/checkpoints/alignment/alignment-v2-cumulative-qwen1.7b-nonthinking-2026-10-28/stage5/epoch4.pt`, SHA256`eb4af8781f5071e19986d848e2940b9ab54c2f5844f9b151563e1a4bfe3c7e2c`. This preserves inherited individual alignment; no individual-QA replay is added. Do not start from the current group-trainedB or an activity-adapted copy.

Only the96→512→2048MLP learns during alignment. Keep originalencoder277 and pinnedQwen3-1.7B frozen, nonthinkingfloat32/eager. Same17timestamps/threeH10windows, nine contextual team/Ball inputs, team sums /5 and Ball unchanged. Three ordered Ball output states are used later for classification, not as a replacement for the nine alignment input vectors.

Train four epochs with six questions per update, exactly two from each G1/G2/G3. All4,500questions appear once per epoch. Temporal descriptions are mixed from the first update. Same per-example answer+EOS token-mean cross entropy averaged over the six examples, prefix masking, AdamW5e-5, weight decay0.01, clip1, microbatch1 and seed42. There is no variable group weighting or final partial batch:4,500divides by6exactly. There are750updates/epoch,3,000total and18,000QA exposures.

Keep the fixed finalepoch4 checkpoint as the primary classifier source. Save every epoch and recover every25updates with optimizer, order/position, CPU+MPS RNG and source locks. Create a separate inventory-sized driver; do not edit the locked3,000-QA/current joint drivers.

## Keep every existing check

Retain all18new-family/input checks, the5old-individual-family gradient checks, all9vector-gradient checks, finiteMLP gradients, prefix/EOS masking checks, frozen model integrity, batch/individual parity where applicable, real memory/runtime preflight, source hashes and deterministic coverage/order/recovery verification.

Run teacher-forced loss on the **same750newValidation QA plus the same750old individualValidation QA before training and after every epoch**. The old panel measures retention only; recipeB still has no old-QA Training replay. Generate and score **all750finalValidation answers** with the same greedy decoding, maximum256tokens and primary/secondary scorers used previously. Save raw responses. The former90-question generation shortcut is cancelled. Validation remains evaluation-only. Do not retune prompts/scorers or select the checkpoint on Testing.

The full27,130-question Validation inventory remains untouched. The shared750-question panel is the same complete evaluation panel used in the existing budgeted experiment; it is not being reduced for the time cap.

## Keep the complete matched joint comparison

After alignment, run all15new joint fits:5/10/25/50/100%Training budgets × seeds42/7/123. Use exact original28/58/140/281/565nested selected indices and original565Training/184Validation/178Testing scene partitions.

For each fit, reset originalencoder277 and the new fixed expanded-alignmentMLP, initialize a fresh6144→2head, and fine-tune encoder/MLP/head with Qwen frozen. Keep the same learning rates, selected-Training-only initial mean/std and class weights, batch8micro4, max30epochs/patience8/minBACCdelta.001/tie policy. No chaining or full-label starts at low-label budgets.

Reuse completed NETS-style joint results and the current small-QA three-Ball joint results unchanged. Lock every new Validation-selected checkpoint before any new inference on the already-disclosed178Testing scenes. Keep both classprecision/recall/F1, macroF1, ordinary accuracy, BACC, confusion/per-game metrics, paired seed differences and the full independent saved-only audit. The former two-budget/six-fit shortcut is cancelled.

## Budget and execution gate

The earlier0.469seconds/newQA estimate implies about**2.35hours of alignment Training** for18,000exposures. Allow additional time for the unchanged QA evaluation/checkpointing and approximately5–8hours for the full classifier matrix, depending on early stopping. A provisional total is **roughly9–12hours**, not a guaranteed completion time. Re-estimate from the latest completed joint fits and representative QA preflight before any optimizer launch.

Apply a strict12-hour cap; record an absolute deadline that resume cannot reset. The QA count is reduced to preserve methodology and checks, not to promise that every possible30-epoch classifier runtime fits any hardware slowdown. If measured timing does not fit with an evaluation/audit reserve, resolve the allocation before launch. If an unexpected overrun reaches the cap, checkpoint and mark remaining work incomplete. Never skip checks, alter ongoing epoch/patience policy, drop hard examples or favorable/unfavorable seeds, or call incomplete averages complete.

Tomorrow first finish/recover the current joint job and automatic Testing/audit; one GPU trainer only. Then verify this dataset, implement/test the separate driver, lock the four-epoch protocol and deadline, and execute only on the user's next-session instruction. Draft the paper's stable sections while GPU work runs; audited comparative results determine the final claims.

No newmodel size, thinking mode, no-alignment control, downloads, label changes, model promotion, publication submission or GitHub push is included. These remain development-informed experiments, and QA/externalLLM supervision costs must be disclosed separately from activity-label budgets.
