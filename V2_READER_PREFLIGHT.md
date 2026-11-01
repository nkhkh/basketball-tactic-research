# V2 Qwen3-1.7B reader review — 28 October 2026

**Current execution update, 28 October:** user explicitly authorized the FULL1.7B non-thinking cumulative curriculum and classification despite reader limitations. Thinking is reserved for V3. The prior hold/x-only suggestion below is historical. See `V2_INCREMENTAL_RESULTS.md` and locked `configs/alignment_v2_cumulative_1_7b.json`.

**Status: MLP training remains on hold.** User initially authorized training, then chose “Review the reader first” after the fixed reader check failed. No optimizer step, new model download, Validation/Testing evaluation, or activity run occurred.

The installed 1.7B model loads and supports gradients through a fresh MLP. The tested non-thinking word-answer reader does not yet meet the planned reliability heuristic. This is not proof that an MLP could not learn, or that other prompts/decoding/thinking configurations would fail. V1 already showed some embedding learning despite weak numerical-text reading.

## Fixed reader check

54 screen and 90 disjoint confirmation histories from the existing six Training games. Same observed H10 facts and question definitions; one locked prompt, greedy non-thinking max8, float32/eager. Balanced target words, with Ball also balanced by x/y. No prompt selection or Validation/Testing access. Gate: each family at least90% strict and each target at least80%; a development heuristic.

| Family | Correct / confirmation | Strict accuracy | 32-token accuracy, same cases | Word+EOS choice accuracy |
|---|---:|---:|---:|---:|
| ball_movement | 15/30 | 50.00% | 50.00% | 50.00% |
| player_ball | 0/15 | 0.00% | 0.00% | 53.33% |
| separation | 0/15 | 0.00% | 0.00% | 40.00% |
| x_direction | 5/15 | 33.33% | 33.33% | 33.33% |
| y_direction | 5/15 | 33.33% | 33.33% | 33.33% |

Increasing the generation budget to32 did not improve strict accuracy. The two distance families often echo numerical facts or continue calculations instead of returning a word. At32 tokens, distance-family cap counts were 14/15 player-pair and 13/15 player–Ball. Likelihood scoring removes free-generation formatting as a requirement but still falls below the gate. The keyword-based “meaning” diagnostic is only a unique-answer-word mention check, not a full semantic judge.

Examples below are from the original confirmation set; numeric facts are privileged reader inputs, not embedding hints.

| Family | Initial → final feet | Expected | Generated |
|---|---|---|---|
| x_direction | -45.367864 → -45.634432 | unchanged | toward |
| y_direction | 16.029979 → 16.017163 | unchanged | negative |
| ball_movement | -27.733350 → -27.830750 | unchanged | negative |
| player_ball | 6.458013 → 6.489595 | unchanged | The planar distance between D5 and |

## Diagnostic controls

All7 requested answer words were copied exactly: 7/7. Official chat-template tokenization also matched its rendered-text tokenization exactly. This rules out a general inability to emit these words and found no template/tokenization mismatch.

| Same questions, simple synthetic values10→7/13/10 | Correct / count |
|---|---:|
| ball_movement | 4/6 |
| player_ball | 1/3 |
| separation | 1/3 |
| x_direction | 1/3 |
| y_direction | 3/3 |

Synthetic controls are tiny diagnostics, not independent performance estimates. Several failures remain even with simple values, so difficult decimal subtraction alone does not explain everything.

## Paired endpoint versus calculated-change diagnostic

One additional format was fixed before running90 NEW Training histories, excluding all earlier144 IDs. Each history received both endpoint facts and its calculated end-minus-start value, with the same question, system, greedy non-thinking decoding and32-token budget. There was no further prompt search.

| Family | Endpoint facts | Calculated change |
|---|---:|---:|
| ball_movement | 15/30 (50.00%) | 20/30 (66.67%) |
| player_ball | 0/15 (0.00%) | 0/15 (0.00%) |
| separation | 0/15 (0.00%) | 0/15 (0.00%) |
| x_direction | 5/15 (33.33%) | 5/15 (33.33%) |
| y_direction | 6/15 (40.00%) | 10/15 (66.67%) |

Whole-curriculum heuristic passed: endpoint=False, calculated-change=False.

Calculated change is privileged numerical text evidence derived only from observed frames. It is not an answer label, but it removes the arithmetic step. It will not be inserted into embedding prompts. Success here would not prove that projected movement embeddings or activity classification improve.

## Non-training gradient/memory preflight

Fresh seed42 MLP96→512→2048 (1,100,288 parameters), no learned V1 weights. Real one-player and separate player/Ball inputs produced nonzero gradients into the MLP and each queried vector through frozen Qwen. The original encoder/Qwen remained frozen, all original hashes were preserved, and the fresh initial MLP tensors remained unchanged.

Answer-token-only vocabulary logits matched native masked causal loss within 1.95e-07; all four MLP parameter gradients matched within the predeclared tolerance. A padded mixed1/2-object CPU unit check also passed. Sampled maximum driver allocation was 8.20GB; this is not a continuous peak measurement. Microbatch1 is feasible in these tests.

## Prepared training, not executed

`configs/alignment_v2_player_x_1_7b.json` specifies the first stage: exact600Training/150Validation xQA, fresh seed42 MLP,6fixed epochs/900updates,batch4/micro1,AdamWlr1e-4,wd.01,clip1. No training runner/optimizer was launched; full stage execution remains deferred pending reader/interface review. No two-epoch pilot or reduced-data training took place.

## Interpretation

The current fixed short-answer interface fails the planned reader heuristic. Formatting contributes to distance-generation errors, but poor answer-choice scores and systematic direction/unchanged errors show that formatting is not the only issue. This review is limited to the stated non-thinking greedy protocols; it is not a broad model capability benchmark or a pure model-size comparison. The long-thinking branch, recommended sampling configurations, and4B-Instruct have not been tested here. Further prompt/interface work needs its own fixed protocol and fresh confirmation. Do not begin the prepared MLP run automatically.
