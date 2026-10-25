# Quick projector-only alignment pilot

This page records the explicitly authorized first alignment training on 24 October
2026. It is a small optimization check, not a completed language-alignment study.
Results are saved in `outputs/alignment/alignment-pilot-2026-10-24/results.json`.
Notebook section 22 reads this report without running training.

## Data and answers

Use two evenly spaced H10 histories from each of the six existing Training games
(12 histories), and four from each of two Validation games (eight histories).
Each history supplies ten observed x/y positions for eleven objects over 1.08 s.
No Testing source file is read. Whole games remain separate across partitions.
Three questions share each scene: one individual movement description, one
opponent pair's endpoint separation change, and one player–ball separation change.
Thus 36 Training and 24 Validation QA records represent 12 and eight movements,
respectively; they are not 60 independent movements. Individual slots rotate
through all eleven objects in Training; every QA receives all eleven vectors.
No tactic annotations or future positions generate answers.

`src/data/alignment_text.py` calculates net displacement, sampled planar path
length and endpoint distances. Draft rules use 0.5 ft endpoint tolerance and 1.5
axis dominance. Moving mainly toward the attacking end means negative x dominates
absolute y displacement. Small net displacement is described as ending near the
start, never as proof of standing still: an object could move out and return.
Rounded path length appears only in text. Endpoint closer/farther statements do
not claim uninterrupted convergence/divergence or possession. These are provisional
pilot rules and sampling ratios, not validated basketball annotation standards.

## What the training code does

`src/training/alignment.py` first checks explicit authorization and verifies the
saved encoder and pair-manifest hashes. It selects histories without consulting
labels and computes frozen epoch-277 context features `[windows,11,96]` once.
The shared projector maps each vector through 96→512→1024 with GELU activation.
Object marker text binds these vectors to A1–A5, D1–D5 and Ball in Qwen's official
non-thinking chat template. There is no team pooling.

The Qwen3-0.6B weights and movement encoder remain frozen. Qwen still calculates
how its output depends on its input vectors, allowing gradients to reach the
projector. Only the projector's 574,976 parameters belong to AdamW. Learning rate
is 0.0001, weight decay 0.01 and gradient clipping limit 1.0. One question per step,
36 steps per epoch, three predefined epochs: 108 updates. This is deliberately
small. No Validation early stopping, hyperparameter search or checkpoint selection
is performed; the final third epoch is saved. It is not described as the best model.

Loss is mean answer-token negative log likelihood, including end-of-answer.
Prefix labels are -100 so their tokens receive no direct loss; they remain visible
through attention. Causal shifting means each position predicts the next token.
Teacher forcing supplies earlier correct answer tokens during loss calculation.
Reported losses are weighted by supervised token count, rather than treating a
short and long answer as equal-sized token sets. Generation examples supply only
the scene/question prefix, with no correct answer words.

A finite nonzero gradient, changed values in all four projector parameter tensors,
unchanged frozen LLM parameter versions/no gradients and unchanged encoder artifact
provide checks that the intended weights actually trained. Checkpoints contain the
initial and final projector, optimizer state, configuration and source provenance;
the base LLM and encoder are kept separately. The saved files are local and ignored
by Git. Restoring the connector needs the same LLM revision and encoder.

## Reading the experiment

Compare initial random-projector and final losses on the same fixed records.
Training loss measures fitting these examples; separate-game Validation loss checks
whether the change also helps these unseen histories. Lower Validation loss is
encouraging, but this tiny sample cannot establish broad generalization.

Swapped Validation uses the next selected scene cyclically while retaining the
original question/target. Zero Validation replaces context features with zeros
before the learned projector; its biases can still produce nonzero vectors.
Matched versus swapped is the stronger check of whether the correct scene matters.
Zero features are an artificial input outside the usual distribution. These checks
are descriptive, not a significance test. A better matched score alone does not
establish correct spatial relationships or tactical understanding.

Six greedy before/after answers come from the first selected scene in each
partition, covering the three question types. They are fixed illustrations, not an
accuracy benchmark. Inspect factual mistakes as well as improved phrasing.

## Actual results and interpretation

Completed in 70.34 seconds on MPS, seed 42. Final third-epoch checkpoint:
`outputs/checkpoints/alignment/alignment-pilot-2026-10-24/last.pt`.

| Condition | Initial loss | Final loss |
|---|---:|---:|
| Training, correct scene | 2.2705 | 1.1868 |
| Validation, correct scene | 2.3821 | 1.6346 |
| Validation, swapped scene | 2.3625 | 1.6142 |
| Validation, zero features | 2.3787 | 2.2830 |

Training loss decreased 47.7%; Validation loss decreased 31.4%. All four projector
parameter tensors changed, with L2 changes 0.2553, 0.02584, 0.8648 and 0.03714.
The first pre-clipping gradient norm was 43.95; clipping limited updates as intended.
All frozen-backbone checks passed. No Testing evaluation occurred.

**Actual optimization happened, but factual movement-to-language translation is
not established.** Swapped scenes slightly outperform matched scenes here
(1.6142 versus 1.6346): this pilot does not demonstrate that the correct movement
content drives the answer. Zero features are substantially worse after training,
which shows sensitivity to real-feature input versus zeros, but cannot rescue
that conclusion: typical feature statistics or generic answer conditioning may
explain the difference without correct scene semantics.

None of the six fixed generated illustrations exactly matched its target. More
importantly, the answers remain factually unreliable. For example, the Validation
individual target says A1 moved toward the attacking end about five feet; the
trained answer says 'toward the center of the field'. A relationship target says
A1 and D2 became closer; the output says they 'separated by 1 unit'. These outputs
are not usable movement descriptions yet. Teacher-forced loss improvement does
not imply correct free generation.

The tiny sample is also unbalanced: ten of twelve Training opponent questions
have 'farther apart' targets. Questions rotate through slots but do not balance
answers. One draft target uses the grammatical form 'about 1 feet'; preserve it
in this completed run's provenance and fix singular wording in any later corpus
version. These limitations argue for reviewing targets, coverage and a balanced
larger pilot with scene-sensitivity evaluation before a large run. No additional
training was performed to tune this report. The checkpoint is a saved diagnostic
artifact, not a validated production connector or a selected best alignment model.

## How to inspect or run later

Read notebook section 22 or the saved JSON; neither starts training. The explicit
command is `.venv/bin/python -m src.training.alignment --train`. Existing run names
cannot be overwritten. A subsequent run needs its own configuration/name and
explicit authorization; no automatic continuation or full-dataset job is queued.
The 22 existing/focused unit checks passed before this real run, including QA
calculation boundaries, return-to-start wording, selection partition restrictions,
explicit training opt-in and the existing prompt/gradient interface checks.

Notebook static and full HTML execution checks passed after adding section22.
The training process completed and exited; the notebook server only displays results.
