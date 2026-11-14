# Making our basketball study stronger: a plain-English review

Prepared 14 November 2026. This document explains possible next steps. It does not start any experiments.

**Follow-up:** You expressed a preference for both A and B and asked for a third evaluation direction. The proposed combined scope and stopping rule are now in [Final research experiments: A, B, and C](FINAL_RESEARCH_EXPERIMENT_SCOPE_2026_11_14.md). It includes a verified candidate panel of 83 additional real events from the same two Testing games, plus a separate robustness evaluation. This supersedes the one-chosen-comparison recommendation below if the combined scope is accepted; no experiment has started.

Our goal is a clear, well-supported contribution for a **master’s research course**, using our current Apple M4 Pro with 24 GB of memory. We do not need to answer every open question in basketball research to complete this project.

## 1. Our recommendation

Our completed experiments already give us material for a research-course paper. Any additional experiment should answer one clear question.

**Our recommended small addition is a better comparison model without Qwen.** It would keep the offensive team, defensive team, and ball information in separate positions, while also preserving the order of the three time windows.

The question is:

> Does Qwen still help when a simpler replacement receives the same aligned movement information, with the team, ball, and time positions kept separate?

We would test this model with 140 and 565 labeled training clips, using three seeds: 42, 7, and 123. A **seed** controls random choices in a training run. Two label amounts multiplied by three seeds gives **six training runs**. We would use our existing alignment checkpoint, so no new alignment training is needed.

For a more distinct new research question, we could compare alignment training with **correct movement descriptions** against training with **randomly reassigned descriptions**. This tests whether the correct connection between movement and text matters beyond the effects of extra training. It needs one new alignment run and six classification runs.

Claude Opus 5.5 and Codex reviewed these options in two rounds. Claude preferred the cheaper improvement to the no-Qwen comparison. Codex considers correct-versus-random pairing a stronger new scientific question. Both agree that these are optional extensions for the course, rather than an automatic list of experiments we must complete.

## 2. What our model does

Our model takes a short clip of player and ball positions and predicts **pick or handoff**. The data provider’s event records have already selected the event and its time. Our pick category also includes pick-and-pop events under the provider’s definitions.

The current task is:

> “Here is a clip around a recorded event. Is it a pick or a handoff?”

It does not yet answer the broader question:

> “Watch an entire game, find every event, decide when it starts, and identify its type.”

This difference matters when we describe the results.

Our language-based model has four main parts:

1. **Movement encoder:** turns player and ball positions into useful lists of numbers.
2. **Projector, also called the alignment MLP:** converts those lists into inputs Qwen can process. An MLP is a small neural network.
3. **Qwen:** a pretrained language model that processes the converted movement information.
4. **Classifier:** produces the final pick-or-handoff prediction.

A list of numbers representing information is called a **vector** or **embedding**. It is a learned description in numbers. We cannot assume that each number has an obvious meaning such as “distance to the ball.”

During **alignment training**, the projector learns to connect movement information with questions and answers about that movement. An example of the type of question is:

> Question: “How does the ball move during the earlier window?”  
> Target answer: “The ball moves in the positive x direction.”

During alignment, the encoder and Qwen are **frozen**: their learned weights do not change. During our later **joint classification training**, the encoder, projector, and classifier can change, while Qwen remains frozen.

## 3. What comes from the two papers

The similarities are real: we deliberately based our method on these papers.

| Paper | What it already showed | What this means for us |
|---|---|---|
| **NETS** | A model can learn from predicting basketball movement before learning to classify activities. It also combines player information within each team. | Movement pretraining and team pooling are existing ideas. We should acknowledge their source. |
| **SensorLLM** | Generated movement descriptions can train a connection between numerical sensor data and a frozen language model. A classifier can then use the resulting representation. | Our alignment-then-classification approach adapts an existing method to basketball trajectories. |
| **SensorLLM’s alignment comparison** | The authors compare models with and without alignment training. | Our aligned-versus-unaligned comparison extends this question to our basketball setting. |

NETS uses 632 NBA games, automatically generated **weak labels**, and 1,800 manually labeled clips. Weak labels can contain mistakes. Its activity task includes pick-and-roll, handoff, and an “other” category. Our smaller, two-category experiment does not reproduce the complete published task or its strongest training procedure. This is why we call our baseline **NETS-style**.

SensorLLM evaluates five wearable-sensor datasets with different activity categories. Its time-series encoder stays frozen; our encoder can change during joint classification training. SensorLLM also discusses future directions such as generating activity answers directly or recognizing unfamiliar categories. Those are possibilities, not abilities our model has already demonstrated.

Relevant locations in the supplied PDFs:

- NETS: pages 3–5, sections 3.2–4.2 and Figures 2–5; page 7, Tables 3–5.
- SensorLLM v4: pages 3–5, sections 3.1–3.3 and Figure 2; page 7, Table 3; page 9, section 7.

### What can be our contribution?

A research contribution can be a careful answer to a question that remains uncertain in a particular setting. It does not require inventing every part of the model.

For example, we can investigate whether the benefits reported for wearable sensors also appear in multi-player basketball data, how those benefits change with fewer activity labels, and which parts of the model matter.

We can also identify a useful limitation. If a simpler model performs similarly, that helps explain when the larger language model is worth using. A clear negative result can still contribute knowledge.

## 4. What we have already found

The main model comparisons and their saved-prediction checks are complete. We have already tested models with and without alignment, models with and without Qwen, and a larger QA training set. These should not be listed as experiments we still need to run.

### What balanced accuracy means

Our main score is **balanced accuracy**. It gives picks and handoffs equal importance, even though there are more picks in our dataset.

For an invented example, suppose a model correctly identifies 90% of the real picks and 70% of the real handoffs. Its balanced accuracy is their average:

**(90% + 70%) / 2 = 80%.**

Ordinary accuracy counts every clip equally. A model can have high ordinary accuracy by doing well on the more common class while missing many handoffs.

### Results with all 565 training clips

Each score below is the average of three classifier runs.

| Model | Validation score | Testing score |
|---|---:|---:|
| NETS-style | 80.19% | 76.51% |
| Alignment + Qwen | 80.16% | 87.99% |
| No alignment + Qwen | 77.17% | 82.89% |
| Alignment + averaging replacement for Qwen | 77.60% | 75.05% |
| No alignment + averaging replacement for Qwen | 79.91% | 75.41% |

**Validation** data help choose which saved version of a model to keep. **Testing** data are then used to report performance. However, we have already examined Testing results during development and used them in our investigations. We must disclose this: Testing is not a completely untouched final examination.

The table shows that:

- With Qwen, alignment improves the full-data mean score by 2.99 percentage points on Validation and 5.10 points on Testing.
- With the current averaging replacement, alignment does not improve that mean score. The differences are -2.31 and -0.36 points.
- Alignment + Qwen and NETS-style have almost the same Validation score, while the Qwen model has a higher Testing score.

In research language, this suggests an **interaction**: the effect of alignment depends on which model comes after the projector. The difference between those alignment effects is 5.30 points on Validation and 5.46 on Testing. This describes our observations; it does not prove the result will hold in new games. At 58 training labels, this interaction is negative in both sets, so it is not universal across label amounts.

### Why individual games matter

| Game | Set | Handoffs | Alignment + Qwen | NETS-style | Qwen minus NETS |
|---|---|---:|---:|---:|---:|
| 179612 | Validation | 27 | 82.64% | 87.99% | -5.35 points |
| 184439 | Validation | 22 | 78.25% | 71.54% | +6.71 points |
| 188630 | Testing | 15 | 84.44% | 72.00% | +12.44 points |
| 191313 | Testing | 8 | 93.54% | 84.58% | +8.96 points |

Our model does better in three of these four games and worse in one. This shows variation between games. It does not by itself prove statistical significance or overfitting. **Overfitting** means learning patterns that work on familiar data but do not generalize well to new data.

Small handoff counts make the scores sensitive. Across both Testing games, correctly identifying one additional handoff changes balanced accuracy by about **2.17 points**, if pick predictions stay the same. In the game with eight handoffs, one additional correct handoff changes that game’s score by **6.25 points**.

Three seeds are training repeats, not three new datasets or three independent alignment experiments. At smaller label amounts, they also affect which training clips are selected. We cannot combine Validation and Testing and call them four equally independent test games, because Validation helped select the models.

### More QA did not consistently improve classification

We already compared alignment with 3,000 and 5,400 questions and answers. Classification changes were mixed.

The larger experiment changed the amount of movement data, question exposure, and computing work together. Its score difference cannot tell us how much random variation to expect from repeating the exact same experiment.

### Good classification does not guarantee good explanations

The original B alignment model answered only 1.20% of G3 temporal questions fully correctly under both recorded automatic scoring methods. G3 questions ask for several facts across earlier, middle, and later windows. Its partial-fact score, called claim F1, was 36.60%; that is a different measure from full-answer accuracy.

For an invented example, an answer might correctly describe the earlier and middle windows but get the later window wrong. It would fail the fully correct answer check despite containing some correct facts. Automatic scoring can also miss valid alternative wording.

The lesson is that **a useful pick-or-handoff classifier is not automatically a reliable explanation generator**. The weak answer score also does not prove that the internal vectors contain no useful movement information.

Sources: [component results](QWEN_ALIGNMENT_COMPONENT_RESULTS.md), [joint comparison](THREE_BALL_JOINT_COMPARISON.md), [larger-QA results](EXPANDED5400_CLASSIFICATION_RESULTS.md), [alignment results](V2_TEMPORAL_TEAM_TRAINING_RESULTS.md), and [embedding review](EMBEDDING_RELATIONSHIP_REVIEW.md).

## 5. Direction A: improve the comparison without Qwen

**This is our recommended small addition.** It addresses a specific limitation in the current comparison.

### The issue with averaging

For each clip, our model produces information about the offensive team, defensive team, and ball in three overlapping time windows: earlier, middle, and later. That gives **nine vectors in total**.

Our current replacement for Qwen averages projected vectors together. Qwen receives them in separate named positions. Averaging can make it harder for the classifier to distinguish which group contributed which information.

Consider a simplified example with one number per group. These are invented numbers, not actual model outputs:

| Situation | Offense | Defense | Ball | Average |
|---|---:|---:|---:|---:|
| A | 2 | 5 | 8 | 5 |
| B | 8 | 5 | 2 | 5 |

The average is the same, even though offense and ball have exchanged values. Keeping the ordered list would preserve that difference.

Our real vectors are more complex and can contain clues about their roles within their values. We should therefore say that averaging removes the **separate group positions**, rather than claim that it erases all role information. The current replacement also preserves information about the order of time windows; the issue is specifically how it combines groups within them.

NETS-style already keeps team and ball positions separate. This proposed experiment adds a different check: keep our **aligned projector**, then remove Qwen without averaging the projector outputs together.

### The proposed experiment

1. Use the same original encoder and aligned projector as the Qwen model.
2. Keep all nine projector outputs in their fixed group and time order.
3. Join them into one long list. This operation is called **concatenation**.
4. Give that list directly to a simple pick-or-handoff classifier.

We would train this version at 140 and 565 labels with three seeds: six runs. The encoder, projector, and classifier would learn under the same general rules as the existing joint comparisons. Each run would start from the original checkpoints, not a model already trained on all activity labels.

### What the result could tell us

- **If it performs similarly to Qwen:** a simpler model may account for much of the benefit. The extra Qwen computation may offer less value than the current averaging comparison suggests.
- **If it remains below Qwen:** that strengthens evidence for Qwen relative to this particular alternative. It still does not prove that language understanding caused the difference.
- **If results vary:** we report that variation across games and seeds rather than choose the most favorable result.

Similar scores alone do not prove two methods are equivalent. Establishing equivalence requires a planned definition of how small a difference is acceptable and enough evidence to assess it.

Implementation details to preserve: nine outputs contain 9 x 2,048 = 18,432 features. The new linear classifier would have 36,866 parameters, compared with 12,290 in the Qwen classifier. That difference must be reported. Feature scaling must use only the selected training clips. Keeping the same penalty on classifier weights does not guarantee the same effective constraint when the input size changes. This is a stronger alternative comparison, not a perfectly equal-size experiment.

## 6. Direction B: test whether correct movement–text pairing matters

**This is a more distinct new research question, but it needs additional alignment training.**

Our aligned model received movement-QA training; the unaligned model did not. A gain could come from learning the correct connection between movement and text. It could also come partly from other effects of the extra training, such as changing the projector’s starting weights for classification.

A comparison trained with randomly reassigned answers would help separate these possibilities.

### A concrete example

Suppose clip A’s ball moves right and clip B’s ball moves left.

- Correct pairing gives clip A a description of clip A’s movement.
- Random pairing gives clip A an answer taken from another compatible movement question. It could describe a different movement.

We would shuffle answers within compatible question types, so a ball-direction question still receives a ball-direction answer. Keep the same questions, movement clips, answer counts, training duration, and settings. Change which clip is paired with which answer.

The reassignment should be fixed before training and kept the same across passes. Each donor answer should come from a different movement history. Some randomly assigned answers may still happen to be correct; that is acceptable and should be counted. Deliberately forcing every answer to be wrong could create a different, learnable task, such as always teaching the opposite direction.

### What we would train

Start from the exact checkpoint used before our original B group-QA stage. Repeat that group stage with the same 3,000 examples and four passes, but with reassigned answers. Then run six classification fits: two label amounts multiplied by three seeds. Compare them with the existing correct-pairing references using the same training and model-selection rules.

The starting checkpoint already learned from earlier individual-movement questions. This experiment would therefore test correct pairing in the **additional group-QA stage**, not the value of the entire alignment history. Testing all earlier stages would be a larger project.

### What the result could tell us

- **Correct pairing performs better:** evidence that correctly connecting trajectories and group-movement answers helps this pipeline.
- **Little or no clear difference:** we have not established a benefit from correct pairing in this additional stage with the evidence available.

Neither result proves that natural language is uniquely necessary. A future comparison could teach the same facts as numerical or category targets without language. A small difference also does not prove the mechanisms are identical or that Qwen ignores movement.

This would test two label amounts, rather than replace our completed five-point label-efficiency curve.

## 7. Direction C: teach more local basketball relationships

Our current questions include team-centre movement, team spread, and ball movement. A more basketball-specific direction would ask whether **nearby ball–player relationships** are more useful for classification.

Examples include:

- How far is the ball from the two nearest offensive players?
- Do those distances increase or decrease?
- Is the nearest offensive player the same person across the observed windows?

These facts can be calculated from coordinates. However, “nearest player changed” does not necessarily mean “a handoff occurred.” It could happen during a pass or because tracking is imperfect. Distance alone does not verify possession, contact, or a screen.

A fair comparison would keep the amount of movement data, question exposure, starting checkpoint, and classification procedure matched. If we also changed the architecture, we would need to separate that change from the new questions.

This needs a new question dataset, careful answer checks, alignment, and classification. It is a larger alternative project. If it fails to improve results, the conclusion concerns the questions we tested, not the importance of basketball interactions in general. Existing embedding investigations motivate this direction but do not prove the current model lacks this information.

## 8. Improvements to the evidence and reporting

These can strengthen the paper even without another large model experiment.

### Count all the activity labels used

At every training-label amount, we also use 184 labeled Validation clips to select the saved model.

| Training labels | Validation labels for selection | Total labeled clips for training and selection |
|---:|---:|---:|
| 28 | 184 | 212 |
| 140 | 184 | 324 |
| 565 | 184 | 749 |

We should explain “28 training labels” clearly, rather than describe the whole procedure as needing only 28 labeled clips. Generated QA, trajectory pretraining, and Qwen’s external pretraining are additional resources to report separately.

Training for a fixed number of passes could reduce the need for activity labels to choose the stopping point in a new experiment. It would not undo earlier encoder selection or our previous development work on these games.

### Include simpler comparisons fairly

A small model using calculated distances, speeds, and team spread can show how far straightforward basketball geometry takes us. It needs the same observed time window, training clips, training-only feature scaling, and a clearly reported selection budget. An earlier geometry result from a different setup cannot automatically count as a fair win or loss against the current model.

### Check labels without looking at predictions first

An independent review could ask whether the provider’s event labels agree with a knowledgeable human’s judgment. Select clips by game and provider class before examining predictions, and include ambiguous cases. Ideally, use a second reviewer and original video where available.

Tracking animations alone have limits, especially when ball positions are inferred. Keep the original labels and report disagreements separately. Reporting scores only on the easy clips where everyone agrees would change the task and could make results look better than they are.

### Explain both the score and the mistakes

Keep balanced accuracy as the main measure. Also report:

- **Recall:** how many real events of each type we find.
- **Precision:** how many predictions of each type are correct.
- **F1:** a score combining precision and recall.
- **Macro F1:** the average of the two class F1 scores.
- Class counts, individual-game results, and differences between matching seed runs.

For example, a model can find more real handoffs while also incorrectly calling more picks handoffs. Recall improves, but precision can fall. We should show both effects.

## 9. New games and detecting events throughout a game

Additional compatible games would give stronger evidence about performance on new data. However, our earlier audited search found no extra public SkillCorner basketball games beyond the ten we use. A provider request was prepared but never sent. See [new-game feasibility](NEW_GAME_TESTING_FEASIBILITY.md).

We cannot rename an existing training game as an unseen test game. In a proper game-held-out study, that game must be excluded from movement pretraining, alignment, classification training, and model selection. Refitting only the last classifier would not be enough.

Adding an “other” class would move us toward recognizing activities in less restricted clips. However, no recorded provider event does not automatically mean “no relevant action occurred.” Such clips need a clear labeling policy.

These are broader directions, not automatic requirements for this research course.

## 10. Other research to acknowledge

We checked some related work beyond the two source papers:

- [Are Language Models Actually Useful for Time Series Forecasting?](https://arxiv.org/abs/2406.16964) tests removing or replacing language models in forecasting.
- [Understanding Why Large Language Models Can Be Ineffective in Time Series Analysis](https://arxiv.org/abs/2410.12326) examines alignment and simpler or randomly initialized alternatives in time-series tasks.
- [TrajSV](https://arxiv.org/abs/2508.11569) studies sports trajectory representations, visual information, retrieval, action spotting, and captioning.
- [Learning Group Interactions and Semantic Intentions for Multi-Object Trajectory Prediction](https://arxiv.org/abs/2412.15673) studies group interactions and describes human tactic annotations. At our check, its [official repository](https://github.com/aurora-xin/Group2Int-trajectory) still listed the extended dataset release as TODO. Compatible pick/handoff data were not verified.
- [Towards Comprehensive Basketball Understanding](https://arxiv.org/abs/2608.23435) studies basketball questions across text, images, and video, using combinations of specialized tools.

These papers help place our question in the wider research area. Their results do not settle our basketball experiment. Our limited search also does not establish that nobody has tried our exact idea. We should avoid a broad “first language model for basketball” claim.

## 11. A practical stopping point

A useful central question for the course is:

> When does movement-to-language training help classify picks and handoffs with limited activity labels, and how much of the benefit remains when we use a simpler model?

A possible paper title is:

**Movement-Language Alignment for Basketball Event Classification: Label Budgets, Component Effects, and Limits**

If we choose the shuffled-answer experiment, the narrower question becomes:

> Does pairing basketball movement with its correct group description help classification more than the same amount of training on randomly reassigned descriptions?

Before any new run, write down the question, model, training rules, scores, and how each possible outcome will be interpreted. Preserve existing references. Report both chosen label amounts and all three seeds, including negative results. Winning on three games out of four is a description, not a statistical test.

**Our recommended stopping point is one chosen comparison, its checks, and an honest write-up.** If it improves accuracy, explain where and by how much. If it does not, explain what that tells us about the proposed benefit. We should not keep adding models until one produces a more attractive number.

### Computing time

The completed 45-fit component study took 5.16 hours, but mixed Qwen and no-Qwen conditions. It does not give an exact duration for the proposed six runs. The no-Qwen comparison should be lighter than repeating the full study, but its speed must be measured first.

For shuffled QA, an earlier speed of 0.469 seconds per example gives about 1.56 hours for 3,000 QA examples over four passes. That excludes validation, answer generation, classification, and checking the results. It is a planning estimate, not a promised completion time. This review imposes no new 12-hour deadline; earlier limits applied to their specific experiments.

### Records behind this review

Numerical summaries were calculated from saved results, without new model inference or training. They and the source-file hash are in [saved_result_analysis.json](outputs/research/research-directions-2026-11-14/saved_result_analysis.json). A hash is a digital fingerprint used to check that a file has not changed.

The two independent Claude review drafts are archived in `outputs/research/research-directions-2026-11-14/`. They have caveats because some initial interpretations were corrected here. In particular: the 5,400-QA comparison does not measure random noise; fixed training schedules do not create untouched data; similar scores do not prove equivalence; and shuffled QA alone cannot isolate the unique contribution of natural-language meaning.

This edit changes the explanation only. The experiment sources and original model files are unchanged.
