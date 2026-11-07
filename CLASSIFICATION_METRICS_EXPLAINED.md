# Understanding our classification scores

The figures here explain the **earlier classifier-only three-Ball result**, before the newly authorized joint fine-tuning. They are not results of the new training run.

Our Testing set has 155 picks and 23 handoffs. The following whole-number illustration matches the mean confusion counts of the three full-data classifier seeds:

| Actual play | Predicted pick | Predicted handoff |
|---|---:|---:|
| Pick (155) | 123 correct | 32 false handoff alarms |
| Handoff (23) | 2 missed handoffs | 21 correct |

**Handoff recall is about 91%.** We found 21 of the 23 real handoffs. It measures how many real handoffs we missed.

**Handoff precision is about 40%.** We called 53 plays handoffs, but only 21 of them were actual handoffs. The other 32 were picks. It measures the reliability of a handoff prediction.

**Handoff F1 is about 55%.** It combines recall and precision, penalizing both missed handoffs and false handoff alarms. Its formula is `2 × correct handoffs / (2 × correct handoffs + false handoff alarms + missed handoffs)`: here `42 / (42 + 32 + 2) = 55.3%`. Finding most handoffs is insufficient for high F1 if many predictions are false alarms. Published per-seed F1 values are averaged separately; computing F1 from mean counts can differ slightly.

**Pick recall is about 79%.** We recognized 123 of the 155 actual picks.

**Balanced accuracy is about 85%.** It gives the two classes equal importance by averaging pick recall and handoff recall: `(79.4% + 91.3%) / 2`. It does not equal the percentage of all scenes classified correctly.

**Ordinary accuracy is about 81%.** There are 144 correct scenes out of 178. Since most scenes are picks, ordinary accuracy strongly reflects pick performance. Always predicting pick would score 87.1% ordinary accuracy and 50% balanced accuracy.

**Macro F1 averages pick F1 and handoff F1.** A handoff F1 of 55% and a macro F1 of 72% describe different summaries; the latter includes pick predictions too.

In the matched frozen-model experiment, our three-Ball model found more handoffs than NETS-style, while NETS-style recognized more picks and had fewer false handoff alarms. Consequently our balanced accuracy was higher, but NETS-style's ordinary accuracy and macro F1 were higher. Both comparisons are valid; they describe different error trade-offs.

The new joint experiment fine-tunes the encoder, alignment MLP and classifier through the three-Ball output while Qwen remains frozen. It uses the same Training budgets, seeds and Validation-based checkpoint policy as the earlier NETS/single-output joint study. Balanced accuracy remains the predeclared selection metric, and recall, precision and F1 will also be reported for both classes. Joint training may change this trade-off; no improvement is guaranteed before its results exist.
