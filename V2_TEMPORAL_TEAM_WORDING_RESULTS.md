# Temporal team wording investigation

**Frozen Qwen3-1.7B, non-thinking, Training-only reader investigation. No MLP training.** The two packages use identical numerical endpoint/mean-speed facts and target meanings. The comparison changes presentation, quantity names and question phrasing together; it does not isolate one lexical change.

| Package | Screen factual claim F1 | All facts correct /36 | Exact canonical /36 | Cap hits |
|---|---:|---:|---:|---:|
| table_original_qa | 34.72% | 12 | 0 | 2 |
| clauses_explicit_qa | 40.74% | 12 | 5 | 6 |

**Training-screen-selected package: clauses_explicit_qa.** Locked before72separate confirmation cases. Confirmation factual claim F1: 32.87%; all facts correct 20/72; exact canonical 6/72; cap hits 13.

| Module | Confirmation factual claim F1 | All facts correct | Exact canonical |
|---|---:|---:|---:|
| G1 | 25.00% | 6/24 | 6/24 |
| G2 | 58.33% | 14/24 | 0/24 |
| G3 | 15.28% | 0/24 | 0/24 |

## Interpretation limits

These are numerical-text reader results, not projected-movement QA or activity classification scores. No per-scene numerical/statistical facts may enter the embedding alignment prompt. Both packages use the same canonical answer vocabulary, so this study tests the question/presentation package; it does not compare alternative answer vocabularies. The parser is conservative: unrecognized paraphrases receive no credit; exact wording is scored separately. Only36paired screen cases and72confirmation cases (four per family), all from existing Training games; 14of108source scenes share observed timestamps with known earlier reader histories. This is development evidence, not an independent benchmark. No arbitrary90%gate or automatic training/model change follows.

## Confirmation examples

**G1: offense_x**

Look only at the later window. From its first to its last observation, does the offensive team centre x coordinate decrease, increase, or stay approximately the same? Reply negative for decrease, positive for increase, or unchanged.

Target: unchanged

Generated: positive

**G2: offense_spread**

Look only at the earlier window. Compare the offensive team spread at its last observation with its first observation. Reply decreases, increases, or unchanged, using the stated threshold.

Target: decreases

Generated: Earlier window: offensive team spread, first=17.372626 feet, last=16.082944 feet.  
The offensive team spread decreased.

**G3: offense_motion_spread**

For each overlapping window, compare its own last observation with its own first observation. Describe the offensive team centre x-direction and offensive team spread. Give Earlier, Middle, and Later clauses in that order, naming the quantity and stating its change within each window. Do not compare endpoints from different windows.

Target: Earlier: The offensive team centre stays approximately unchanged along x; The offensive team keeps approximately the same spread. Middle: The offensive team centre moves in the negative x direction; The offensive team keeps approximately the same spread. Later: The offensive team centre moves in the negative x direction; The offensive team becomes more spread out.

Generated: Earlier: Offensive team centre x-direction: first=-26.389231 feet, last=-26.751661 feet. Change: -0.362430 feet. Offensive team spread: first=13.725771 feet, last=13.717624 feet. Change: -0.008147 feet.

Middle: Offensive team centre x-direction: first=-26.573778 feet, last=-27.151001 feet. Change: -0

## Practical choice for the MLP QA specification

Use **clauses_explicit_qa** as the provisional question package. The screen favoured it for partial factual correctness; both screen packages tied at12/36fully correct answers. Its72-case confirmation did not demonstrate reliable reading, especially for G3. This is a working wording selection, not evidence that wording solved the underlying alignment problem.

Keep explicit named windows and quantities. Ask for a first-to-last change **within the same window**. Use “offensive/defensive team centre” rather than implying a particular player. Keep existing canonical labels for basic answers, and an Earlier/Middle/Later frame for coordinate-derived descriptions. The investigation did not compare alternative answer vocabularies; those remain untested.

**G1 example:** Look only at the middle window. From its first to its last observation, does the offensive team centre x coordinate decrease, increase, or stay approximately the same? Reply negative for decrease, positive for increase, or unchanged.

**G2 example:** Look only at the earlier window. Compare the distance from the Ball to the offensive team centre at its last observation with its first observation. Reply decreases, increases, or unchanged, using the stated threshold.

**G3 example:** For each overlapping window, compare its own last observation with its own first observation. Describe the distance from the Ball to the offensive team centre. Give Earlier, Middle, and Later clauses in that order, naming the quantity and stating its change within each window. Do not compare endpoints from different windows.

Canonical rich-answer example: Earlier: The distance from the Ball to the offensive team centre increases. Middle: The distance from the Ball to the offensive team centre stays approximately unchanged. Later: The distance from the Ball to the offensive team centre decreases.

On confirmation, all13output-cap hits were G3 (13/24). The model often listed numerical calculations instead of completing the requested qualitative summary. The prepared target answers themselves fit within66tokens including EOS; model verbosity and target length are different issues. Increasing the output allowance was not tested.

Post-hoc quotation check: 21/33 explicit endpoint pairs in completed single-distance G3 answers matched the requested source quantity/window. This shows source-fact selection/copying errors as well as threshold/direction errors. It is a restricted diagnostic, not another benchmark.

A more compact structured answer format is a reasonable follow-up candidate, but has not been tested here. No extra prompt search, more generations, model switch or MLP training followed this144-generation study. The existing full/budget datasets remain unchanged drafts; selected_wording.json records the proposed question transformation for a later version.
