# Per-class Testing results: frozen original-model comparison

Mean over seeds42/7/123. Same178Testing scenes in every fit:155picks/23handoffs. Encoder, MLP and Qwen are frozen; only classifier heads train. Budgets refer to28/58/140/281/565Training labels. Validation selects checkpoints; Testing was previously disclosed development data. All scores below are percentages; SD is in percentage points. Per-class F1/precision are means of per-seed values, not recomputed from pooled repeated scenes.

Balanced accuracy=(pick recall+handoff recall)/2. MacroF1=(pickF1+handoffF1)/2. Recall measures how many true class examples are found; precision measures how many predictions of that class are correct; F1 combines precision and recall.

| Budget | Model | Pick recall | Handoff recall | Balanced accuracy | Ordinary accuracy | MacroF1 |
|---|---|---:|---:|---:|---:|---:|
|5%|NETS-style|73.76|37.68|55.72|69.10|52.33|
|5%|Previous single|57.85|63.77|60.81|58.61|49.53|
|5%|Three Ball|71.40|55.07|63.24|69.29|56.04|
|10%|NETS-style|86.88|33.33|60.11|79.96|59.26|
|10%|Previous single|61.29|66.67|63.98|61.99|52.46|
|10%|Three Ball|60.65|68.12|64.38|61.61|52.59|
|25%|NETS-style|86.24|43.48|64.86|80.71|62.74|
|25%|Previous single|67.96|72.46|70.21|68.54|58.37|
|25%|Three Ball|74.19|73.91|74.05|74.16|62.85|
|50%|NETS-style|85.38|63.77|74.57|82.58|69.37|
|50%|Previous single|61.72|79.71|70.72|64.04|55.68|
|50%|Three Ball|72.69|84.06|78.37|74.16|64.52|
|100%|NETS-style|90.54|66.67|78.60|87.45|75.23|
|100%|Previous single|76.34|79.71|78.03|76.78|66.06|
|100%|Three Ball|79.35|91.30|85.33|80.90|71.57|

## Precision and F1 for both classes

| Budget | Model | Pick precision | PickF1 | Handoff precision | HandoffF1 | BACC SD |
|---|---|---:|---:|---:|---:|---:|
|5%|NETS-style|88.82|80.47|18.00|24.19|4.27|
|5%|Previous single|91.66|70.67|18.35|28.38|3.18|
|5%|Three Ball|91.48|79.94|23.28|32.15|5.94|
|10%|NETS-style|89.78|88.26|28.48|30.26|5.32|
|10%|Previous single|92.54|73.55|20.63|31.37|1.44|
|10%|Three Ball|92.59|73.04|21.20|32.15|7.63|
|25%|NETS-style|91.14|88.57|32.72|36.91|6.91|
|25%|Previous single|94.23|78.82|25.80|37.91|6.26|
|25%|Three Ball|95.08|83.33|29.72|42.36|5.40|
|50%|NETS-style|94.08|89.42|40.96|49.32|6.27|
|50%|Previous single|95.36|74.92|23.62|36.43|0.28|
|50%|Three Ball|96.87|82.89|32.03|46.15|2.90|
|100%|NETS-style|94.83|92.62|51.28|57.84|4.68|
|100%|Previous single|96.21|85.13|33.32|46.99|2.61|
|100%|Three Ball|98.42|87.85|39.70|55.29|1.33|

## Claim supported by these results

The three-Ball readout outperformed our matched frozen-model NETS-style baseline on mean Testing balanced accuracy at each of the five evaluated Training-label budgets. At100%, the difference is+6.73points (85.33vs78.60), with all three paired seeds positive. This is an empirical win on the predeclared primary metric in this development experiment.

It is not higher on all metrics: full-data pick recall79.35vs90.54, ordinary accuracy80.90vs87.45 and macroF171.57vs75.23 favorNETS. Three-Ball detects91.30%ofhandoffs vs66.67%, but its handoff precision39.70vs51.28 is lower, reflecting more false handoff alarms. Relative to the previous single-output model, the three-Ball readout improves full-data recall for both classes and ordinary accuracy/macroF1.

The baseline here freezes its encoder. The earlier jointly adapted NETS-style/ours models are separately reported inTHREE_BALL_CLASSIFICATION_COMPARISON.md; publishedNETS, a different task/dataset and an isolated causal language-alignment benefit are not established comparisons. Three classifier seeds share twoTesting games and23handoffs; they do not provide three independent test sets. One handoff changes a single fit'sBACC by2.17points. At10%the mean gain over the previous readout is only0.40points and seed variation is substantial.
