# Alignment and Qwen component comparison

New Training/Validation fits: 45/45. Testing fits: 45/45. Existing15aligned-Qwen and15NETS fits are reused, never retrained.

All conditions jointly train encoder/MLP/head under the same label-budget/selection policy; Qwen remains frozen. Aligned = inherited individual+3000groupQA B checkpoint. Unaligned = one fixed seed42freshMLP, no movement-QA pretraining. The no-Qwen readout concatenates projected prefix means over3/6/9vectors,6144dimensions; all nine groups have gradient paths. Same6144linearhead. This is a Qwen-pathway versus specified pooling comparison, not isolated language semantics or equal frozen compute. Bypass phases keep Qwen resident in this shared runner but do not forward through it; driver allocation is not standalone deployment memory.

565Training/184Validation/178Testing scenes,6/2/2games. All184Validation labels select every budget and are additional annotation cost. Testing has been inspected during development, including23handoffs. Seeds are classifier/subset/shuffle variations, not new games or independent pretraining replicates. No Testing fitting/calibration/selection. All45new selections locked together before Testing. Same optimizer/max30epochs/patience8; this compares transfer under inherited adaptation rules, not separately tuned architecture optima.

## Validation: balanced_accuracy, mean ± sample SD (%)

| Training scenes |NETS-style|Aligned + Qwen|Unaligned + Qwen|Aligned, no Qwen|Unaligned, no Qwen|
|---:|---:|---:|---:|---:|---:|
|28|60.41 ± 4.02|64.10 ± 4.23|62.10 ± 5.74|63.38 ± 1.96|63.46 ± 1.15|
|58|62.04 ± 3.40|64.24 ± 1.49|66.53 ± 7.86|65.20 ± 1.35|63.75 ± 3.26|
|140|66.90 ± 2.87|70.86 ± 5.13|67.58 ± 1.81|70.12 ± 3.84|69.72 ± 2.25|
|281|74.67 ± 1.17|75.09 ± 1.35|73.62 ± 1.39|76.67 ± 1.57|76.03 ± 2.46|
|565|80.19 ± 1.58|80.16 ± 1.41|77.17 ± 0.28|77.60 ± 2.42|79.91 ± 3.20|

## Validation: macro_f1, mean ± sample SD (%)

| Training scenes |NETS-style|Aligned + Qwen|Unaligned + Qwen|Aligned, no Qwen|Unaligned, no Qwen|
|---:|---:|---:|---:|---:|---:|
|28|60.77 ± 4.26|60.36 ± 1.32|61.89 ± 6.18|62.72 ± 2.51|64.15 ± 2.19|
|58|62.63 ± 3.24|63.80 ± 1.64|66.50 ± 6.94|64.10 ± 3.32|63.89 ± 3.73|
|140|67.10 ± 2.87|70.43 ± 4.62|67.65 ± 3.19|67.30 ± 2.51|68.74 ± 1.05|
|281|70.05 ± 3.27|73.55 ± 2.44|70.65 ± 5.50|75.65 ± 5.52|72.70 ± 3.93|
|565|79.27 ± 1.09|79.95 ± 1.37|74.49 ± 1.97|74.54 ± 0.95|80.61 ± 3.90|

## Validation: pick_f1, mean ± sample SD (%)

| Training scenes |NETS-style|Aligned + Qwen|Unaligned + Qwen|Aligned, no Qwen|Unaligned, no Qwen|
|---:|---:|---:|---:|---:|---:|
|28|80.60 ± 2.65|72.62 ± 4.15|82.16 ± 2.99|79.95 ± 7.34|82.55 ± 3.71|
|58|82.70 ± 2.89|81.01 ± 6.88|83.60 ± 1.14|79.34 ± 7.63|80.89 ± 2.98|
|140|82.84 ± 1.62|83.93 ± 2.30|82.83 ± 4.79|79.19 ± 2.37|82.24 ± 1.63|
|281|79.27 ± 4.53|84.45 ± 2.60|80.87 ± 8.12|85.67 ± 6.69|82.35 ± 4.85|
|565|88.42 ± 1.21|89.18 ± 1.78|84.21 ± 2.84|84.09 ± 2.84|89.98 ± 2.31|

## Validation: handoff_f1, mean ± sample SD (%)

| Training scenes |NETS-style|Aligned + Qwen|Unaligned + Qwen|Aligned, no Qwen|Unaligned, no Qwen|
|---:|---:|---:|---:|---:|---:|
|28|40.95 ± 6.59|48.11 ± 5.60|41.62 ± 13.12|45.49 ± 4.62|45.75 ± 0.97|
|58|42.56 ± 6.06|46.60 ± 3.83|49.41 ± 12.98|48.86 ± 2.90|46.88 ± 4.59|
|140|51.36 ± 4.37|56.93 ± 7.39|52.47 ± 2.99|55.42 ± 4.84|55.25 ± 2.80|
|281|60.83 ± 2.03|62.64 ± 2.43|60.42 ± 2.92|65.62 ± 4.35|63.05 ± 3.69|
|565|70.11 ± 1.50|70.73 ± 1.44|64.78 ± 1.11|65.00 ± 1.45|71.25 ± 5.48|

## Validation: accuracy, mean ± sample SD (%)

| Training scenes |NETS-style|Aligned + Qwen|Unaligned + Qwen|Aligned, no Qwen|Unaligned, no Qwen|
|---:|---:|---:|---:|---:|---:|
|28|70.83 ± 3.54|64.49 ± 2.20|73.01 ± 2.99|71.38 ± 6.80|73.73 ± 4.43|
|58|73.55 ± 3.54|72.64 ± 6.48|75.36 ± 2.68|71.20 ± 7.19|71.92 ± 3.86|
|140|74.64 ± 2.26|76.63 ± 3.31|75.00 ± 5.18|71.74 ± 2.17|74.64 ± 1.37|
|281|73.01 ± 4.36|78.08 ± 2.99|74.64 ± 7.69|80.07 ± 7.24|76.27 ± 4.90|
|565|83.33 ± 1.37|84.24 ± 1.96|78.26 ± 2.88|78.26 ± 2.37|85.14 ± 3.28|

## Testing: balanced_accuracy, mean ± sample SD (%)

| Training scenes |NETS-style|Aligned + Qwen|Unaligned + Qwen|Aligned, no Qwen|Unaligned, no Qwen|
|---:|---:|---:|---:|---:|---:|
|28|55.19 ± 5.67|61.13 ± 6.44|60.27 ± 2.40|58.39 ± 3.19|57.80 ± 9.13|
|58|55.47 ± 8.55|61.55 ± 5.38|59.46 ± 4.51|61.95 ± 8.08|56.16 ± 4.52|
|140|64.99 ± 4.69|74.63 ± 1.60|68.27 ± 3.88|72.29 ± 4.84|74.60 ± 4.16|
|281|78.06 ± 3.22|80.18 ± 4.91|73.28 ± 6.06|73.90 ± 4.22|77.95 ± 1.89|
|565|76.51 ± 0.65|87.99 ± 2.00|82.89 ± 0.86|75.05 ± 4.24|75.41 ± 4.81|

## Testing: macro_f1, mean ± sample SD (%)

| Training scenes |NETS-style|Aligned + Qwen|Unaligned + Qwen|Aligned, no Qwen|Unaligned, no Qwen|
|---:|---:|---:|---:|---:|---:|
|28|54.57 ± 5.86|49.71 ± 7.82|58.28 ± 2.49|56.48 ± 2.68|57.42 ± 10.90|
|58|56.02 ± 9.42|57.30 ± 2.84|58.19 ± 3.68|57.62 ± 5.30|53.99 ± 3.21|
|140|63.72 ± 4.91|70.99 ± 1.64|65.75 ± 7.34|64.39 ± 3.34|69.91 ± 2.40|
|281|66.98 ± 4.05|73.44 ± 5.02|65.15 ± 13.02|70.71 ± 4.48|70.47 ± 6.13|
|565|73.11 ± 3.91|80.28 ± 5.24|76.02 ± 4.53|68.82 ± 7.49|73.83 ± 5.71|

## Testing: pick_f1, mean ± sample SD (%)

| Training scenes |NETS-style|Aligned + Qwen|Unaligned + Qwen|Aligned, no Qwen|Unaligned, no Qwen|
|---:|---:|---:|---:|---:|---:|
|28|86.23 ± 4.57|70.47 ± 12.67|86.80 ± 5.06|86.16 ± 4.40|86.92 ± 6.04|
|58|88.06 ± 4.16|84.80 ± 9.19|87.56 ± 1.44|84.55 ± 8.70|84.37 ± 2.60|
|140|89.48 ± 2.12|91.02 ± 1.11|88.68 ± 5.44|85.94 ± 2.99|90.28 ± 0.24|
|281|85.83 ± 4.46|90.82 ± 2.36|83.62 ± 14.05|90.77 ± 4.19|88.83 ± 4.92|
|565|91.66 ± 2.69|93.19 ± 2.78|91.71 ± 2.94|88.35 ± 5.92|92.58 ± 2.17|

## Testing: handoff_f1, mean ± sample SD (%)

| Training scenes |NETS-style|Aligned + Qwen|Unaligned + Qwen|Aligned, no Qwen|Unaligned, no Qwen|
|---:|---:|---:|---:|---:|---:|
|28|22.92 ± 8.43|28.94 ± 5.86|29.76 ± 2.49|26.80 ± 4.79|27.92 ± 17.10|
|58|23.98 ± 14.70|29.81 ± 4.18|28.83 ± 6.44|30.69 ± 8.09|23.62 ± 6.92|
|140|37.96 ± 7.72|50.97 ± 2.35|42.83 ± 9.25|42.83 ± 5.08|49.54 ± 4.59|
|281|48.13 ± 4.06|56.05 ± 7.78|46.69 ± 12.07|50.65 ± 5.65|52.11 ± 7.37|
|565|54.57 ± 5.18|67.38 ± 7.76|60.32 ± 6.12|49.29 ± 9.44|55.08 ± 9.25|

## Testing: accuracy, mean ± sample SD (%)

| Training scenes |NETS-style|Aligned + Qwen|Unaligned + Qwen|Aligned, no Qwen|Unaligned, no Qwen|
|---:|---:|---:|---:|---:|---:|
|28|76.78 ± 6.70|59.18 ± 12.38|78.09 ± 7.04|76.97 ± 5.95|78.09 ± 9.20|
|58|79.40 ± 6.77|76.03 ± 11.41|78.84 ± 2.27|75.66 ± 11.24|74.16 ± 3.42|
|140|82.02 ± 3.42|84.83 ± 1.69|81.27 ± 8.03|77.53 ± 3.93|83.71 ± 0.56|
|281|77.90 ± 5.74|84.83 ± 3.68|76.03 ± 17.34|84.64 ± 6.01|82.02 ± 6.90|
|565|85.96 ± 4.05|88.76 ± 4.24|86.33 ± 4.36|81.27 ± 8.28|87.27 ± 3.57|

Independent saved-prediction/checkpoint/source audit PASS.
