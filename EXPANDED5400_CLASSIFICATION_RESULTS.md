# Expanded5400QA alignment: matched joint classification

Fourepochs/5400QA versus fourepochs/3000QA; questions, histories, exposures and compute increase together. Same encoder, Qwen, wording, classifier shape, label subsets and fitting rules. Validation184 labels used at every budget; Testing178 scenes/twogames is development-informed. No isolated causal claim or published NETS superiority.

## Validation: balanced accuracy mean ± sample SD

| Labels | NETS-style | SmallQA threeBall | ExpandedQA threeBall |
|---:|---:|---:|---:|
|28|60.41 ± 4.02|64.10 ± 4.23|63.22 ± 3.91|
|58|62.04 ± 3.40|64.24 ± 1.49|62.88 ± 1.36|
|140|66.90 ± 2.87|70.86 ± 5.13|67.51 ± 1.83|
|281|74.67 ± 1.17|75.09 ± 1.35|72.84 ± 1.45|
|565|80.19 ± 1.58|80.16 ± 1.41|80.25 ± 1.69|

## Testing: balanced accuracy mean ± sample SD

| Labels | NETS-style | SmallQA threeBall | ExpandedQA threeBall |
|---:|---:|---:|---:|
|28|55.19 ± 5.67|61.13 ± 6.44|59.33 ± 1.45|
|58|55.47 ± 8.55|61.55 ± 5.38|63.30 ± 1.78|
|140|64.99 ± 4.69|74.63 ± 1.60|63.31 ± 3.68|
|281|78.06 ± 3.22|80.18 ± 4.91|81.71 ± 2.12|
|565|76.51 ± 0.65|87.99 ± 2.00|82.52 ± 4.73|
