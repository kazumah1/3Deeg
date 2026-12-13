# Subject 01 frozen cuboid prediction audit · December 1

Re-scored the teammate-supplied frozen_test_v1.zip (SHA-256 ae541bb05e317f0d1774c4663f452796d66d120f7919103bde5abe887c1ba6bf) using the cuboid renderer and targets at repository revision 1bcf6ec4ef28932aac84ed38d5ee9ad748c88337, the local packed point clouds, and independent nearest-neighbor scoring. The audit starts with saved predictions. It does not replay EEG preprocessing, fitting, or checkpoint selection.

Each of six runs contained one prediction for each combination of 144 held-out recipients and four conditions. All 3,456 rows reproduced their squared Chamfer, normalized Chamfer, F-score at 0.02 and fitted-target Chamfer within numerical tolerance. Within-category swaps exchanged variants 08 and 09. Swapped predictions equaled the saved correct prediction for the named donor. Every run's checkpoint identifier agreed across its prediction file, score table and provenance record.

| Condition | Mean squared Chamfer | F-score at 0.02 |
|---|---:|---:|
| Linear, correct EEG | 0.04539 | 0.08633 |
| MLP, correct EEG | 0.03712 | 0.10201 |
| MLP, same-category swap | 0.03787 | 0.10198 |
| MLP, zero input | 0.03569 | 0.08898 |
| Supplied category template, scored with decoder renderer | 0.02213 | 0.13985 |
| Supplied category template, original CSV | 0.02404 | 0.06676 |

The observed MLP advantage over linear is 18.2% in mean Chamfer. An additional descriptive paired category bootstrap averaged both variants and the three seeds per category, then resampled 72 categories 10,000 times with seed zero. Linear minus MLP averaged 0.00828 with a 95% interval of 0.00418 to 0.01226. This retrospective interval conditions on this participant and these fits.

The original paired swap-minus-correct bootstrap intervals reproduce for seeds 0, 1 and 2 respectively: [−0.001166, +0.002571], [−0.000364, +0.002348], [−0.001509, +0.002521]. All encompass zero. The test supports a difference between these two trained architectures on this panel, while the advantage from using the correct same-category recording remains uncertain.

Both variants within each category received identical saved template tokens. Scoring those supplied tokens with the same 2,048-point renderer used for the decoders and the same 8,192-point targets reproduces the earlier independent template averages. None of the 144 template rows reproduces all three CSV metrics under this procedure. The archive contains the original template tokens and scores, but the original template scoring implementation or settings are needed to explain the disagreement. The common-evaluator comparison favors the template on both metrics. The template receives the true category label.

[Decoder evaluator](https://github.com/kazumah1/3Deeg/blob/1bcf6ec4ef28932aac84ed38d5ee9ad748c88337/scripts/evaluate_frozen_cuboids.py)
