# How many objects benefited from the historical EEG edit?

On the original 144 objects, using the correct recording improved 86 objects over their same-category swap and 86 over the unchanged training medoid. Only **66 of 144** beat both controls. Each comparison uses the same pooled five-draw surface for the object.

| Historical comparison | Mean reduction in error | Categories improving on average | Both objects improved | One improved | Neither improved | Reduction after removing the seven largest contributors |
|---|---:|---:|---:|---:|---:|---:|
| Correct versus swapped EEG | 10.17% | 47/72 | 25 | 36 | 11 | 4.57% |
| Correct versus unchanged medoid | 10.05% | 44/72 | 30 | 26 | 16 | 3.56% |

Seven categories contributed 56.6% of the positive absolute error savings over the swap. Watches, pliers and trophy cups were the three largest contributors. Leaving out any single category gave reductions of 8.15–10.86%. The mean effect survives those deletions and the size of the benefit varies considerably. This is a description of the historical panel. Deleting the strongest categories after ranking them gives a stress test, with no new significance or generalization claim.

From the project root, run `python benchmark/diffusion_swap/influence/audit.py` with NumPy available. The [protocol](PROTOCOL.md), [full numerical output](results.json), and [input costs](../object_costs.csv) preserve the calculation. The historical adjusted medoid and the separate paired-edit learned category average use different methods.
