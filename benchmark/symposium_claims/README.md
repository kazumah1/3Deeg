# Reproduce the neural shape results

Open **results.html** in a browser for the table of claims. Each claim links to its input budget, object count, control and uncertainty. The page works offline. To check the numbers yourself, install NumPy in a Python 3.10+ environment and run the following from this directory.

```sh
python replay.py --check
python precision.py --check
```

The first command recalculates 28 published error reductions and both endpoints of their 99% category-bootstrap intervals. It also checks the retrospective eight-claim adjustment. The second repeats the higher-precision sign-flip calculations, using roughly two million draws for the larger panels. No raw recordings, meshes, checkpoints, remote login or accelerator are required. To export the complete comparison table, run `python replay.py --json comparisons.json --html report.html`.

## What the results support

The visual positive control, the historical diffusion swap, the paired historical improvement over a learned category average, and the privileged true-proportions control cleared the eight-claim sensitivity check. The category-average diffusion result is close to the threshold. The fMRI edit in known categories cleared its original three controls and had a refined adjusted probability of 0.0781 across this list. The remaining neural transfer claims missed their required controls. The effect estimates are unchanged by this audit.

The historical diffusion tests reuse the same 144 objects. The EEG-3D transfer panels each contain 122 objects drawn from the same 61 categories. The fMRI studies pool people and use repeated recordings of two objects of a known category. The known-category fMRI test includes 40 objects in 56 overlapping pairs. The new-category test includes 40 other objects in 54 overlapping pairs. Objects, pairs, noise draws and participant repeats are not interchangeable sample sizes. The analyses aggregate to categories before drawing intervals.

## Why a swap and a category baseline both matter

The first question is whether giving a decoder the correct recording helps compared with giving it another object's recording from the same category. The second is whether that edit produces a closer surface than leaving a category's default shape unchanged. A model can pass the swap comparison and lose to the default. For example, the original diffusion pipeline that adjusts a category average reduced error by 9.96% versus the reversed edit and 3.40% versus the unchanged average. The 10.17% fixed-noise swap figure uses a different starting shape and output rule. See the input budget for each claim before comparing values.

## What the audit counts

A positive percentage means less mean surface error. The numerator and denominator are means of paired category costs. The replay takes the weakest required comparison within each claim, then applies Holm's adjustment across the eight claims. Claim probabilities of one include cases where at least one required effect points in the wrong direction. This does not show that an effect is exactly zero.

We chose the eight claims after seeing the underlying study outcomes. Its correction addresses reporting these eight claims together. Hundreds of modeling and analysis decisions preceded it. Generalization to untouched data remains a separate question. The fitted viewers are held fixed. The sign test used here flips the signs of category-level paired differences in costs, assuming exchangeable signs under the null. The exact fMRI calculations enumerate 1,024 assignments. The refined numerical bounds quantify randomization simulation error only. [Holm’s original method](https://www.jstor.org/stable/4615733)

## What is included

- **category_costs.csv** contains one method and control cost per comparison and category, after the source study's lower-level averaging.
- **claims.json** identifies the input budget, panel, control, original category-bootstrap seed and archived estimate and interval for every comparison. The relative source paths and SHA-256 hashes identify the project ledgers from which the category costs were exported.
- **DESIGN.md** and **PRECISION.md** record the rules written before the corresponding new calculations. **expected.json** and **precision.json** contain numerical references for the two checks.
- **replay.py** and **precision.py** implement the replay with NumPy and the Python standard library. They reproduce summary statistics from category costs. Rerunning neural inference requires the original data and models.
