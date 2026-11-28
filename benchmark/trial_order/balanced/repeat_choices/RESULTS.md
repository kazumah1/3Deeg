# Which repeat gets used changes individual paired EEG assignments

Choosing one of two occurrences for each sibling in each of ten viewers gives 1,048,576 configurations per category. The computation evaluated all of them, giving each category equal weight. These configurations reuse the same 40 responses per category; the uncertainty unit remains one of 61 categories.

| Expected outcome | Uniform repeat choice | Restrict to five viewers in each release order |
|---|---:|---:|
| EEG assignment accuracy | 61.78% (50.52–72.49%) | 61.24% (49.84–72.02%) |
| Schedule assignment accuracy | 55.26% (43.12–67.26%) | 56.50% (44.04–68.70%) |
| EEG minus schedule accuracy | +6.52 points (−7.98 to +21.43) | +4.74 points (−10.11 to +19.68) |
| EEG surface gain versus unchanged, primary points | +2.26% (−0.97 to +6.11%) | +2.22% (−1.03 to +6.11%) |

Intervals are paired 99% category bootstraps. Only one category kept the same EEG assignment across every unrestricted configuration; two did so under balanced order. A reachable reversal does not imply that reversal is frequent; individual probabilities are included in the category ledger. Depending on category, 7.8–27.9% of choices met the order constraint. Alternate grading points produced the same surface conclusions.

The previously selected nearest rows reproduced 42/61 correct. Using the other occurrence for each object in every viewer yielded 35/61 correct. The two disjoint selections agreed on 38/61 assignments. The paired accuracy difference was +11.48 points (−8.20 to +31.15). This gives little evidence that a closest-row policy improves performance. The expected accuracy across unrestricted choices cleared chance narrowly; neither policy established an advantage over schedule or a surface gain over unchanged. This experiment tests sensitivity within the archived acquisition, with known candidate movies, and does not independently validate neural shape recovery.

[Locked rule](PROTOCOL.md) · [Per-category exact probabilities](categories.csv) · [Surface and identity intervals](results.json)
