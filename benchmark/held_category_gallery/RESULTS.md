# Can the EEG movie readout transfer to categories omitted from fitting?

The rebuilt pipeline reproduced the previous 75/122 movie choices on the second panel, with both the EEG and timing vectors matching the archive within the locked tolerance. On the 42 targets from eleven omitted categories, EEG picked the correct movie 23 times. A predictor using only the object's position in the recording schedule picked correctly 21 times.

| Category-balanced measure | Estimate | 99% category bootstrap interval |
|---|---:|---:|
| EEG accuracy | 56.8% | 43.2–75.0% |
| Schedule-only accuracy | 50.0% | 50.0–50.0% |
| EEG advantage over schedule | +6.8 percentage points | −6.8 to +25.0 |

**Decision.** The lower bounds missed both prespecified thresholds. Transfer remains unresolved. Each query pooled two records from each of ten previously used viewers. It received two same-category candidate movies and a category center estimated from other sibling movies. Every category contributed equally, including fish with two queries instead of four. This explains why 56.8% differs from the object-weighted 23/42 (54.8%). The eleven categories were selected by the earlier duplicate screen, so they are a small, nonrandom sample. The current readout never fitted or calibrated on these categories. Prior experiments used the same release.

For the symposium, keep the 75/122 identification result tied to held-out objects from represented categories. Neither that result nor this transfer test establishes EEG-driven reconstruction of unfamiliar geometry. A higher-value next comparison is a direct geometric prediction on an independently ordered acquisition with repeat responses and known meshes. Another round of tuning on these 42 queries would make them development data.

[Locked protocol](PROTOCOL.md) · [Object roster and exclusions](split.json) · [Per-object decisions](objects.csv) · [Numerical results](results.json)

To reproduce from the project root with the packed data and archived calibration available, run the following in order.

```sh
(cd benchmark/held_category_gallery && shasum -a 256 -c lock.sha256)
.venv/bin/python benchmark/trial_order/repeats/rebuild.py --held-category-split benchmark/held_category_gallery/split.json
.venv/bin/python benchmark/held_category_gallery/score.py
```
