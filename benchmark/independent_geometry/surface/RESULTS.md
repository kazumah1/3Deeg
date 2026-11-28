# How much does EEG add when two candidate movies are available?

On 122 archived EEG-3D objects (61 same-category pairs), the EEG-assisted shape edit had 4.95% lower mean surface error than choosing either movie's edit with equal probability. Supplying the correct movie identity directly gave lower error still. This measures the value of EEG in a two-candidate decision. Both movies were available, and the decoder pooled recordings across ten viewers.

| Comparison arm | Primary gain (99% category bootstrap interval) | Second grading sample |
|---|---:|---:|
| Exchanged EEG | 6.57% [1.54, 12.62] | 6.62% |
| Unchanged shape | 2.78% [0.49, 5.70] | 2.80% |
| Recording schedule with EEG edit size | 2.32% [−0.26, 7.91] | 2.32% |
| Equal chance of either movie's edit | 4.95% [1.96, 8.58] | 4.98% |
| Supplied correct movie | −2.17% [−4.46, −0.18] | −2.15% |

Positive gain means lower error with EEG. The gallery comparison averages the losses of both possible hard choices. It does not average their meshes. The correct movie provides target identity at inference. The schedule interval crosses zero, leaving recording order as a competing explanation. These exploratory intervals are per comparison. Both samples grade the same predictions on the same objects.

The scorer reproduced three archived contrasts and their intervals on both grading samples within 1e-10 percentage points. The archive has one pair per category, so it cannot estimate variation among pairs within a category. A synthetic six-category, four-pair-per-category check verified row-order invariance, a known 50% paired effect and rejection of omitted and duplicated scores.

[Protocol](PROTOCOL.md) · [Full results](archive-results.json) · [Archive replay](replay.py)

For a new acquisition, run `python evaluate.py roster.json costs.csv` from this directory. The JSON objects list uses category, pair, object (string ID) and role (support or evaluation). Each evaluation object needs a primary and second CSV row with object, sample and the six loss columns named in evaluate.py. The proposed independent split and its decision rule still require review against the delivered trial-to-asset map before scoring.

[Equal-size random-direction control](direction/RESULTS.md) isolates which way to edit by giving all decision rules the same edit size.
