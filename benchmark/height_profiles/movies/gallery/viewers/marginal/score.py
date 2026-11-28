"""Calculate paired changes for every addition to an observed viewer pool."""
from itertools import combinations
from math import comb
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
frame = pd.read_csv(here.parent / 'subsets.csv', dtype={'viewers': str})
pools = {}
for row in frame.itertuples():
    pool = frozenset(map(int, row.viewers.split(',')))
    assert len(pool) == row.n and pool not in pools
    pools[pool] = row
viewers = set.union(set(), *pools)
assert len(viewers) == 10 and len(pools) == 2**10 - 1
summary = []
for n in range(1, 10):
    changes = []
    for group in combinations(sorted(viewers), n):
        pool = frozenset(group)
        for added in viewers - pool:
            before, after = pools[pool], pools[pool | {added}]
            changes.append((after.gain - before.gain, after.accuracy - before.accuracy))
    gain, accuracy = np.asarray(changes).T
    assert len(gain) == comb(10, n) * (10-n)
    improves, worsens = gain > 1e-9, gain < -1e-9
    summary.append([n,len(gain),gain.mean(),np.median(gain),improves.mean(),(~(improves|worsens)).mean(),worsens.mean(),accuracy.mean()])
result = pd.DataFrame(summary, columns=['starting_size','additions','mean_gain_pp','median_gain_pp','improved_fraction','tied_fraction','worsened_fraction','mean_accuracy_pp'])
result.to_csv(here/'changes.csv',index=False)
print(result.round(3).to_string(index=False))
singles = frame[frame.n == 1]
print('Single viewers above chance, improving shape, both:', (singles.accuracy>50).sum(), (singles.gain>0).sum(), ((singles.accuracy>50)&(singles.gain>0)).sum())
