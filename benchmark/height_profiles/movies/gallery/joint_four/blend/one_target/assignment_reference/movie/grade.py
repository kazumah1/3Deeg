from pathlib import Path
import hashlib
import json
from itertools import permutations
import runpy

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
gallery = here.parents[4]
assert hashlib.sha256((here/"PROTOCOL.md").read_bytes()).hexdigest() == (here/"lock.sha256").read_text().split()[0]
archive = pd.read_csv(gallery/"single_query/costs.csv").query("size==4").set_index(["object","sample"])
rows = []
def collect(cat,obj,sample,names,costs):
    ref = archive.loc[obj,sample]
    np.testing.assert_allclose([costs[names.index(obj)],costs.mean()],[ref.oracle,ref.uniform],atol=1e-10,rtol=0)
    for name,loss in zip(names,costs):
        rows.append(dict(category=cat,sample=sample,target=obj,donor=name,loss=loss))

runpy.run_path(str(gallery/"single_query/run.py"))["main"](inspect_costs=collect)
movie = pd.DataFrame(rows)
eeg = pd.read_csv(here.parent/"costs.csv")
perms = np.array(list(permutations(range(4))))
out = {}
for sample in ["primary","second"]:
    stats = {}
    means = {}
    for label,frame in [("movie",movie),("eeg",eeg)]:
        ranks, own, random, individual_best = [], [], [], 0
        for cat,g in frame[frame["sample"]==sample].groupby("category",sort=True):
            grid = g.pivot(index="target",columns="donor",values="loss").sort_index()
            costs = grid[grid.index].to_numpy()
            assert costs.shape==(4,4) and np.isfinite(costs).all()
            options = costs[np.arange(4),perms].mean(1)
            ranks.append(1+(options<options[0]).sum()+((options==options[0]).sum()-1)/2)
            own.append(options[0])
            random.append(options.mean())
            individual_best += int((costs.diagonal()==costs.min(1)).sum())
        means[label] = np.asarray(own)
        stats[label] = dict(best_objects=individual_best, unique_best_groups=int(np.sum(np.array(ranks)==1)),
                            median_rank=float(np.median(ranks)),gain_vs_uniform=100*(1-np.mean(own)/np.mean(random)))
    means["unchanged"] = archive.reset_index().query("sample==@sample").groupby("category").unchanged.mean().to_numpy()
    draw = np.random.default_rng(291571).integers(61,size=(10000,61))
    for ref in ["eeg","unchanged"]:
        a,b = means["movie"],means[ref]
        stats["movie_vs_"+ref] = [100*(1-a.mean()/b.mean()),*np.quantile(100*(1-a[draw].mean(1)/b[draw].mean(1)),[.005,.995])]
    out[sample] = stats
assert len(movie)==len(eeg)==1952
movie.to_csv(here/"costs.csv",index=False)
(here/"results.json").write_text(json.dumps(out,indent=2)+"\n")
print(out)
