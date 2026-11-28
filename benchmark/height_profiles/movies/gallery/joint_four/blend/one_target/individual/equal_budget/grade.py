from itertools import product
from pathlib import Path
import hashlib
import json
import runpy

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import softmax

here = Path(__file__).resolve().parent
gallery = here.parents[4]
root = gallery.parents[3]
assert hashlib.sha256((here/"PROTOCOL.md").read_bytes()).hexdigest() == (here/"lock.sha256").read_text().split()[0]
single = pd.read_csv(here.parent/"costs.csv").set_index(["object","sample","viewer"])
with np.load(root/"runs/repeat-readout/occurrences.npz") as z:
    ids, viewers, occurrences = z["keys"].tolist(), z["viewers"].tolist(), z["codes"].astype(float)
assert len(viewers)==10 and viewers==sorted(viewers)
codes, labels = [], []
with np.load(root/"runs/eeg-viewer-dependence/contributions.npz") as z:
    assert ids==z["keys"].tolist() and viewers==z["viewers"].tolist()
    np.testing.assert_allclose(occurrences.mean(2),z["query"],atol=1e-5,rtol=0)
    for i in range(0,10,2):
        mass = z["mass"][i:i+2].sum()
        val = z["validation"][i:i+2].sum(0)/mass
        center = val.mean(0)
        for a,b in product(range(2),repeat=2):
            raw = (occurrences[i,:,a]+occurrences[i+1,:,b])/mass
            codes.append(z["train_mean"]+z["train_sd"]*(raw-center)/(val-center).std())
            labels.append((viewers[i],viewers[i+1],a,b))
codes = np.asarray(codes)
with np.load(root/"runs/diffusion-replication/query.npz") as z:
    assert ids == z["ids"].tolist()
    movies = z["movie"].astype(float)
with np.load(root/"runs/diffusion-replication/fit.npz") as z:
    train = z["video"].astype(float)
    cats = np.array([n.rsplit("_",1)[0] for n in z["ids"]])

rows = []
def grade(cat,obj,sample,names,proposals,target,tree):
    ix = [ids.index(n) for n in names]
    center = train[cats==cat].mean(0)
    scores = (codes[:,ix]-center) @ (movies[ix]-center).T
    sd = scores.std(-1,keepdims=True)
    weights = softmax((scores-scores.mean(-1,keepdims=True))/np.where(sd>0,sd,1),axis=-1)
    blends = np.einsum("vij,jkc->vikc",weights,np.asarray(proposals,dtype=float))
    correct = names.index(obj)
    for (v,w,a,b),shapes in zip(labels,blends):
        costs = np.array([(tree.query(s)[0]**2).mean()+(cKDTree(s).query(target)[0]**2).mean() for s in shapes])
        ref = single.loc[[(obj,sample,v),(obj,sample,w)],:].mean(numeric_only=True)
        rows.append(dict(category=cat,object=obj,sample=sample,first=v,second=w,a=a,b=b,
                         matched=costs[correct],peer=np.delete(costs,correct).mean(),single=ref.own,unchanged=ref.unchanged))

runpy.run_path(str(gallery/"single_query/run.py"))["main"](inspect_shapes=grade)
frame = pd.DataFrame(rows)
assert len(frame)==9760 and not frame.duplicated(["object","sample","first","second","a","b"]).any()
draw = np.random.default_rng(291564).integers(61,size=(10000,61))
out = {}
for sample,part in frame.groupby("sample"):
    table = part.groupby("category").mean(numeric_only=True)
    result = {}
    for key in ["single","peer","unchanged"]:
        a,b = table.matched.to_numpy(),table[key].to_numpy()
        result[key] = [100*(1-a.mean()/b.mean()),*np.quantile(100*(1-a[draw].mean(1)/b[draw].mean(1)),[.005,.995])]
    pairs = part.groupby(["first","second"])[["matched","single"]].mean()
    result["pair_gains"] = (100*(1-pairs.matched/pairs.single)).tolist()
    out[sample] = result
frame.to_csv(here/"costs.csv",index=False)
(here/"results.json").write_text(json.dumps(out,indent=2)+"\n")
print(out)
