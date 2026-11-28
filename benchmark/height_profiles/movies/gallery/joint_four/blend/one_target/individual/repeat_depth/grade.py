from itertools import combinations
from pathlib import Path
import hashlib
import json
import runpy

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.spatial import cKDTree

here = Path(__file__).resolve().parent
gallery = here.parents[4]
root = gallery.parents[3]
assert hashlib.sha256((here/"PROTOCOL.md").read_bytes()).hexdigest() == (here/"lock.sha256").read_text().split()[0]
archive = pd.read_csv(here.parent/"costs.csv").set_index(["object","sample","viewer"])
with np.load(root/"runs/repeat-readout/four-original.npz") as f:
    original, viewers, occurrences = f["keys"].tolist(), f["viewers"].tolist(), f["codes"].astype(float)
    assert max(f["errors"]) < 1e-4 and occurrences.shape == (10,122,4,1024)
subsets = list(combinations(range(4),2)) + [tuple(range(4))]
with np.load(root/"runs/eeg-viewer-dependence/contributions.npz") as f:
    assert viewers == f["viewers"].tolist()
    calibrated = []
    for j in range(len(viewers)):
        mass = f["mass"][j]
        valid = f["validation"][j]/mass
        center = valid.mean(0)
        means = np.stack([occurrences[j][:,subset,:].mean(1) for subset in subsets])
        calibrated.append(f["train_mean"] + f["train_sd"]*(means/mass-center)/(valid-center).std())
codes = np.asarray(calibrated)
with np.load(root/"runs/diffusion-replication/query.npz") as f:
    ids, movies = f["ids"].tolist(), f["movie"].astype(float)
with np.load(root/"runs/diffusion-replication/fit.npz") as f:
    train, cats = f["video"].astype(float), np.array([n.rsplit("_",1)[0] for n in f["ids"]])
rows = []
def grade(cat,obj,sample,names,proposals,target,tree):
    if obj not in original:
        return
    peer, = [n for n in names if n in original and n != obj]
    center = train[cats==cat].mean(0)
    visual = movies[[ids.index(n) for n in names]]-center
    scores = (codes[:,:,[original.index(obj),original.index(peer)]]-center) @ visual.T
    sd = scores.std(-1,keepdims=True)
    weights = softmax((scores-scores.mean(-1,keepdims=True))/np.where(sd>0,sd,1),axis=-1)
    for viewer, group in zip(viewers,weights):
        ref = archive.loc[obj,sample,viewer]
        losses = []
        for pair in group:
            shapes = np.einsum("ij,jkc->ikc",pair,np.asarray(proposals,dtype=float))
            losses.append([(tree.query(s)[0]**2).mean()+(cKDTree(s).query(target)[0]**2).mean() for s in shapes])
        costs = np.asarray(losses)
        np.testing.assert_allclose(costs[0,0],ref.own,rtol=0,atol=1e-6)
        rows.append(dict(category=cat,object=obj,viewer=viewer,sample=sample,
                         four=costs[-1,0],four_peer=costs[-1,1],two=costs[:-1,0].mean(),
                         two_peer=costs[:-1,1].mean(),unchanged=ref.unchanged))
runpy.run_path(str(gallery/"single_query/run.py"))["main"](inspect_shapes=grade)
frame = pd.DataFrame(rows)
assert len(frame)==2440 and not frame.duplicated(["sample","viewer","object"]).any()
draw = np.random.default_rng(291565).integers(61,size=(10000,61))
out = {}
for sample, part in frame.groupby("sample"):
    table = part.groupby("category").mean(numeric_only=True)
    result = {}
    for method, ref in [("four","two"),("four","four_peer"),("four","unchanged"),("two","two_peer"),("two","unchanged")]:
        a,b = table[method].to_numpy(),table[ref].to_numpy()
        result[method+"_vs_"+ref] = [100*(1-a.mean()/b.mean()),*np.quantile(100*(1-a[draw].mean(1)/b[draw].mean(1)),[.005,.995])]
    out[sample] = result
frame.to_csv(here/"costs.csv",index=False)
(here/"results.json").write_text(json.dumps(out,indent=2)+"\n")
print(out)
