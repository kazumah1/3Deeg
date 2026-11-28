"""Compare disjoint pairs of pooled EEG records for the same original targets."""
from pathlib import Path
import hashlib
import json
import runpy

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.spatial import cKDTree

here = Path(__file__).resolve().parent
gallery = here.parents[3]
root = gallery.parents[3]
assert hashlib.sha256((here/"PROTOCOL.md").read_bytes()).hexdigest() == (here/"lock.sha256").read_text().split()[0]
archive = pd.read_csv(here.parent/"costs.csv").set_index(["object","sample"])
with np.load(root/"runs/repeat-readout/four-original.npz") as f:
    original, viewers = f["keys"].tolist(), f["viewers"].tolist()
    raw = f["codes"].astype(float).sum(0)
    assert raw.shape == (122,4,1024) and max(f["errors"]) < 1e-4
with np.load(root/"runs/eeg-viewer-dependence/contributions.npz") as f:
    assert viewers == f["viewers"].tolist()
    mass = f["mass"].sum()
    val = f["validation"].sum(0)/mass
    center = val.mean(0)
    halves = np.stack([raw[:,:2].mean(1),raw[:,2:].mean(1)])
    codes = f["train_mean"] + f["train_sd"]*(halves/mass-center)/(val-center).std()
with np.load(root/"runs/diffusion-replication/query.npz") as f:
    ids, movies = f["ids"].tolist(), f["movie"].astype(float)
with np.load(root/"runs/diffusion-replication/fit.npz") as f:
    train = f["video"].astype(float)
    cats = np.array([n.rsplit("_",1)[0] for n in f["ids"]])
rows = []
def grade(cat,obj,sample,names,proposals,target,tree):
    if obj not in original:
        return
    peer, = [n for n in names if n in original and n!=obj]
    center = train[cats==cat].mean(0)
    scores = (codes[:,[original.index(obj),original.index(peer)]]-center) @ (movies[[ids.index(n) for n in names]]-center).T
    sd = scores.std(-1,keepdims=True)
    weights = softmax((scores-scores.mean(-1,keepdims=True))/np.where(sd>0,sd,1),axis=-1)
    ref = archive.loc[obj,sample]
    for label,pair in zip(["early","late"],weights):
        shapes = np.einsum("ij,jkc->ikc",pair,np.asarray(proposals,dtype=float))
        own,other = [(tree.query(s)[0]**2).mean()+(cKDTree(s).query(target)[0]**2).mean() for s in shapes]
        if label=="early":
            np.testing.assert_allclose(own,ref.own,rtol=0,atol=1e-6)
        rows.append(dict(category=cat,object=obj,sample=sample,half=label,own=own,peer=other,unchanged=ref.unchanged))

runpy.run_path(str(gallery/"single_query/run.py"))["main"](inspect_shapes=grade)
frame = pd.DataFrame(rows)
assert len(frame)==488 and not frame.duplicated(["sample","half","object"]).any()
draw = np.random.default_rng(291566).integers(61,size=(10000,61))
out = {}
for (sample,half), part in frame.groupby(["sample","half"]):
    table = part.groupby("category").mean(numeric_only=True)
    for key in ["peer","unchanged"]:
        a,b = table.own.to_numpy(),table[key].to_numpy()
        out[f"{sample}_{half}_vs_{key}"] = [100*(1-a.mean()/b.mean()), *np.quantile(100*(1-a[draw].mean(1)/b[draw].mean(1)),[.005,.995])]
frame.to_csv(here/"costs.csv",index=False)
(here/"results.json").write_text(json.dumps(out,indent=2)+"\n")
print(out)
