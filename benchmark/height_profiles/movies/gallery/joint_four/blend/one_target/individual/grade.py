from pathlib import Path
import hashlib
import json
import runpy

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import softmax

here = Path(__file__).resolve().parent
gallery = here.parents[3]
root = gallery.parents[3]
assert hashlib.sha256((here/"PROTOCOL.md").read_bytes()).hexdigest() == (here/"lock.sha256").read_text().split()[0]
old = pd.read_csv(here.parent/"costs.csv").set_index(["object","sample"])
with np.load(root/"runs/eeg-viewer-dependence/contributions.npz") as z:
    ids = z["keys"].tolist()
    viewers = z["viewers"].tolist()
    codes = []
    for subset in [[j] for j in range(len(viewers))] + [list(range(len(viewers)))]:
        mass = z["mass"][subset].sum()
        val = z["validation"][subset].sum(0)/mass
        center = val.mean(0)
        codes.append(z["train_mean"] + z["train_sd"]*(z["query"][subset].sum(0)/mass-center)/(val-center).std())
codes = np.asarray(codes, dtype=float)
with np.load(root/"runs/diffusion-replication/query.npz") as q:
    assert ids == q["ids"].tolist()
    np.testing.assert_allclose(codes[-1], q["eeg"], atol=2e-5)
    movies = q["movie"].astype(float)
    codes[-1] = q["eeg"]
with np.load(root/"runs/diffusion-replication/fit.npz") as z:
    train = z["video"].astype(float)
    categories = np.array([k.rsplit("_",1)[0] for k in z["ids"]])
rows = []
def grade(category, obj, sample, names, proposals, target, tree):
    ix = [ids.index(n) for n in names]
    center = train[categories==category].mean(0)
    scores = (codes[:,ix]-center) @ (movies[ix]-center).T
    sd = scores.std(axis=-1,keepdims=True)
    w = softmax((scores-scores.mean(axis=-1,keepdims=True))/np.where(sd>0,sd,1),axis=-1)
    shapes = np.einsum("vij,jkc->vikc",w,np.asarray(proposals,dtype=float))
    k = names.index(obj)
    ref = old.loc[obj,sample]
    for label, group in zip(viewers+["pooled"],shapes):
        loss = np.array([(tree.query(s)[0]**2).mean()+(cKDTree(s).query(target)[0]**2).mean() for s in group])
        own, peer = loss[k], np.delete(loss,k).mean()
        if label == "pooled":
            np.testing.assert_allclose([own,peer],[ref.own,ref.peer],atol=1e-10,rtol=0)
        else:
            rows.append(dict(viewer=label,category=category,object=obj,sample=sample,own=own,peer=peer,
                             pooled=ref.own,unchanged=ref.unchanged))

runpy.run_path(str(gallery/"single_query/run.py"))["main"](inspect_shapes=grade)
frame = pd.DataFrame(rows)
assert len(frame)==4880 and not frame.duplicated(["viewer","object","sample"]).any()
draw = np.random.default_rng(291563).integers(61,size=(10000,61))
out = {}
for sample, part in frame.groupby("sample"):
    table = part.groupby("category").mean(numeric_only=True)
    result = {}
    for key in ["peer","pooled","unchanged"]:
        a,b = table.own.to_numpy(), table[key].to_numpy()
        result[key] = [100*(1-a.mean()/b.mean()), *np.quantile(100*(1-a[draw].mean(1)/b[draw].mean(1)),[.005,.995])]
    v = part.groupby("viewer").mean(numeric_only=True)
    result["by_viewer_swap_gain"] = (100*(1-v.own/v.peer)).to_dict()
    out[sample] = result
frame.to_csv(here/"costs.csv",index=False)
(here/"results.json").write_text(json.dumps(out,indent=2)+"\n")
print(out)
