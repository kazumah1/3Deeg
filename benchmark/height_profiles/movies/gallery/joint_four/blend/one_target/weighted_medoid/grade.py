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
archive = pd.read_csv(here.parent/"costs.csv").set_index(["object","sample"])
with np.load(root/"runs/diffusion-replication/query.npz") as data:
    ids = data["ids"].tolist()
    movies, eeg = (data[k].astype(float) for k in ["movie","eeg"])
with np.load(root/"runs/diffusion-replication/fit.npz") as data:
    train = data["video"].astype(float)
    cats = np.array([n.rsplit("_",1)[0] for n in data["ids"]])

def decisions(category,names,proposals):
    ix = [ids.index(n) for n in names]
    center = train[cats==category].mean(0)
    scores = (eeg[ix]-center) @ (movies[ix]-center).T
    sd = scores.std(1,keepdims=True)
    weights = softmax((scores-scores.mean(1,keepdims=True))/np.where(sd>0,sd,1),axis=1)
    trees = [cKDTree(p) for p in proposals]
    directed = np.array([[(t.query(p)[0]**2).mean() for t in trees] for p in proposals])
    distance = directed + directed.T
    risks = weights @ distance
    medoid = risks == risks.min(1,keepdims=True)
    uniform = distance.mean(0)
    return trees, medoid, uniform==uniform.min(), scores==scores.max(1,keepdims=True)

rows = []
cache = {}
def grade(category,obj,sample,names,proposals,target,tree):
    key = tuple(names)
    if key not in cache:
        cache[key] = decisions(category,names,proposals)
    trees, medoids, uniform, hard = cache[key]
    costs = np.array([(tree.query(p)[0]**2).mean()+(t.query(target)[0]**2).mean()
                      for p,t in zip(proposals,trees)])
    j = names.index(obj)
    selected = np.array([costs[m].mean() for m in medoids])
    peers = np.arange(4)!=j
    ref = archive.loc[obj,sample]
    np.testing.assert_allclose(costs[hard[j]].mean(), ref.hard, rtol=0,atol=1e-10)
    rows.append(dict(category=category,object=obj,sample=sample,selected=selected[j],
                     peer=selected[peers].mean(),uniform=costs[uniform].mean(),hard=ref.hard,
                     blend=ref.own,unchanged=ref.unchanged,changed=int(np.any(medoids[j]!=hard[j])),
                     peer_changes=int(np.any(medoids[peers]!=medoids[j],axis=1).sum())))
runpy.run_path(str(gallery/"single_query/run.py"))["main"](inspect_shapes=grade)
frame = pd.DataFrame(rows)
assert len(frame)==488 and len(cache)==61 and not frame.duplicated(["sample","object"]).any()
draw = np.random.default_rng(291568).integers(61,size=(10000,61))
out = {}
for sample,part in frame.groupby("sample"):
    table = part.groupby("category").mean(numeric_only=True)
    stats = {"changed_from_hard":int(part.changed.sum()),"exchanges_changing_choice":int(part.peer_changes.sum())}
    for ref in ["hard","uniform","peer","unchanged","blend"]:
        a,b = table.selected.to_numpy(),table[ref].to_numpy()
        stats[ref] = [100*(1-a.mean()/b.mean()),*np.quantile(100*(1-a[draw].mean(1)/b[draw].mean(1)),[.005,.995])]
    out[sample] = stats
frame.to_csv(here/"costs.csv",index=False)
(here/"results.json").write_text(json.dumps(out,indent=2)+"\n")
print(out)
