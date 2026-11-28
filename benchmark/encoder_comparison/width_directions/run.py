from itertools import combinations
from pathlib import Path
from zipfile import ZipFile
import argparse
import hashlib
import json
import runpy

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--property",choices=["width","color"],default="width")
property_name = parser.parse_args().property
here = Path(__file__).resolve().parent.parent / (property_name+"_directions")
root = here.parents[2]
assert hashlib.sha256((here/"PROTOCOL.md").read_bytes()).hexdigest()==(here/"lock.sha256").read_text().split()[0]
spans = runpy.run_path(str(root/"benchmark/height_profiles/movies/score.py"))["spans"]
with np.load(root/"runs/diffusion-replication/fit.npz") as f:
    train = f["video"].astype(float)
    cats = np.array([n.rsplit("_",1)[0] for n in f["ids"]])
    if property_name == "width":
        targets = np.log(np.stack([spans(c) for c in f["points"]])).reshape(len(train),8)
    else:
        packed = root/"data/neuro-3d/packed"
        names = json.loads((packed/"objects.json").read_text())["objects"]
        raw = np.load(packed/"geometry_point_cloud_simple.npy",mmap_mode="r")
        assert raw.shape==(len(names),8192,6)
        targets = np.stack([raw[names.index(n),:,3:].mean(0,dtype=float) for n in f["ids"]])
        assert np.isfinite(targets).all() and targets.min()>=0 and targets.max()<=1
rank = targets.shape[1]
with np.load(root/"runs/diffusion-replication/query.npz") as f:
    ids = f["ids"].tolist()
    eeg, movies = (f[k].astype(float) for k in ["eeg","movie"])
groups = np.unique(cats)
x,y = train.copy(),targets.copy()
for cat in groups:
    ix = cats==cat
    x[ix] -= x[ix].mean(0)
    y[ix] -= y[ix].mean(0)

def ridge(x,y):
    gram = x@x.T
    return x.T@np.linalg.solve(gram+np.eye(len(x))*gram.diagonal().mean(),y)

rng = np.random.default_rng(291574 if property_name=="width" else 291575)
shuffled = y.copy()
for cat in groups:
    ix = np.flatnonzero(cats==cat)
    shuffled[ix] = y[rng.permutation(ix)]
bases = {}
for name,columns in [(property_name,ridge(x,y)),("shuffle",ridge(x,shuffled)),("random",rng.normal(size=(train.shape[1],rank)))]:
    assert np.linalg.matrix_rank(columns)==rank
    bases[name] = np.linalg.qr(columns)[0]
draw = rng.integers(len(groups),size=(10000,len(groups)))
visual = []
for fold in range(5):
    hold = groups[fold::5]
    fit = ~np.isin(cats,hold)
    pred = x@ridge(x[fit],y[fit])
    for cat in hold:
        signs = [np.sign(pred[i]-pred[j])*np.sign(y[i]-y[j]) for i,j in combinations(np.flatnonzero(cats==cat),2)]
        visual.append(50*(1+np.mean(signs)))
visual = np.array(visual)
out = {"visual_pair_accuracy":[visual.mean(),*np.quantile(visual[draw].mean(1),[.005,.995])]}
with ZipFile(root/"docs/eeg-followup/encoder-comparison.zip") as z:
    queries,baseline,grading = [pd.read_csv(z.open(n)) for n in ["queries.csv","baseline.csv","grading.csv"]]
rows = []
for row in queries.itertuples():
    names = [getattr(row,f"candidate_{i}") for i in range(1,5)]
    center = train[cats==row.category].mean(0)
    v = movies[[ids.index(n) for n in names]]-center
    q = eeg[ids.index(row.target_object)]-center
    total = v@q
    scores = {"intact":total}
    for name,basis in bases.items():
        component = (v@basis)@(q@basis)
        scores[name+"_removed"] = total-component
        if name==property_name:
            scores[property_name+"_only"] = component
    rows.extend(dict(query=row.query,category=row.category,target=row.target_object,method=k,movie=names[s.argmax()]) for k,s in scores.items())
choices = pd.DataFrame(rows)
wide = choices.pivot(index="query",columns="method",values="movie")
assert wide.intact.equals(baseline.set_index("query").picked_movie.reindex(wide.index))
out["correct"] = {k:int((wide[k]==queries.set_index("query").target_object.reindex(wide.index)).sum()) for k in wide}
out["changed"] = {k:int((wide[k]!=wide.intact).sum()) for k in wide}
data = choices.merge(grading,on=["query","movie"],validate="many_to_many")
assert len(data)==244*5*2 and not data.duplicated(["query","sample","method"]).any()
for sample,part in data.groupby("sample"):
    t = part.pivot_table(index="category",columns="method",values="loss")
    out[sample] = {}
    for k in ["intact","shuffle_removed","random_removed"]:
        a,b = t[property_name+"_removed"].to_numpy(),t[k].to_numpy()
        out[sample][k] = [100*(a.mean()/b.mean()-1),*np.quantile(100*(a[draw].mean(1)/b[draw].mean(1)-1),[.005,.995])]
choices.to_csv(here/"choices.csv",index=False)
(here/"results.json").write_text(json.dumps(out,indent=2)+"\n")
print(out)
