from pathlib import Path
import hashlib
import runpy

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.spatial import cKDTree

here = Path(__file__).resolve().parent
gallery = here.parents[3]
root = gallery.parents[3]
assert hashlib.sha256((here/"PROTOCOL.md").read_bytes()).hexdigest() == (here/"lock.sha256").read_text().split()[0]
archived = pd.read_csv(here.parent/"costs.csv").set_index(["object","sample"])
with np.load(root/"runs/diffusion-replication/query.npz") as data:
    ids = data["ids"].tolist()
    panels = data["panels"]
    movies, eeg = (data[k].astype(float) for k in ["movie","eeg"])
with np.load(root/"runs/diffusion-replication/fit.npz") as data:
    train = data["video"].astype(float)
    cats = np.array([n.rsplit("_",1)[0] for n in data["ids"]])

rows = []
def collect(category,obj,sample,names,proposals,target,tree):
    ix = [ids.index(n) for n in names]
    j = names.index(obj)
    panel = panels[ix[j]]
    center = train[cats==category].mean(0)
    scores = (eeg[ix]-center) @ (movies[ix]-center).T
    sd = scores.std(1,keepdims=True)
    weights = softmax((scores-scores.mean(1,keepdims=True))/np.where(sd>0,sd,1),axis=1)
    shapes = np.einsum("ij,jkc->ikc",weights,np.asarray(proposals,dtype=float))
    costs = np.array([(tree.query(s)[0]**2).mean()+(cKDTree(s).query(target)[0]**2).mean() for s in shapes])
    old = archived.loc[obj,sample]
    np.testing.assert_allclose([costs[j],np.delete(costs,j).mean()],[old.own,old.peer],atol=1e-10,rtol=0)
    for donor,donor_panel,loss in zip(names,panels[ix],costs):
        rows.append(dict(category=category,sample=sample,target=obj,panel=panel,donor=donor,donor_panel=donor_panel,loss=loss))
runpy.run_path(str(gallery/"single_query/run.py"))["main"](inspect_shapes=collect)
frame = pd.DataFrame(rows)
assert len(frame)==1952 and not frame.duplicated(["sample","target","donor"]).any()
frame.to_csv(here/"costs.csv",index=False)
