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
    same, = costs[(panels[ix]==panel) & (np.arange(4)!=j)]
    opposite = costs[panels[ix]!=panel]
    assert len(opposite)==2
    old = archived.loc[obj,sample]
    np.testing.assert_allclose([costs[j], (same+opposite.sum())/3],[old.own,old.peer],atol=1e-10,rtol=0)
    rows.append(dict(category=category,object=obj,sample=sample,panel=panel,
                     matched=costs[j],same=same,cross=opposite.mean()))
runpy.run_path(str(gallery/"single_query/run.py"))["main"](inspect_shapes=collect)
frame = pd.DataFrame(rows)
assert len(frame)==488 and not frame.duplicated(["sample","object"]).any()
draw = np.random.default_rng(291567).integers(61,size=(10000,61))
out = {}
for sample,group in frame.groupby("sample"):
    for panel,part in [("all",group),*group.groupby("panel")]:
        table = part.groupby("category").mean(numeric_only=True)
        assert len(table)==61
        for label,num,den,sign in [("same","matched","same",1),("cross","matched","cross",1),("cross_minus_same","cross","same",-1)]:
            a,b = table[num].to_numpy(),table[den].to_numpy()
            effects = sign*100*(1-a[draw].mean(1)/b[draw].mean(1))
            out[f"{sample}_{panel}_{label}"] = [sign*100*(1-a.mean()/b.mean()),*np.quantile(effects,[.005,.995])]
frame.to_csv(here/"costs.csv",index=False)
(here/"results.json").write_text(json.dumps(out,indent=2)+"\n")
print({k:v for k,v in out.items() if k.startswith("primary")})
