from itertools import permutations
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
assert hashlib.sha256((here/"SHARED-AXIS.md").read_bytes()).hexdigest() == (here/"shared.sha256").read_text().split()[0]
archived = pd.read_csv(here.parent/"costs.csv").set_index(["object","sample"])
with np.load(root/"runs/diffusion-replication/query.npz") as f:
    ids = f["ids"].tolist()
    eeg, timing, movies = (f[k].astype(float) for k in ["eeg","timing","movie"])
with np.load(root/"runs/diffusion-replication/fit.npz") as f:
    train = f["video"].astype(float)
    cats = np.array([n.rsplit("_",1)[0] for n in f["ids"]])
perms = np.array(list(permutations(range(4))))
def weights(x):
    scale = x.std(-1,keepdims=True)
    return softmax(x/np.where(scale>1e-12,scale,1),axis=-1)

def project(x,d):
    norm = (d*d).sum(-1,keepdims=True)
    return x-d*(x*d).sum(-1,keepdims=True)/np.where(norm>0,norm,1)

rows = []
def grade(cat,obj,sample,names,proposals,target,tree):
    ix = [ids.index(n) for n in names]
    j = names.index(obj)
    center = train[cats==cat].mean(0)
    visual = movies[ix]-center
    x = (eeg[ix]-center) @ visual.T
    d = (timing[ix]-center) @ visual.T
    x -= x.mean(1,keepdims=True)
    d -= d.mean(1,keepdims=True)
    residual = project(x,d)
    np.testing.assert_allclose((residual*d).sum(1),0,atol=1e-9)
    def losses(scores):
        shapes = np.einsum("ij,jkc->ikc",weights(scores),np.asarray(proposals,dtype=float))
        return np.array([(tree.query(s)[0]**2).mean()+(cKDTree(s).query(target)[0]**2).mean() for s in shapes])
    original = losses(x)
    adjusted = losses(residual)
    peers = np.arange(4)!=j
    ref = archived.loc[obj,sample]
    np.testing.assert_allclose([original[j],original[peers].mean()],[ref.own,ref.peer],atol=1e-10,rtol=0)
    random = losses(project(x[j],d[j][perms]))
    np.testing.assert_allclose(random[0],adjusted[j],atol=1e-12,rtol=0)
    shared = losses(project(x,d[j]))
    np.testing.assert_allclose(shared[j],adjusted[j],atol=1e-12,rtol=0)
    power = x[j]@x[j]
    rows.append(dict(category=cat,object=obj,sample=sample,adjusted=adjusted[j],peer=adjusted[peers].mean(),
                     shared_peer=shared[peers].mean(),unchanged=ref.unchanged,original=ref.own,random=random.mean(),
                     removed=1-residual[j]@residual[j]/power if power else 0))
runpy.run_path(str(gallery/"single_query/run.py"))["main"](inspect_shapes=grade)
frame = pd.DataFrame(rows)
assert len(frame)==488 and not frame.duplicated(["sample","object"]).any()
draw = np.random.default_rng(291569).integers(61,size=(10000,61))
out = {}
for sample,part in frame.groupby("sample"):
    table = part.groupby("category").mean(numeric_only=True)
    stats = {"mean_removed_pct":100*table.removed.mean()}
    for key in ["peer","shared_peer","unchanged","original","random"]:
        a,b = table.adjusted.to_numpy(),table[key].to_numpy()
        stats[key] = [100*(1-a.mean()/b.mean()),*np.quantile(100*(1-a[draw].mean(1)/b[draw].mean(1)),[.005,.995])]
    out[sample] = stats
frame.to_csv(here/"costs.csv",index=False)
(here/"results.json").write_text(json.dumps(out,indent=2)+"\n")
print(out)
