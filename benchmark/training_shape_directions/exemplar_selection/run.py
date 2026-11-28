from pathlib import Path
import json
import sys
import hashlib

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.spatial import cKDTree

here=Path(__file__).resolve().parent
root=here.parents[2]
sys.path.insert(0,str(here.parent))
from decoder import correspond
assert hashlib.sha256((here/"PROTOCOL.md").read_bytes()).hexdigest()==(here/"lock.sha256").read_text().split()[0]
with np.load(root/"runs/diffusion-replication/fit.npz") as f:
    fit_ids,clouds,visual=f["ids"],f["points"],f["video"].astype(float)
with np.load(root/"runs/diffusion-replication/query.npz") as f:
    ids,cats,eeg,movie=f["ids"],f["categories"],f["eeg"].astype(float),f["movie"].astype(float)
assert set(ids).isdisjoint(fit_ids) and len(ids)==244
prior=pd.read_csv(root/"benchmark/height_profiles/movies/gallery/joint_four/blend/one_target/costs.csv").set_index(["object","sample"])
packed=root/"data/neuro-3d/packed"
names=json.loads((packed/"objects.json").read_text())["objects"]
raw=np.load(packed/"geometry_point_cloud_simple.npy",mmap_mode="r")
a=np.random.default_rng(0).choice(8192,2048,replace=False)
b=np.random.default_rng(261127).choice(np.setdiff1d(np.arange(8192),a),2048,replace=False)

def cost(shape,tree,target,target_tree):
    return (target_tree.query(shape)[0]**2).mean()+(tree.query(target)[0]**2).mean()

def weights(query,center,support):
    scores=(query-center)@(support-center).T
    sd=scores.std(1,keepdims=True)
    return softmax((scores-scores.mean(1,keepdims=True))/np.where(sd>0,sd,1),axis=1)

rows=[]
for cat in sorted(set(cats)):
    fit=np.array([s.rsplit("_",1)[0]==cat for s in fit_ids])
    test=np.flatnonzero(cats==cat)
    assert fit.sum()==5 and len(test)==4
    support=clouds[fit][:,a]
    trees=[cKDTree(s) for s in support]
    pair=np.array([[cost(s,t,h,u) for h,u in zip(support,trees)] for s,t in zip(support,trees)])
    medoid=pair.sum(1).argmin()
    aligned=correspond(support,medoid).astype(float)
    average=aligned.mean(0)
    center=visual[fit].mean(0)
    w=weights(eeg[test],center,visual[fit])
    choice=(w@pair).argmin(1)
    actual=(weights(movie[test],center,visual[fit])@pair).argmin(1)
    blends=np.einsum("ij,jkc->ikc",w,aligned)
    for j,i in enumerate(test):
        target=raw[names.index(ids[i]),:,:3].astype(float)
        target-=target.mean(0)
        target=(target/np.linalg.norm(target,axis=1).max()).astype("float32")
        for sample,idx in [("primary",a),("second",b)]:
            t=target[idx]
            tree=cKDTree(t)
            costs=np.array([cost(s,u,t,tree) for s,u in zip(support,trees)])
            mixed=np.array([cost(s,cKDTree(s),t,tree) for s in blends])
            base=cost(average,cKDTree(average),t,tree)
            np.testing.assert_allclose(base,prior.loc[(ids[i],sample),"unchanged"],rtol=0,atol=1e-10)
            if sample=="primary":
                best=costs.argmin()
            others=np.arange(4)!=j
            rows.append(dict(category=cat,object=ids[i],sample=sample,selected=costs[choice[j]],
                             peer=costs[choice[others]].mean(),average=base,medoid=costs[medoid],top=costs[w[j].argmax()],
                             movie=costs[actual[j]],best=costs[best],blend=mixed[j],blend_peer=mixed[others].mean()))
df=pd.DataFrame(rows)
assert len(df)==488 and not df.duplicated(["sample","object"]).any()
out={}
draw=np.random.default_rng(291577).integers(61,size=(10000,61))
for sample,part in df.groupby("sample"):
    table=part.groupby("category").mean(numeric_only=True)
    out[sample]={}
    for method,refs in [("selected",["peer","average","medoid","top"]),("movie",["average","medoid"]),("best",["average","medoid"]),("blend",["blend_peer","average","medoid"])]:
        for ref in refs:
            x,y=table[method].to_numpy(),table[ref].to_numpy()
            out[sample][method+"_vs_"+ref]=[100*(1-x.mean()/y.mean()),*np.quantile(100*(1-x[draw].mean(1)/y[draw].mean(1)),[.005,.995])]
df.to_csv(here/"costs.csv",index=False)
(here/"results.json").write_text(json.dumps(out,indent=2)+"\n")
print(out["primary"])
