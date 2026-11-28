from pathlib import Path
import hashlib
import json
import runpy
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
root=here.parents[3]
gallery=root/"benchmark/height_profiles/movies/gallery"
source=runpy.run_path(str(gallery/"single_query/run.py"))
spans=source["spans"]
assert hashlib.sha256((here/"PROTOCOL.md").read_bytes()).hexdigest()==(here/"lock.sha256").read_text().split()[0]
with np.load(root/"runs/diffusion-replication/fit.npz") as z:
    x=z["video"].astype(float)
    y=np.stack([np.log(spans(c)).ravel() for c in z["points"]])
    train_ids=z["ids"].tolist()
cats=np.array([n.rsplit("_",1)[0] for n in train_ids])
for c in np.unique(cats):
    ix=cats==c
    x[ix]-=x[ix].mean(0)
    y[ix]-=y[ix].mean(0)
gram=x@x.T
slope=x.T@np.linalg.solve(gram+np.eye(len(x))*gram.diagonal().mean(),y)
with np.load(root/"runs/diffusion-replication/query.npz") as z:
    ids=z["ids"].tolist()
    forecast=z["movie"].astype(float)@slope
assert set(ids).isdisjoint(train_ids) and len(ids)==244
packed=root/"data/neuro-3d/packed"
raw=np.load(packed/"geometry_point_cloud_simple.npy",mmap_mode="r")
names=json.loads((packed/"objects.json").read_text())["objects"]
a=np.random.default_rng(0).choice(8192,2048,replace=False)
b=np.random.default_rng(261127).choice(np.setdiff1d(np.arange(8192),a),2048,replace=False)
measure=np.random.default_rng(291580).choice(np.setdiff1d(np.arange(8192),np.r_[a,b]),2048,replace=False)
measured={}
for n in ids:
    cloud=raw[names.index(n),:,:3].astype(float)
    cloud-=cloud.mean(0)
    measured[n]=np.log(spans((cloud/np.linalg.norm(cloud,axis=1).max())[measure])).ravel()
costs=pd.read_csv(gallery/"joint_four/blend/one_target/assignment_reference/movie/costs.csv").set_index(["sample","target","donor"])
base=pd.read_csv(gallery/"joint_four/blend/one_target/costs.csv").set_index(["sample","object"])
rows=[]
choices={}
def center(v):
    return v-v.mean(0)
def grade(cat,obj,sample,keys,shapes,target,tree):
    key=tuple(keys)
    if key not in choices:
        profiles=center(np.array([np.log(spans(s)).ravel() for s in shapes]))
        def select(query):
            return ((center(query)[:,None]-profiles)**2).sum(2).argmin(1)
        choices[key]=(select(forecast[[ids.index(n) for n in keys]]),select(np.stack([measured[n] for n in keys])))
    selected,privileged=choices[key]
    j=keys.index(obj)
    loss=costs.loc[[(sample,obj,n) for n in keys],"loss"].to_numpy()
    rows.append(dict(sample=sample,category=cat,object=obj,pick=keys[selected[j]],movie=loss[selected[j]],
                     exchange=loss[selected[np.arange(4)!=j]].mean(),linked=loss[j],measured=loss[privileged[j]],
                     unchanged=base.loc[(sample,obj),"unchanged"]))
source["main"](inspect_shapes=grade)
df=pd.DataFrame(rows)
assert len(df)==488 and len(choices)==61 and not df.duplicated(["sample","object"]).any()
out={}
draw=np.random.default_rng(291581).integers(61,size=(10000,61))
for sample,g in df.groupby("sample"):
    m=g.groupby("category").mean(numeric_only=True)
    result={"changed_from_linked":int((g.pick!=g.object).sum())}
    for method,ref in [("movie","linked"),("movie","exchange"),("movie","unchanged"),("measured","linked"),("measured","unchanged")]:
        v,w=m[method].to_numpy(),m[ref].to_numpy()
        result[method+"_vs_"+ref]=[100*(1-v.mean()/w.mean()),*np.quantile(100*(1-v[draw].mean(1)/w[draw].mean(1)),[.005,.995])]
    out[sample]=result
df.to_csv(here/"costs.csv",index=False)
(here/"results.json").write_text(json.dumps(out,indent=2)+"\n")
print(out["primary"])
