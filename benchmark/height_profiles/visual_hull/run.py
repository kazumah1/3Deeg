from itertools import product
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

here=Path(__file__).resolve().parent
root=here.parents[2]
assert hashlib.sha256((here/"PROTOCOL.md").read_bytes()).hexdigest()==(here/"lock.sha256").read_text().split()[0]
with np.load(root/"runs/diffusion-replication/fit.npz") as f:
    ids,clouds=f["ids"],f["points"]
order=np.random.default_rng(261142).permutation(8192)
grades={"other":order[1024:3072],"common":order[3072:5120]}
source=np.setdiff1d(np.arange(8192),np.concatenate(list(grades.values())))
assert len(source)==4096
n=32
step=2/n
centers=-1+(np.arange(n)+.5)*step
xx,zz=np.meshgrid(centers,centers,indexing="ij")

def hull(points,views):
    layer=np.clip(np.floor((points[:,1]+1)/step).astype(int),0,n-1)
    volume=np.ones((n,n,n),dtype=bool)
    for angle in np.arange(views)*np.pi/views:
        c,s=np.cos(angle),np.sin(angle)
        observed=points[:,0]*c+points[:,2]*s
        low,high=np.full(n,np.inf),np.full(n,-np.inf)
        np.minimum.at(low,layer,observed)
        np.maximum.at(high,layer,observed)
        projection=(xx*c+zz*s)[:,None,:]
        pad=step*(abs(c)+abs(s))/2
        volume &= (projection>=low[None,:,None]-pad)&(projection<=high[None,:,None]+pad)
    padded=np.pad(volume,1)
    faces=[]
    for axis,side in product(range(3),[-1,1]):
        neighbour=[slice(1,-1)]*3
        neighbour[axis]=slice(2,None) if side==1 else slice(None,-2)
        exposed=volume & ~padded[tuple(neighbour)]
        xyz=centers[np.argwhere(exposed)]
        xyz[:,axis]+=side*step/2
        faces.append(xyz)
    surface=np.concatenate(faces)
    rng=np.random.default_rng(291582)
    return surface[rng.choice(len(surface),1024,replace=len(surface)<1024)],volume

cats=np.array([i.rsplit("_",1)[0] for i in ids])
prior=pd.read_csv(root/"benchmark/radial_concentration/surface/costs.csv").groupby("object").unchanged.mean()
rows=[]
for cat in np.unique(cats):
    ix=np.flatnonzero(cats==cat)
    sets={2:[],10:[]}
    for i in ix:
        small,v2=hull(clouds[i,source],2)
        large,v10=hull(clouds[i,source],10)
        assert not (v10 & ~v2).any()
        for k,shape in [(2,small),(10,large)]:
            sets[k].append((shape,cKDTree(shape)))
    for j,i in enumerate(ix):
        for sample,indices in grades.items():
            t=clouds[i,indices]
            tree=cKDTree(t)
            def loss(pair):
                shape,st=pair
                return (tree.query(shape)[0]**2).mean()+(st.query(t)[0]**2).mean()
            ten=np.array([loss(pair) for pair in sets[10]])
            rows.append(dict(category=cat,object=ids[i],sample=sample,two=loss(sets[2][j]),ten=ten[j],
                             swapped=np.delete(ten,j).mean(),prior=prior.loc[ids[i]]))
df=pd.DataFrame(rows)
assert len(df)==610
draw=np.random.default_rng(291583).integers(61,size=(10000,61))
out={}
for sample,g in df.groupby("sample"):
    m=g.groupby("category").mean(numeric_only=True)
    for ref in (["two","swapped","prior"] if sample=="common" else ["two","swapped"]):
        a,b=m.ten.to_numpy(),m[ref].to_numpy()
        out[sample+"_vs_"+ref]=[100*(1-a.mean()/b.mean()),*np.quantile(100*(1-a[draw].mean(1)/b[draw].mean(1)),[.005,.995])]
df.to_csv(here/"costs.csv",index=False)
(here/"results.json").write_text(json.dumps(out,indent=2)+"\n")
print(out)
