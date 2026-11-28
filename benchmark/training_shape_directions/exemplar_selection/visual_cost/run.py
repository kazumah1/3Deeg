import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

here=Path(__file__).resolve().parent
root=here.parents[3]
sys.path.insert(0,str(here.parents[1]))
from decoder import TrainingShapeBasis

assert hashlib.sha256((here/"PROTOCOL.md").read_bytes()).hexdigest()==(here/"lock.sha256").read_text().split()[0]
with np.load(root/"runs/diffusion-replication/fit.npz") as f:
    ids,clouds,movies=f["ids"],f["points"],f["video"].astype(float)
with np.load(root/"benchmark/height_profiles/movies/measurements.npz") as f:
    keys=f["ids"].tolist()
    optical=f["features"][[keys.index(n) for n in ids]].reshape(len(ids),-1)
cats=np.array([s.rsplit("_",1)[0] for s in ids])
groups=np.unique(cats)
order=np.random.default_rng(261142).permutation(8192)
supports,targets=clouds[:,order[:1024]],clouds[:,order[3072:5120]]
support_trees=[cKDTree(s) for s in supports]
target_trees=[cKDTree(t) for t in targets]
old=pd.read_csv(root/"benchmark/height_profiles/direct_eeg/costs.csv").set_index(["object","donor"])

def loss(s,st,t,tt):
    return (tt.query(s)[0]**2).mean()+(st.query(t)[0]**2).mean()

features,labels,bases,meta=[],[],[],[]
for cat in groups:
    members=np.flatnonzero(cats==cat)
    for i,j in combinations(members,2):
        pool=np.setdiff1d(members,[i,j])
        base=TrainingShapeBasis.fit(supports[pool]).average
        tree=cKDTree(base)
        distance=np.array([loss(base,tree,supports[k],support_trees[k]) for k in pool])
        for t,p in [(i,j),(j,i)]:
            ref=loss(base,tree,targets[t],target_trees[t])
            np.testing.assert_allclose(ref,old.loc[(ids[t],ids[p]),"unchanged"],rtol=0,atol=1e-8)
            video=np.sqrt(np.mean((movies[pool]-movies[t])**2,axis=1))
            mask=np.sqrt(np.mean((optical[pool]-optical[t])**2,axis=1))
            features.append(np.column_stack([video,mask,video-video.mean(),mask-mask.mean(),distance,distance*video,distance*mask]))
            labels.append([loss(supports[k],support_trees[k],targets[t],target_trees[t])-ref for k in pool])
            bases.append(ref)
            meta.append((cat,ids[t],ids[p]))
x,y,base=np.asarray(features),np.asarray(labels),np.asarray(bases)
frame=pd.DataFrame(meta,columns=["category","object","donor"])
assert len(frame)==1220
def choose(features,fit):
    tr=features[fit].reshape(-1,features.shape[-1])
    sd=tr.std(0)
    z=(features-tr.mean(0))/np.where(sd>1e-12,sd,1)
    tr=z[fit].reshape(-1,z.shape[-1])
    response=y[fit].ravel()
    penalty=(tr*tr).sum()/len(tr)
    w=np.linalg.solve(tr.T@tr+penalty*np.eye(tr.shape[1]),tr.T@(response-response.mean()))
    pred=z[~fit]@w+response.mean()
    return np.where(pred.min(1)<0,pred.argmin(1),3)
losses=np.column_stack([y,np.zeros(len(y))])+base[:,None]
for fold in range(5):
    test=frame.category.isin(groups[fold::5]).to_numpy()
    ix=np.flatnonzero(test)
    picks=choose(x,~test)
    assert (frame.object.to_numpy()[ix.reshape(-1,2)[:,::-1].ravel()]==frame.donor.to_numpy()[ix]).all()
    for key,choices in [("movie",picks),("exchange",picks.reshape(-1,2)[:,::-1].ravel()),
                        ("support_only",choose(x[:,:,4:5],~test)),("nearest",x[test,:,0].argmin(1))]:
        frame.loc[test,key]=losses[ix,choices]
    frame.loc[test,"edited"]=picks!=3
frame["average"]=base
frame["best"]=losses.min(1)
table=frame.groupby("category")[["movie","exchange","support_only","nearest","average","best"]].mean()
draw=np.random.default_rng(291578).integers(61,size=(10000,61))
out={"edit_count":int(frame.edited.sum()),"target_donor_rows":len(frame)}
for method,ref in [("movie",k) for k in ["average","exchange","support_only","nearest"]]+[("best","average")]:
    a,b=table[method].to_numpy(),table[ref].to_numpy()
    out[method+"_vs_"+ref]=[100*(1-a.mean()/b.mean()),*np.quantile(100*(1-a[draw].mean(1)/b[draw].mean(1)),[.005,.995])]
frame.to_csv(here/"costs.csv",index=False)
(here/"results.json").write_text(json.dumps(out,indent=2)+"\n")
print(out)
