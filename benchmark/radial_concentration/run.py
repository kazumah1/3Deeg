from itertools import combinations
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'height_profiles/direct_eeg'))
from test_width import ROOT, forecast, gram, neural_kernels, slopes

def radial(cloud):
    xyz=cloud.astype(float)
    radius=np.linalg.norm(xyz-xyz.mean(0),axis=1)
    q50,q90=np.quantile(radius,[.5,.9])
    return np.log(q50/q90)

with np.load(ROOT/'runs/diffusion-replication/fit.npz') as f:
    ids,clouds,video=f['ids'],f['points'],f['video'].astype(float)
cats=np.array([s.rsplit('_',1)[0] for s in ids])
groups=np.unique(cats)
with np.load(here.parent/'height_profiles/movies/measurements.npz') as f:
    keys=f['ids'].tolist()
    optical=f['features'][[keys.index(s) for s in ids]].reshape(len(ids),-1)
y=np.array([radial(c) for c in clouds])
rot,_=np.linalg.qr(np.random.default_rng(3).normal(size=(3,3)))
np.testing.assert_allclose([radial(3*(c@rot)+[1,2,-4]) for c in clouds],y,rtol=0,atol=1e-12)
centered=y.copy()
for cat in groups:
    centered[cats==cat]-=centered[cats==cat].mean()
order=np.random.default_rng(261142).permutation(8192)
measures=[np.array([radial(c[ix]) for c in clouds]) for ix in (order[1024:3072],order[3072:5120])]
neural,schedule=neural_kernels(ids,cats)
embedding=[gram(video,cats)]
held_predictions={k:np.full(len(ids),np.nan) for k in ("eeg","schedule","embedding","silhouette")}
rows=[]
for fold in range(5):
    hold=groups[fold::5]
    fit=~np.isin(cats,hold)
    pred={k:forecast(kernel,fit,centered) for k,kernel in [('eeg',neural),('schedule',schedule),('embedding',embedding)]}
    pred['silhouette']=(optical@slopes(optical[fit],y[fit,None],cats[fit])).ravel()
    for k,v in pred.items():
        held_predictions[k][~fit]=v[~fit]
    for cat in hold:
        for a,b in combinations(np.flatnonzero(cats==cat),2):
            directions=[np.sign(m[a]-m[b]) for m in measures]
            for sample,truth in enumerate(directions):
                row=dict(category=cat,sample=sample,stable=(1+directions[0]*directions[1])/2)
                for k,v in pred.items():
                    row[k]=(1+truth*np.sign(v[a]-v[b]))/2
                rows.append(row)
df=pd.DataFrame(rows)
assert df.groupby(['category','sample']).size().eq(10).all() and len(df)==1220
df['eeg_minus_schedule']=df.eeg-df.schedule
draw=np.random.default_rng(291559).integers(61,size=(10000,61))
out={}
for sample,g in df.groupby('sample'):
    table=g.groupby('category').mean(numeric_only=True)
    out[str(sample)]={}
    for k in ['eeg','schedule','eeg_minus_schedule','embedding','silhouette','stable']:
        v=table[k].to_numpy()*100
        out[str(sample)][k]=[v.mean(),*np.quantile(v[draw].mean(1),[.005,.995])]
(here/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
