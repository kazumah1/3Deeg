import json
import sys
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from score import ROOT, spans, slopes

def height_spans(c):
    y=c[:,1]
    if np.ptp(y)==0:
        return np.full((4,2),np.nan)
    labels=np.digitize(y,np.linspace(y.min(),y.max(),5)[1:-1])
    widths=[]
    for j in range(4):
        pts=c[labels==j][:,[0,2]]
        widths.append(np.maximum(np.diff(np.quantile(pts,[.05,.95],axis=0),axis=0)[0],1e-6) if len(pts) else [np.nan,np.nan])
    return np.array(widths)

def signs(x):
    return np.sign(x-x.mean(0))
def accuracy(a,b):
    return (1+(signs(a)*signs(b)).mean())/2
with np.load(ROOT/'runs/diffusion-replication/fit.npz') as f:
    ids,clouds=f['ids'],f['points']
with np.load(here.parent/'measurements.npz') as f:
    keys=f['ids'].tolist()
    x=f['features'][[keys.index(k) for k in ids]].reshape(len(ids),-1)
cats=np.array([n.rsplit('_',1)[0] for n in ids])
groups=np.unique(cats)
order=np.random.default_rng(261142).permutation(8192)
labels={}
for name,measure in [('count',spans),('height',height_spans)]:
    labels[name]=[np.log(np.stack([measure(c[ix]) for c in clouds])) for ix in [slice(None),order[1024:3072],order[3072:5120]]]
complete=np.isfinite(np.stack(labels['height'])).all(axis=(0,2,3))
rows=[]
for fold in range(5):
    hold=groups[fold::5]
    pred={}
    for name,(y,_,_) in labels.items():
        fit=(~np.isin(cats,hold)) & np.isfinite(y).all(axis=(1,2))
        pred[name]=(x@slopes(x[fit],y[fit].reshape(-1,8),cats[fit])).reshape(-1,4,2)
    for cat in hold:
        for a,b in combinations(np.flatnonzero(cats==cat),2):
            r=dict(category=cat,complete=bool(complete[a] and complete[b]))
            for name,(_,first,second) in labels.items():
                r[name]=accuracy(pred[name][a]-pred[name][b],first[a]-first[b])
                r[name+'_stability']=accuracy(first[a]-first[b],second[a]-second[b])
            rows.append(r)
df=pd.DataFrame(rows)
old=json.loads((here.parents[1]/'direct_eeg/components/results.json').read_text())
np.testing.assert_allclose(100*df.groupby('category')['count'].mean().mean(),old['local']['movie'][0],atol=1e-9)
m=df[df.complete].groupby('category').mean(numeric_only=True)
draw=np.random.default_rng(291554).integers(len(m),size=(10000,len(m)))
m['advantage']=m.height-m['count']
out={'complete_objects':int(complete.sum()),'omitted':ids[~complete].tolist(),'pairs':int(df.complete.sum()),'categories':len(m)}
for k in ['height','count','height_stability','count_stability','advantage']:
    v=100*m[k].to_numpy()
    out[k]=[v.mean(),*np.quantile(v[draw].mean(1),[.005,.995])]
(here/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
