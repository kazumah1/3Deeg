import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
runs=ROOT/'runs'
with np.load(runs/'repeat-readout/occurrences.npz') as z:
    codes,viewers,keys=z['codes'],z['viewers'],z['keys']
    max_error=float(z['errors'].max())
with np.load(runs/'eeg-viewer-dependence/contributions.npz') as z:
    mass,val,mu,sd=z['mass'],z['validation'],z['train_mean'],z['train_sd']
    np.testing.assert_array_equal(keys,z['keys'])
with np.load(runs/'diffusion-replication/query.npz') as q:
    cats,panels,movies=q['categories'],q['panels'],q['movie'].astype(float)
    pooled_val=val.sum(0)/mass.sum()
    pooled=mu+sd*(codes.mean(2).sum(0)/mass.sum()-pooled_val.mean(0))/(pooled_val-pooled_val.mean(0)).std()
    np.testing.assert_allclose(pooled,q['eeg'],atol=2e-5)
with np.load(runs/'diffusion-replication/fit.npz') as f:
    fitcat=np.array([n.rsplit('_',1)[0] for n in f['ids']]);fitmovie=f['video']
flip=pd.read_csv(HERE.parent/'repeat-pairs.csv').query("panel=='new' and repeat==2").set_index(['viewer','category'])
costs=pd.read_csv(ROOT/'benchmark/height_profiles/movies/costs.csv').query("panel=='new' and sample=='primary'").set_index('object')
records=[];baseline=0
for c in sorted(set(cats)):
    idx=np.flatnonzero((cats==c)&(panels=='new'))
    ctr=fitmovie[fitcat==c].astype(float).mean(0)
    d=movies[idx[0]]-movies[idx[1]]
    for side,k in enumerate(idx):
        sign=1-2*side
        baseline+=int(sign*(pooled[k]-ctr)@d>0)
        for j,v in enumerate(viewers):
            vm=val[j]/mass[j]
            calibrated=mu+sd*(codes[j,k]/mass[j]-vm.mean(0))/(vm-vm.mean(0)).std()
            hits=(1+np.sign(sign*((calibrated-ctr)@d)))/2
            ref=costs.loc[keys[k]]
            records.append(dict(viewer=v,category=c,object=keys[k],flip=int(flip.loc[(v,c),'order_flip']),
                first=hits[0],second=hits[1],agreement=float(hits[0]==hits[1]),unchanged=ref.unchanged,
                cost1=hits[0]*ref.local+(1-hits[0])*ref.swapped,cost2=hits[1]*ref.local+(1-hits[1])*ref.swapped))
assert baseline==75
df=pd.DataFrame(records);df.to_csv(HERE/'decisions.csv',index=False)
result=dict(max_reconstruction_error=max_error,pooled_correct=baseline)
for flag,g in df.groupby('flip'):
    t=g.groupby('category').mean(numeric_only=True)
    boot=np.random.default_rng(261150).integers(len(t),size=(10000,len(t)))
    entry=dict(categories=len(t),viewer_pairs=len(g)//2)
    for metric in ['first','second','agreement']:
        x=100*t[metric].to_numpy()
        entry[metric]=[x.mean(),*np.quantile(x[boot].mean(1),[.005,.995])]
    for metric in ['cost1','cost2']:
        x=t[metric].to_numpy();y=t.unchanged.to_numpy()
        entry[metric]=[100*(1-x.mean()/y.mean()),*np.quantile(100*(1-x[boot].mean(1)/y[boot].mean(1)),[.005,.995])]
    result['reversed' if flag else 'preserved']=entry
print(json.dumps(result,indent=2))
