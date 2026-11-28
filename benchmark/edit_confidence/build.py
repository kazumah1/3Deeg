"""Export only derived confidence features, calibration labels and grading costs."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
root=here.parents[1]
runs=root/'runs'
with np.load(runs/'repeat-readout/occurrences.npz') as z:
    occurrence=z['codes']; keys=z['keys']
with np.load(runs/'eeg-viewer-dependence/contributions.npz') as z:
    np.testing.assert_array_equal(keys,z['keys'])
    mass=z['mass'].sum()
    val=z['validation'].sum(0)/mass
    query=z['train_mean']+z['train_sd']*(occurrence.sum(0)/mass-val.mean(0))/(val-val.mean(0)).std()
with np.load(runs/'diffusion-replication/query.npz') as z:
    np.testing.assert_array_equal(keys,z['ids'])
    np.testing.assert_allclose(query.mean(1),z['eeg'],rtol=0,atol=2e-5)
    movies=z['movie'].astype(float); cats=z['categories']; panels=z['panels']
with np.load(runs/'diffusion-replication/fit.npz') as z:
    fit=z['video']; fitcat=np.array([k.rsplit('_',1)[0] for k in z['ids']])
gallery=root/'benchmark/height_profiles/movies/gallery/single_query'
ledger=pd.read_csv(gallery/'costs.csv').query('size==2').set_index(['object','sample'])
def key_for(name):
    return hashlib.sha256(('confidence-v1/'+name).encode()).hexdigest()[:16]
inputs=[]; calibration=[]; grading=[]
for panel in ['original','new']:
    for group,cat in enumerate(sorted(set(cats))):
        idx=np.flatnonzero((cats==cat)&(panels==panel))
        center=fit[fitcat==cat].astype(float).mean(0)
        margins=(query[idx]-center)@(movies[idx[0]]-movies[idx[1]])
        for side,k in enumerate(idx):
            raw=margins[side]
            assert raw.mean()!=0
            m=raw*np.sign(raw.mean())
            key=key_for(keys[k])
            inp=dict(key=key,first=m[0],second=m[1])
            primary=ledger.loc[(keys[k],'primary')]
            assert primary.accuracy==100*(side==int(raw.mean()<0))
            if panel=='original':
                calibration.append(dict(**inp,benefit=primary.unchanged-primary.eeg))
                continue
            inputs.append(inp)
            for sample in ['primary','second']:
                ref=ledger.loc[(keys[k],sample)]
                grading.append(dict(key=key,group=group,sample=sample,base=ref.unchanged,edit=ref.eeg,schedule=ref.timing))
for name,rows in [('inputs',inputs),('calibration',calibration),('grading',grading)]:
    frame=pd.DataFrame(rows).sort_values('key',kind='stable')
    frame.to_csv(here/(name+'.csv'),index=False)
assert len({row['key'] for row in inputs+calibration})==244
