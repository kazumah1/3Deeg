from pathlib import Path
import json
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
root=here.parents[5]
with np.load(root/'runs/diffusion-replication/query.npz') as q:
    meta=pd.DataFrame({'object':q['ids'],'category':q['categories'],'panel':q['panels']})
    codes={k:q[k].astype(float) for k in ['eeg','timing','movie']}
with np.load(root/'runs/diffusion-replication/fit.npz') as f:
    assert set(f['ids']).isdisjoint(meta.object) and meta.object.is_unique
ledger=pd.read_csv(root/'benchmark/diffusion_replication/visual-costs.csv').set_index(['arm','category','object'])
rows=[]
for (panel,cat),g in meta.groupby(['panel','category']):
    i,j=g.index
    v=codes['movie'][i]-codes['movie'][j]
    eeg,timing=[(codes[k][i]-codes[k][j])@v for k in ['eeg','timing']]
    assert eeg!=0 and timing!=0
    costs=ledger.loc[[(panel,cat,n) for n in g.object]]
    assert costs.donor.tolist()==g.object.tolist()[::-1]
    a,b=costs[['fusion','fusion_swap']].mean().tolist()
    rows.append(dict(panel=panel,category=cat,hit=eeg>0,eeg=a if eeg>0 else b,
                     exchanged=b if eeg>0 else a,schedule=a if timing>0 else b,unchanged=costs.average.mean()))
frame=pd.DataFrame(rows)
draw=np.random.default_rng(291542).integers(61,size=(10000,61))
def avg(x):
    x=np.asarray(x)
    return np.r_[x.mean(),x[draw].mean(1)]
def summary(x):
    return [x[0],*np.quantile(x[1:],[.005,.995])]
report={}
benefits={}
for panel,g in frame.groupby('panel'):
    g=g.set_index('category').sort_index()
    assert len(g)==61
    benefits[panel]=g.exchanged-g.eeg
    report[panel]={'correct_assignments':int(g.hit.sum())}
    for k in ['exchanged','unchanged','schedule']:
        report[panel][k]=summary(100*(1-avg(g.eeg)/avg(g[k])))
previous=json.loads((here.parent/'results.json').read_text())
for k in ['exchanged','unchanged','schedule']:
    np.testing.assert_allclose(report['new'][k],previous[k],rtol=0,atol=1e-10)
assert benefits['original'].index.equals(benefits['new'].index)
report['original_minus_new_absolute_swap_gain']=summary(avg(benefits['original']-benefits['new']))
(here/'results.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
