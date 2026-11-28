import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
runs=ROOT/'runs'
rows=pd.read_csv(runs/'repeat-gallery/source-hashes.csv.gz')
with np.load(runs/'eeg-viewer-dependence/contributions.npz') as z:
    viewers=z['viewers']
    seq={}
    for v in viewers:
        order=tuple(rows[rows.viewer==v].sort_values('row').object)
        seq.setdefault(order,[]).append(int(v))
    common=max(seq.values(),key=len)
    groups={'common':common,'other':[int(v) for v in viewers if v not in common],'all':viewers.tolist()}
    assert len(groups['common'])==len(groups['other'])==5
    codes={}
    for name,g in groups.items():
        use=np.isin(viewers,g)
        mass=z['mass'][use].sum()
        val=z['validation'][use].sum(0)/mass
        center=val.mean(0)
        codes[name]=z['train_mean']+z['train_sd']*(z['query'][use].sum(0)/mass-center)/(val-center).std()
    keys=z['keys']
with np.load(runs/'diffusion-replication/query.npz') as q:
    np.testing.assert_array_equal(q['ids'],keys)
    np.testing.assert_allclose(q['eeg'],codes['all'],atol=2e-5)
    cats,panels,movies=q['categories'],q['panels'],q['movie'].astype(float)
with np.load(runs/'diffusion-replication/fit.npz') as f:
    fitcats=np.array([n.rsplit('_',1)[0] for n in f['ids']])
    fit=f['video'].astype(float)
ledger=pd.read_csv(ROOT/'benchmark/height_profiles/movies/costs.csv').set_index(['object','sample'])
boot=np.random.default_rng(261149).integers(61,size=(10000,61))
decisions=[]
for cat in sorted(set(cats)):
    idx=np.flatnonzero((cats==cat)&(panels=='new'))
    assert len(idx)==2
    center=fit[fitcats==cat].mean(0)
    for label,eeg in codes.items():
        for j,i in enumerate(idx):
            scores=(movies[idx]-center)@(eeg[i]-center)
            win=np.mean(np.flatnonzero(scores==scores.max())==j)
            decisions.append(dict(category=cat,object=keys[i],group=label,correct=win))
df=pd.DataFrame(decisions)
df.to_csv(HERE/'decisions.csv',index=False)
out={'viewers':groups}
accs={}
for group,g in df.groupby('group'):
    acc=g.groupby('category').correct.mean().to_numpy()*100
    accs[group]=acc
    out[group]={'accuracy':[acc.mean(),*np.quantile(acc[boot].mean(1),[.005,.995])]}
    for sample in ['primary','second']:
        t=g.join(ledger.xs(sample,level='sample')[['local','swapped','unchanged']],on='object')
        t['choice']=t.correct*t.local+(1-t.correct)*t.swapped
        m=t.groupby('category')[['choice','unchanged']].mean()
        x,y=m.choice.to_numpy(),m.unchanged.to_numpy()
        out[group][sample]=[100*(1-x.mean()/y.mean()),*np.quantile(100*(1-x[boot].mean(1)/y[boot].mean(1)),[.005,.995])]
assert df.query("group=='all'").correct.sum()==75
d=accs['common']-accs['other']
out['common_minus_other_pp']=[d.mean(),*np.quantile(d[boot].mean(1),[.005,.995])]
print(json.dumps(out,indent=2))
