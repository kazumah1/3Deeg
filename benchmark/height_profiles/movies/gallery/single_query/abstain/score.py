from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==(HERE/'lock.sha256').read_text().split()[0]
runs=ROOT/'runs'
with np.load(runs/'repeat-readout/occurrences.npz') as z:
    occurrence=z['codes']; keys=z['keys']
with np.load(runs/'eeg-viewer-dependence/contributions.npz') as z:
    np.testing.assert_array_equal(keys,z['keys'])
    mass=z['mass'].sum()
    val=z['validation'].sum(0)/mass
    codes=z['train_mean']+z['train_sd']*(occurrence.sum(0)/mass-val.mean(0))/(val-val.mean(0)).std()
with np.load(runs/'diffusion-replication/query.npz') as z:
    np.testing.assert_array_equal(keys,z['ids'])
    np.testing.assert_allclose(codes.mean(1),z['eeg'],rtol=0,atol=2e-5)
    movies=z['movie'].astype(float); cats=z['categories']; panels=z['panels']
with np.load(runs/'diffusion-replication/fit.npz') as z:
    fit=z['video'].astype(float); fitcat=[k.rsplit('_',1)[0] for k in z['ids']]
rows=[]
for panel in ['original','new']:
    for cat in sorted(set(cats)):
        idx=np.flatnonzero((panels==panel)&(cats==cat))
        assert len(idx)==2
        center=fit[np.array(fitcat)==cat].mean(0)
        margins=(codes[idx]-center)@(movies[idx[0]]-movies[idx[1]])
        for side,i in enumerate(idx):
            m=margins[side]
            hit=(1+np.sign((1-2*side)*m))/2
            rows.append(dict(object=keys[i],category=cat,panel=panel,agree=m[0]*m[1]>0,
                             correct=(1+np.sign((1-2*side)*m.mean()))/2,first=hit[0],second=hit[1]))
decisions=pd.DataFrame(rows)
np.testing.assert_array_equal(decisions.query("panel=='new'")[['correct','first','second']].sum(),[75,67,70])
ledger=pd.read_csv(HERE.parent/'costs.csv').query('size==2')
df=ledger.merge(decisions,on=['panel','category','object'],validate='many_to_one')
optical=pd.read_csv(HERE.parents[2]/'costs.csv')
df=df.merge(optical[['object','sample','local','swapped']],on=['object','sample'],validate='one_to_one')
assert len(df)==488
np.testing.assert_allclose(df.correct*100,df.accuracy)
np.testing.assert_allclose(df.correct*df.local+(1-df.correct)*df.swapped,df.eeg,atol=1e-10,rtol=0)
cal=df.query("panel=='original' and sample=='primary'").copy()
cal['benefit']=cal.unchanged-cal.eeg
ev=df.query("panel=='new'").copy()
ev['fixed']=ev.agree
for cat in set(cats):
    train=cal[cal.category!=cat]
    assert len(train)==120
    action=train.groupby('agree').benefit.mean().gt(0)
    mask=ev.category==cat
    ev.loc[mask,'learned']=ev.loc[mask,'agree'].map(action).fillna(False)
ev.to_csv(HERE/'decisions.csv',index=False)
rng=np.random.default_rng(291512)
boot=rng.integers(61,size=(10000,61))
result={}
for sample,g in ev.groupby('sample'):
    for key in ['fixed','learned']:
        gate=g[key].astype(bool)
        t=g.assign(gate=gate.astype(float),choice=np.where(gate,g.eeg,g.unchanged),
                   schedule_gate=np.where(gate,g.timing,g.unchanged)).groupby('category').mean(numeric_only=True)
        def avg(k):
            x=t[k].to_numpy()
            return np.r_[x.mean(),x[boot].mean(1)]
        rate=avg('gate')
        controls={'unchanged':avg('unchanged'),'always':avg('eeg'),'schedule':avg('schedule_gate'),
                  'random':rate*avg('eeg')+(1-rate)*avg('unchanged')}
        out={'edits':int(gate.sum()),'accepted_correct':int(g.correct[gate].sum()),
             'rejected_correct':int(g.correct[~gate].sum())}
        for k,c in controls.items():
            gain=100*(1-avg('choice')/c)
            out[k]=[gain[0],*np.quantile(gain[1:],[.005,.995])]
        result[sample+'_'+key]=out
(HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
