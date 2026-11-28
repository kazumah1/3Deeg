from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==(HERE/'lock.sha256').read_text().split()[0]
eeg = pd.read_csv(HERE.parent/'costs.csv').query('size==2')
optical = pd.read_csv(HERE.parents[2]/'costs.csv')
keys = ['panel','category','object','sample']
df = eeg.merge(optical[keys+['local','swapped']],on=keys,validate='one_to_one')
assert len(df)==488 and set(df.accuracy)=={0,100}
df['hit'] = df.accuracy/100
for replay,archived in [(df.local,df.oracle),((df.local+df.swapped)/2,df.uniform),
                        (df.hit*df.local+(1-df.hit)*df.swapped,df.eeg)]:
    np.testing.assert_allclose(replay,archived,atol=1e-10,rtol=0)
df['correct_cheaper'] = (df.local<df.swapped).astype(float)
def metrics(x):
    p,correct,incorrect,base,observed,cheaper = np.moveaxis(x,-1,0)
    independent = p*correct+(1-p)*incorrect
    gap = incorrect-correct
    return dict(accuracy=p,break_even=np.where(gap>0,(incorrect-base)/np.where(gap>0,gap,1),np.nan),
                independent_gain=100*(1-independent/base),observed_gain=100*(1-observed/base),
                placement_gain=100*(independent-observed)/base,correct_cheaper=cheaper)
result = {}
for (panel,sample),g in df.groupby(['panel','sample']):
    g=g.sort_values(['category','object'])
    cols=['hit','local','swapped','unchanged','eeg','correct_cheaper']
    assert g.groupby('category').size().eq(2).all() and len(g)==122
    cats=g.groupby('category')[cols].mean().to_numpy()
    boot=np.random.default_rng(291510).integers(61,size=(10000,61))
    point=metrics(cats.mean(0))
    draws=metrics(cats[boot].mean(1))
    out={k:[float(v),*np.nanquantile(draws[k],[.005,.995])] for k,v in point.items()}
    out['undefined_break_even_draws']=int(np.isnan(draws['break_even']).sum())
    if (panel,sample)==('new','primary'):
        rng=np.random.default_rng(291511)
        hits=g.hit.to_numpy().reshape(61,2)
        gap=(g.swapped-g.local).to_numpy().reshape(61,2)
        expected=hits.mean()*gap.mean()
        actual=abs((hits*gap).mean()-expected)
        exceed=0
        for _ in range(20000):
            perm=hits[rng.permutation(61)].copy()
            reverse=rng.integers(2,size=61).astype(bool)
            perm[reverse]=perm[reverse,::-1]
            exceed+=abs((perm*gap).mean()-expected)>=actual
        out['two_sided_placement_p']=(1+exceed)/20001
    result[panel+'_'+sample]=out
(HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result['new_primary'],indent=2))
