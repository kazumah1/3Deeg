from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
gallery = here.parents[1]
assert hashlib.sha256((here/'PROTOCOL.md').read_bytes()).hexdigest() == (here/'lock.sha256').read_text().split()[0]
draws = np.random.default_rng(291603).integers(61,size=(10000,61))
def summarize(values):
    return [values[0], *np.quantile(values[1:], [.005,.995])]
rows = []
for panel,src in [('original',here.parent/'transfer'),('second',gallery)]:
    coef = pd.read_csv(src/'assignments.csv').set_index('category')
    losses = pd.read_csv(src/'costs.csv')
    assert len(coef)==61 and coef.index.is_unique
    assert set(losses.object) == set(coef['first']) | set(coef['second'])
    assert not losses.duplicated(['sample','object']).any()
    for (sample,cat),g in losses.groupby(['sample','category']):
        r=coef.loc[cat]
        assert set(g.object)=={r['first'],r['second']}
        assert np.isclose(r.eeg,-r.reversed) and np.sign(r.eeg)==r.hard
        linked=g.eeg if r.eeg>=0 else g.reversed
        rows.append(dict(panel=panel,sample=sample,category=cat,linked=linked.mean(),
                         deployed=g.eeg.mean(),base=g.unchanged.mean()))
ledger=pd.DataFrame(rows)
ledger.to_csv(here/'categories.csv',index=False)
out={}
for sample,epoch in ledger.groupby('sample'):
    parts={}
    for panel,data in epoch.groupby('panel'):
        data=data.sort_values('category')
        assert len(data)==61
        def mean(k):
            v=data[k].to_numpy()
            return np.r_[v.mean(),v[draws].mean(axis=1)]
        b,l,d=map(mean,['base','linked','deployed'])
        parts[panel]={'linked':100*(b-l)/b,'deployed':100*(b-d)/b,'penalty':100*(d-l)/b}
        out[sample+'_'+panel]={k:summarize(v) for k,v in parts[panel].items()}
        out[sample+'_'+panel]['linked_beats_base']=int((data.linked<data.base).sum())
    out[sample+'_second_minus_original']={k:summarize(parts['second'][k]-v) for k,v in parts['original'].items()}
(here/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k.startswith('primary')},indent=2))
