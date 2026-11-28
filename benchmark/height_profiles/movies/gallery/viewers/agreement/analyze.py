from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
gallery=here.parents[1]
root=gallery.parents[3]
assert hashlib.sha256((here/'PROTOCOL.md').read_bytes()).hexdigest()==(here/'lock.sha256').read_text().split()[0]
with np.load(root/'runs/eeg-viewer-dependence/contributions.npz') as f:
    viewers=f['viewers'].tolist()
    assert viewers==sorted(viewers) and len(set(viewers))==10
    ids=f['keys'].tolist()
    codes=f['query'].astype(float)
with np.load(root/'runs/diffusion-replication/query.npz') as f:
    assert ids==f['ids'].tolist()
    movie=f['movie'].astype(float)
out={}
draw=np.random.default_rng(291605).integers(61,size=(10000,61))
for panel,src in [('original',gallery/'influence/transfer'),('second',gallery)]:
    a=pd.read_csv(src/'assignments.csv').sort_values('category')
    i,j=([ids.index(n) for n in a[k]] for k in ['first','second'])
    d=np.einsum('vij,ij->vi',codes[:,i]-codes[:,j],movie[i]-movie[j])
    signs=[np.sign(d[start::2].sum(0)) for start in (0,1)]
    np.testing.assert_array_equal(np.sign(d.sum(0)),a.hard)
    if panel=='second':
        for group,sign in zip('AB',signs):
            archived=pd.read_csv(gallery/'viewers'/group/'assignments.csv').set_index('category')
            np.testing.assert_array_equal(sign,archived.loc[a.category,'hard'])
    gate=(signs[0]==signs[1]) & (signs[0]!=0)
    out[panel]=dict(edited=int(gate.sum()),correct=int((a.hard.to_numpy()[gate]>0).sum()))
    costs=pd.read_csv(src/'costs.csv')
    for sample,g in costs.groupby('sample'):
        assert g.groupby('category').size().eq(2).all()
        m=g.groupby('category').mean(numeric_only=True).loc[a.category]
        base,eeg,rev=[m[k].to_numpy() for k in ['unchanged','eeg','reversed']]
        def avg(x):
            return np.r_[x.mean(),x[draw].mean(1)]
        policy=avg(np.where(gate,eeg,base))
        rate=avg(gate)
        refs=dict(unchanged=avg(base),always=avg(eeg),reversed=avg(np.where(gate,rev,base)),
                  random=rate*avg(eeg)+(1-rate)*avg(base))
        results={}
        for k,ref in refs.items():
            gain=100*(1-policy/ref)
            results[k]=[gain[0],*np.quantile(gain[1:],[.005,.995])]
        out[panel][sample]=results
(here/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print({k:(v['edited'],v['correct'],v['primary']) for k,v in out.items()})
