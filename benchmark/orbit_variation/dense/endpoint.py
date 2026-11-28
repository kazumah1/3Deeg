from pathlib import Path
from itertools import combinations
import hashlib
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
assert hashlib.sha256((HERE/'ENDPOINT-CHECK.md').read_bytes()).hexdigest()==(HERE/'endpoint-lock.sha256').read_text().split()[0]
with np.load(HERE/'frames.npz') as f:
    x=f['features'];ids=f['ids']
identical=(x[:,1:]==x[:,:-1]).all(2).mean(0)
a=np.log(x[:,:,0]/x[:,:,1])
central=a[:,5:35]
props=np.array([a.std(1),central.std(1),central[:,::2].std(1),central[:,1::2].std(1)]).T
cats=np.array([k.rsplit('_',1)[0] for k in ids])
rows=[]
for c in np.unique(cats):
    pairs=np.array(list(combinations(np.flatnonzero(cats==c),2)))
    delta=props[pairs[:,0]]-props[pairs[:,1]]
    rows.append([(1+np.sign(delta[:,i])*np.sign(delta[:,j])).mean()/2 for i,j in [(0,1),(2,3)]])
r=np.array(rows)
boot=np.random.default_rng(291520).integers(len(r),size=(10000,len(r)))
out=dict(same_outline_as_previous=identical.tolist())
for j,k in enumerate(['full_vs_middle','middle_grid_stability']):
    out[k]=[r[:,j].mean(),*np.quantile(r[:,j][boot].mean(1),[.005,.995])]
(HERE/'endpoint-results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
