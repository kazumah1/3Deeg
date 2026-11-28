import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from run import ROOT, HERE, agreement

assert hashlib.sha256((HERE/'AXIS-CHECK.md').read_bytes()).hexdigest()==(HERE/'axis-lock.sha256').read_text().split()[0]
with np.load(ROOT/'runs/diffusion-replication/fit.npz') as f:
    names = f['ids']
    ix = np.random.default_rng(261142).permutation(8192)[1024:3072]
    points = f['points'][:,ix]
with np.load(HERE.parent/'height_profiles/movies/measurements.npz') as f:
    ids = f['ids'].tolist()
    views = f['features'][[ids.index(n) for n in names]]
visual = np.log(views[:,:,0]/views[:,:,1]).mean(1)
span = np.log(np.maximum(1e-6,np.quantile(points,.95,axis=1)-np.quantile(points,.05,axis=1)))
aspect = span.sum(1,keepdims=True)/2-1.5*span
cats = np.array([n.rsplit('_',1)[0] for n in names])
values = []
for c in sorted(set(cats)):
    a,b = np.array(list(itertools.combinations(np.flatnonzero(cats==c),2))).T
    values.append(agreement((visual[a]-visual[b])[:,None],aspect[a]-aspect[b]).mean(0))
v = np.array(values)
axes = np.argmax(np.rint((v.sum(0)-v)*20),axis=1)
acc = v[np.arange(len(v)),axes]
assert np.isclose(v[:,1].mean(),json.loads((HERE/'results.json').read_text())['visible'][0])
boot = np.random.default_rng(291506).integers(61,size=(10000,61))
result = {'axis_counts_xyz':np.bincount(axes,minlength=3).tolist()}
for k,x in [('accuracy',acc),('gain_over_y',acc-v[:,1])]:
    result[k] = [x.mean(),*np.quantile(x[boot].mean(1),[.005,.995])]
(HERE/'axis-results.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
