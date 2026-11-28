"""Test agreement and the surface consequences of a single measured aspect ratio."""
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'training_shape_directions'))
from decoder import TrainingShapeBasis

def aspect(clouds):
    spans = np.quantile(clouds,.95,axis=1)-np.quantile(clouds,.05,axis=1)
    return np.log(np.maximum(spans,1e-6)) @ np.array([.5,-1,.5])

def agreement(left,right):
    return .5*(1+np.sign(left)*np.sign(right))

def edit(base,delta):
    center = base.mean(0)
    d = np.clip(delta/2,-np.log(2),np.log(2))
    return center+(base-center)*np.exp(d*np.array([1,-2,1])/3)

def main():
    assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==(HERE/'lock.sha256').read_text().split()[0]
    with np.load(ROOT/'runs/diffusion-replication/fit.npz') as data:
        names,clouds = data['ids'],data['points']
    with np.load(HERE.parent/'height_profiles/movies/measurements.npz') as m:
        ids = m['ids'].tolist()
        features = m['features'][[ids.index(n) for n in names]]
    visual = np.log(features[:,:,0]/features[:,:,1]).mean(1)
    idx = np.random.default_rng(261142).permutation(8192)
    refs,measure,grade = idx[:1024],idx[1024:3072],idx[3072:5120]
    targets = clouds[:,grade]
    trees = [cKDTree(t) for t in targets]
    mesh,check = aspect(clouds[:,measure]),aspect(targets)
    cats = np.array([n.rsplit('_',1)[0] for n in names])
    rows = []
    for category in np.unique(cats):
        members = np.flatnonzero(cats==category)
        assert len(members)==5
        for a,b in itertools.combinations(members,2):
            base = TrainingShapeBasis.fit(clouds[np.setdiff1d(members,[a,b])][:,refs]).average
            for k,p in [(a,b),(b,a)]:
                diff = mesh[k]-mesh[p]
                row = dict(category=category,object=names[k],donor=names[p],
                           stable=agreement(diff,check[k]-check[p]),visible=agreement(diff,visual[k]-visual[p]))
                for label,s in [('unchanged',base),('mesh',edit(base,diff)),('mesh_swap',edit(base,-diff)),
                                ('movie',edit(base,visual[k]-visual[p])),('movie_swap',edit(base,visual[p]-visual[k]))]:
                    row[label]=(trees[k].query(s)[0]**2).mean()+(cKDTree(s).query(targets[k])[0]**2).mean()
                rows.append(row)
    frame = pd.DataFrame(rows)
    prior = pd.read_csv(HERE.parent/'height_profiles/costs.csv')
    merged = frame.merge(prior,on=['category','object','donor'],validate='one_to_one')
    assert len(merged)==len(frame)==1220
    np.testing.assert_allclose(merged.unchanged_x,merged.unchanged_y,atol=1e-12,rtol=0)
    means = frame.groupby('category').mean(numeric_only=True)
    draws = np.random.default_rng(291505).integers(61,size=(10000,61))
    result = {}
    def record(key,estimate,boot):
        result[key]=[float(estimate),*np.quantile(boot,[.005,.995]).tolist()]
    for key in ['stable','visible']:
        x=means[key].to_numpy()
        record(key,x.mean(),x[draws].mean(1))
    for key in ['mesh','movie']:
        x=means[key].to_numpy()
        for ref in ['unchanged',key+'_swap']:
            y=means[ref].to_numpy()
            record(key+'_vs_'+ref,100*(1-x.mean()/y.mean()),100*(1-x[draws].mean(1)/y[draws].mean(1)))
    frame.to_csv(HERE/'costs.csv',index=False)
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':
    main()
