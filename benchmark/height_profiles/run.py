"""Test local profile transfer with the two targets excluded from the shape prior."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'benchmark/training_shape_directions'))
from decoder import TrainingShapeBasis


def profile(cloud):
    order = np.argsort(cloud[:,1], kind='stable')
    def span(points):
        return np.maximum(np.diff(np.quantile(points[:,[0,2]], [.05,.95], axis=0),axis=0)[0],1e-6)
    return span(cloud), np.stack([span(cloud[ix]) for ix in np.array_split(order,4)])


def edit(base, prior, target):
    ranks = np.argsort(np.argsort(base[:,1],kind='stable'),kind='stable')
    rank = (ranks + .5)/len(base)
    center = base[:,[0,2]].mean(0)
    offsets = base[:,[0,2]] - center
    def change(log_ratio):
        result = base.copy()
        result[:,[0,2]] = center + offsets*np.exp(.5*log_ratio)
        return result
    glob, bands = [np.log(np.clip(t / p,.5,2)) for t,p in zip(target,prior,strict=True)]
    interpolated = np.column_stack([np.interp(rank,[.125,.375,.625,.875],bands[:,i]) for i in range(2)])
    return change(glob), change(interpolated)


def main():
    path = ROOT/'runs/diffusion-replication/fit.npz'
    with path.open('rb') as source:
        assert hashlib.file_digest(source,'sha256').hexdigest() == '9d02306eddf5e8592267d97bb24246a38d54d4824f591a2954ce05b7bb6bd3b1'
    with np.load(path) as f:
        names, clouds = f['ids'],f['points']
    ix = np.random.default_rng(261142).permutation(8192)
    refs,measure,grade = ix[:1024],ix[1024:3072],ix[3072:5120]
    features = [profile(c[measure]) for c in clouds]
    targets = clouds[:,grade]
    trees = [cKDTree(t) for t in targets]
    categories = np.array([n.rsplit('_',1)[0] for n in names])
    rows=[]
    for cat in np.unique(categories):
        members = np.flatnonzero(categories==cat)
        assert len(members)==5
        for a,b in itertools.combinations(members,2):
            trained = np.setdiff1d(members,[a,b])
            base = TrainingShapeBasis.fit(clouds[trained][:,refs]).average
            prior = profile(base)
            edits = {k:edit(base,prior,features[k]) for k in [a,b]}
            for k,peer in [(a,b),(b,a)]:
                scores={}
                for method,surface in [('unchanged',base),('global',edits[k][0]),('local',edits[k][1]),('swapped',edits[peer][1])]:
                    scores[method]=(trees[k].query(surface)[0]**2).mean()+(cKDTree(surface).query(targets[k])[0]**2).mean()
                rows.append(dict(category=cat,object=names[k],donor=names[peer],**scores))
    table=pd.DataFrame(rows)
    assert len(table)==1220 and table.groupby('object').size().eq(4).all()
    table.to_csv(HERE/'costs.csv',index=False)
    means=table.groupby('category')[['local','global','unchanged','swapped']].mean()
    boot=np.random.default_rng(261143).integers(61,size=(10000,61))
    result={}
    local=means.local.to_numpy()
    for control in ['unchanged','global','swapped']:
        ref=means[control].to_numpy()
        dist=100*(1-local[boot].mean(1)/ref[boot].mean(1))
        result[control]=[100*(1-local.mean()/ref.mean()),*np.quantile(dist,[.005,.995])]
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
