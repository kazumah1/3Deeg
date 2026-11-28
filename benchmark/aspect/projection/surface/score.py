"""Use paired differences of orbit-averaged outlines to choose surface edits."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0,str(HERE.parent))
from run import outline
sys.path.insert(0,str(ROOT/'benchmark/training_shape_directions'))
from decoder import TrainingShapeBasis

def project(points):
    return outline(points,2,1,45)

def main():
    assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==(HERE/'lock.sha256').read_text().split()[0]
    folder = ROOT/'benchmark/height_profiles/movies'
    ledger = pd.read_csv(folder/'costs.csv').set_index(['object','sample'])
    split = pd.read_csv(ROOT/'runs/two-box-resplit/split.csv')
    with np.load(folder/'measurements.npz') as f:
        ids = f['ids'].tolist()
        x = f['features']
        visuals = np.log(np.maximum(x[:,:,[0,2,3,4,5]]/x[:,:,1:2],.01)).mean(1)
        missing = (f['areas']==0).sum(1)
    with np.load(ROOT/'runs/diffusion-replication/fit.npz') as f:
        fit_ids,fit = f['ids'],f['points']
    packed = ROOT/'data/neuro-3d/packed'
    keys = json.loads((packed/'objects.json').read_text())['objects']
    raw = np.load(packed/'geometry_point_cloud_simple.npy',mmap_mode='r')
    a = np.random.default_rng(0).choice(8192,2048,replace=False)
    b = np.random.default_rng(261127).choice(np.setdiff1d(np.arange(8192),a),2048,replace=False)
    measure = np.setdiff1d(np.arange(8192),np.r_[a,b])[:2048]
    assert len(np.unique(np.r_[a,b,measure]))==6144
    steps = np.array([0,.15,-.15,.30,-.30])
    flip = np.array([0,2,1,4,3])
    rows = []
    for cat,g in split[split.role=='train'].groupby('category'):
        sel = np.isin(fit_ids,g.object)
        assert sel.sum()==5
        base = TrainingShapeBasis.fit(fit[sel][:,a]).average
        center = base.mean(0)
        surfaces = center+(base-center)*np.exp(steps[:,None,None]*np.array([1,1,-2])/3)
        projections = np.stack([project(s) for s in surfaces])
        diffs = projections-projections[flip]
        trees = [cKDTree(s) for s in surfaces]
        for panel in ['new','original']:
            names = split[(split.category==cat)&(split.role==panel)].object.tolist()
            assert len(names)==2 and not set(names)&set(fit_ids)
            pos = [ids.index(n) for n in names]
            target = raw[[keys.index(n) for n in names],:,:3].astype(float)
            target -= target.mean(1,keepdims=True)
            target = (target/np.linalg.norm(target,axis=2).max(1)[:,None,None]).astype('float32')
            projected = np.stack([project(t[measure]) for t in target])
            actions = {}
            for k,vec in [('movie',visuals[pos]),('projected',projected)]:
                actions[k] = np.argmin(((diffs-(vec[0]-vec[1]))**2).sum(1))
            costs = np.zeros((2,2,len(steps)))
            for si,ix in enumerate([a,b]):
                for j,t in enumerate(target[:,ix]):
                    tree = cKDTree(t)
                    costs[si,j] = [(tree.query(s)[0]**2).mean()+(st.query(t)[0]**2).mean() for s,st in zip(surfaces,trees)]
            actions['oracle'] = np.argmin(costs[0,0]+costs[0,1,flip])
            actions['swapped'] = flip[actions['movie']]
            for si,sample in enumerate(['primary','second']):
                for j,n in enumerate(names):
                    loss = costs[si,j]
                    ref = ledger.loc[(n,sample)]
                    assert abs(ref.unchanged-loss[0])<1e-8
                    row = dict(panel=panel,category=cat,object=n,sample=sample,missing=int(missing[pos[j]]),
                               unchanged=loss[0],local=ref.local)
                    for k,choice in actions.items():
                        action = flip[choice] if j else choice
                        row[k]=loss[action]
                        row[k+'_d']=steps[action]
                    rows.append(row)
    frame = pd.DataFrame(rows)
    assert len(frame)==488
    frame.to_csv(HERE/'costs.csv',index=False)
    result = {}
    boot = np.random.default_rng(291509).integers(61,size=(10000,61))
    for (panel,sample),g in frame.groupby(['panel','sample']):
        means = g.groupby('category').mean(numeric_only=True)
        out = {}
        for name,ref in [('movie','unchanged'),('movie','swapped'),('movie','local'),('projected','unchanged'),('oracle','unchanged')]:
            x,y = means[name].to_numpy(),means[ref].to_numpy()
            out[name+'_vs_'+ref]=[100*(1-x.mean()/y.mean()),*np.quantile(100*(1-x[boot].mean(1)/y[boot].mean(1)),[.005,.995])]
        out['missing_views'] = int(g.missing.sum())
        result[panel+'_'+sample]=out
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['new_second']))
if __name__=='__main__':
    main()
