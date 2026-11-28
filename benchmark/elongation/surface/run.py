"""Grade fixed-size volume-preserving elongation edits."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0,str(ROOT/'benchmark/training_shape_directions'))
from decoder import TrainingShapeBasis


def elongation(cloud):
    eig = np.linalg.eigvalsh(np.cov(cloud.T))
    return .5*np.log(eig[-1]/eig[-2])


def cost(shape, target, tree):
    return (tree.query(shape)[0]**2).mean() + (cKDTree(shape).query(target)[0]**2).mean()


def main():
    previous = pd.read_csv(ROOT/'benchmark/diffusion_replication/object-scores.csv').set_index(['object','sample'])
    pairs = [r for r in json.loads((HERE.parent/'pair-scores.json').read_text()) if r['sample']=='all']
    direct = {r['first']:r for r in json.loads((HERE.parent/'direct/predictions.json').read_text())}
    packed = ROOT/'data/neuro-3d/packed'
    ids = json.loads((packed/'objects.json').read_text())['objects']
    raw = np.load(packed/'geometry_point_cloud_simple.npy',mmap_mode='r')
    a = np.random.default_rng(0).choice(8192,2048,replace=False)
    b = np.random.default_rng(261127).choice(np.setdiff1d(np.arange(8192),a),2048,replace=False)
    other = np.setdiff1d(np.arange(8192),np.r_[a,b])
    with np.load(ROOT/'runs/diffusion-replication/fit.npz') as f:
        train, names = f['points'], f['ids'].tolist()
    rows = []
    for cat in sorted({p['category'] for p in pairs}):
        fit = train[[i for i,n in enumerate(names) if n.rsplit('_',1)[0]==cat]]
        assert len(fit)==5
        base = TrainingShapeBasis.fit(fit[:,a]).average
        axis = np.linalg.eigh(np.cov(base.T))[1][:,-1]
        mag = np.median([abs(elongation(x)-elongation(y)) for x,y in itertools.combinations(fit,2)])/2
        center = base.mean(0)
        parallel = np.outer((base-center)@axis,axis)
        perpendicular = base-center-parallel
        shapes = {s:center+np.exp(2*s*mag/3)*parallel+np.exp(-s*mag/3)*perpendicular for s in [-1,1]}
        shapes[0]=base
        for p in (r for r in pairs if r['category']==cat):
            objects = [p['first'],p['second']]
            targets = raw[[ids.index(n) for n in objects],:,:3].astype(float)
            targets -= targets.mean(1,keepdims=True)
            targets = (targets/np.linalg.norm(targets,axis=2).max(1)[:,None,None]).astype('float32')
            estimates = dict(p['predictions'],oracle=elongation(targets[0,other])-elongation(targets[1,other]))
            if p['panel']=='new':
                d=direct[objects[0]]
                assert d['second']==objects[1]
                estimates['direct_eeg']=d['eeg']
            for j,n in enumerate(objects):
                for sample,indices in [('primary',a),('second',b)]:
                    t=targets[j,indices]
                    tree=cKDTree(t)
                    costs={s:cost(shape,t,tree) for s,shape in shapes.items()}
                    assert abs(costs[0]-previous.loc[(n,sample),'average'])<1e-8
                    for method, value in estimates.items():
                        s=int(np.sign(value))*(1-2*j)
                        rows.append(dict(panel=p['panel'],category=cat,object=n,sample=sample,method=method,
                                         unchanged=costs[0],assigned=costs[s],reversed=costs[-s]))
    frame=pd.DataFrame(rows)
    frame.to_csv(HERE/'object-costs.csv',index=False)
    boot=np.random.default_rng(261141).integers(61,size=(10000,61))
    output={}
    for (panel,sample,method),g in frame.groupby(['panel','sample','method']):
        by=g.groupby('category')[['unchanged','assigned','reversed']].mean()
        assert len(g)==122 and len(by)==61
        result={}
        x=by.assigned.to_numpy()
        for control in ['unchanged','reversed']:
            y=by[control].to_numpy()
            result[control]=[100*(1-x.mean()/y.mean()),*np.quantile(100*(1-x[boot].mean(1)/y[boot].mean(1)),[.005,.995])]
        output.setdefault(panel,{}).setdefault(sample,{})[method]=result
    print(json.dumps(output,indent=2))


if __name__=='__main__':
    main()
