from pathlib import Path
import runpy
import json
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
source=runpy.run_path(str(here.parent/'score.py'))
cats=source['cats']
groups=source['groups']
def normalized(x):
    x=np.asarray(x).reshape(-1,10,6)
    assert np.isfinite(x).all() and (x>0).all()
    log=np.log(x)
    return log-log[:,:,:2].mean((1,2),keepdims=True)

def distances(movie,mesh):
    rotations=np.stack([np.roll(orbit,s,axis=1) for orbit in (mesh,mesh[:,::-1]) for s in range(10)])
    diff=movie[:,None,None]-rotations[None]
    global_loss=(diff[:,:,:,:,:2]**2).mean((-2,-1))
    local=diff[:,:,:,:,2:]
    full_loss=(global_loss+(local**2).mean((-2,-1)))/2
    residual=((local-local.mean(axis=-1,keepdims=True))**2).mean((-2,-1))
    return np.stack([x.min(axis=1) for x in (global_loss,full_loss,residual)])

features=source['features']
movie=normalized(features['movie'])
scores={}
for angle in ('level','tilted'):
    mesh=normalized(features[angle])
    scores[angle]={c:distances(movie[cats==c],mesh[cats==c]) for c in groups}
    assert all(x.shape==(3,5,5) for x in scores[angle].values())
rows=[]
angles=[]
for fold in range(5):
    hold=groups[fold::5]
    fit=np.setdiff1d(groups,hold)
    angle=min(scores,key=lambda a:np.mean([scores[a][c][1].diagonal().mean() for c in fit]))
    angles.append(angle)
    for cat in hold:
        row={'category':cat}
        for kind,matrix in zip(('global','full','local_profile'),scores[angle][cat]):
            ties=matrix==matrix.min(1,keepdims=True)
            row[kind]=np.mean(ties.diagonal()/ties.sum(1))
        rows.append(row)
m=pd.DataFrame(rows).set_index('category').sort_index()
m['full_minus_global']=m.full-m['global']
draw=np.random.default_rng(291556).integers(61,size=(10000,61))
result={'fold_elevations':angles}
for k in m:
    x=m[k].to_numpy()*100
    result[k]=[x.mean(),*np.quantile(x[draw].mean(1),[.005,.995])]
m.to_csv(here/'categories.csv')
(here/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
