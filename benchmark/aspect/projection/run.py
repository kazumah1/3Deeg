"""Identify a development movie's source cloud using orbit-averaged outline dimensions."""
from pathlib import Path
from itertools import product
import hashlib
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
def outline(cloud,axis,sign,elevation):
    vertical=sign*cloud[:,axis]
    first,second=np.delete(cloud,axis,axis=1).T
    angle=np.deg2rad(elevation)
    views=[]
    for theta in np.arange(10)*2*np.pi/10:
        x=np.cos(theta)*first+np.sin(theta)*second
        depth=-np.sin(theta)*first+np.cos(theta)*second
        y=-np.cos(angle)*vertical+np.sin(angle)*depth
        h=max(np.ptp(y),1e-8)
        bands=np.minimum(3,(4*(y-y.min())/h).astype(int))
        spans=[np.ptp(x)]+[np.ptp(x[bands==b]) if np.any(bands==b) else 0. for b in range(4)]
        views.append(np.log(np.maximum(np.array(spans)/h,.01)))
    return np.mean(views,axis=0)

def main():
    assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==(HERE/'lock.sha256').read_text().split()[0]
    with np.load(ROOT/'runs/diffusion-replication/fit.npz') as f:
        names=f['ids']
        clouds=f['points'][:,np.random.default_rng(291507).choice(8192,2048,replace=False)]
    categories=np.array([n.rsplit('_',1)[0] for n in names])
    with np.load(HERE.parents[1]/'height_profiles/movies/measurements.npz') as f:
        ix=[f['ids'].tolist().index(n) for n in names]
        x=f['features'][ix]
        complete=(f['areas'][ix]>0).all(1)
    real=np.log(np.maximum(x[:,:,[0,2,3,4,5]]/x[:,:,1:2],.01)).mean(1)
    cams=list(product(range(3),[1,-1],[0,25,45]))
    scores=np.zeros((len(cams),len(names),2))
    for j,camera in enumerate(cams):
        projected=np.array([outline(c,*camera) for c in clouds])
        for cat in np.unique(categories):
            ids=np.flatnonzero(categories==cat)
            assert len(ids)==5
            dist=((real[ids,None]-projected[ids][None])**2).sum(-1)
            delta=dist-dist.diagonal()[:,None]
            scores[j,ids,0]=((delta>0).sum(1)+.5*((delta==0).sum(1)-1))/4
            best=dist==dist.min(1,keepdims=True)
            scores[j,ids,1]=best.diagonal()/best.sum(1)
    rows=[]
    for cat in np.unique(categories):
        held=categories==cat
        j=scores[:,~held,0].mean(1).argmax()
        for k in np.flatnonzero(held):
            rows.append(dict(category=cat,object=names[k],axis='xyz'[cams[j][0]],sign=cams[j][1],elevation=cams[j][2],
                             complete=complete[k],win=scores[j,k,0],top=scores[j,k,1]))
    frame=pd.DataFrame(rows)
    frame.to_csv(HERE/'objects.csv',index=False)
    result={}
    for label,table in [('all',frame),('complete',frame[frame.complete])]:
        means=table.groupby('category')[['win','top']].mean().to_numpy()
        boot=np.random.default_rng(291508).integers(len(means),size=(10000,len(means)))
        result[label]=dict(objects=len(table),categories=len(means),means=means.mean(0).tolist(),
                           intervals=np.quantile(means[boot].mean(1),[.005,.995],axis=0).T.tolist())
    result['cameras']=frame.drop_duplicates('category').groupby(['axis','sign','elevation']).size().to_string()
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':
    main()
