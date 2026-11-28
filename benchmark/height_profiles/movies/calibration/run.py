"""Nested category holdout for a calibrated optical width readout."""
from pathlib import Path
import itertools
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(HERE.parent))
from score import TrainingShapeBasis,slopes,spans

def pairs(categories,group):
    return np.array([pair for c in group for pair in itertools.combinations(np.flatnonzero(categories==c),2)])

def changes(values,p):
    return np.clip((values[p[:,0]]-values[p[:,1]])/2,-np.log(2),np.log(2))

def model_predictions(x,y,categories,groups):
    use=np.isin(categories,groups)
    return x@slopes(x[use],y[use],categories[use])

def calibrate(pred,truth,query):
    magnitude=np.empty_like(query)
    adjusted=np.empty_like(query)
    bins=[]
    for j in range(8):
        cut=np.median(abs(pred[:,j]))
        for high in [False,True]:
            fit=(abs(pred[:,j])>cut)==high
            use=(abs(query[:,j])>cut)==high
            rel=(1+(np.sign(pred[fit,j])*np.sign(truth[fit,j])).mean())/2
            size=abs(truth[fit,j]).mean()
            magnitude[use,j]=np.sign(query[use,j])*size
            adjusted[use,j]=magnitude[use,j]*(2*rel-1)
            bins.append(dict(coordinate=j,high=high,count=int(fit.sum()),threshold=cut,reliability=rel,size=size))
    return adjusted,magnitude,bins

def main():
    assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==(HERE/'lock.sha256').read_text().split()[0]
    with np.load(ROOT/'runs/diffusion-replication/fit.npz') as z:
        ids,clouds=z['ids'],z['points']
    cats=np.array([k.rsplit('_',1)[0] for k in ids])
    groups=np.unique(cats)
    assert len(groups)==61 and len(ids)==305
    with np.load(HERE.parent/'measurements.npz') as z:
        order=z['ids'].tolist()
        x=z['features'][[order.index(k) for k in ids]].reshape(305,-1)
    y=np.log(np.stack([spans(c) for c in clouds])).reshape(305,8)
    ix=np.random.default_rng(261142).permutation(8192)
    ref,grade=ix[:1024],ix[3072:5120]
    targets=clouds[:,grade]
    trees=[cKDTree(t) for t in targets]
    rows=[];all_bins=[]
    for fold in range(5):
        hold=groups[fold::5]
        train=np.setdiff1d(groups,hold)
        inner=np.full_like(y,np.nan)
        for i in range(5):
            val=train[i::5]
            ixv=np.isin(cats,val)
            inner[ixv]=model_predictions(x,y,cats,np.setdiff1d(train,val))[ixv]
        p,q=pairs(cats,train),pairs(cats,hold)
        baseline=changes(model_predictions(x,y,cats,train),q)
        calibrated,mag,bins=calibrate(changes(inner,p),changes(y,p),baseline)
        all_bins.extend(dict(fold=fold,**b) for b in bins)
        for k,(a,b) in enumerate(q):
            support=np.setdiff1d(np.flatnonzero(cats==cats[a]),[a,b])
            base=TrainingShapeBasis.fit(clouds[support][:,ref]).average
            rank=(np.argsort(np.argsort(base[:,1],kind='stable'),kind='stable')+.5)/len(base)
            mid=base[:,[0,2]].mean(0)
            r=[dict(fold=fold,category=cats[a],object=ids[t],donor=ids[d]) for t,d in [(a,b),(b,a)]]
            for label,delta in [('unchanged',np.zeros(8)),('baseline',baseline[k]),('calibrated',calibrated[k]),('magnitude',mag[k]),('swapped',-calibrated[k])]:
                bands=np.column_stack([np.interp(rank,[.125,.375,.625,.875],v) for v in delta.reshape(4,2).T])
                for side,t in enumerate((a,b)):
                    s=base.copy()
                    s[:,[0,2]]=mid+(s[:,[0,2]]-mid)*np.exp((.5-side)*bands)
                    r[side][label]=(trees[t].query(s)[0]**2).mean()+(cKDTree(s).query(targets[t])[0]**2).mean()
            rows.extend(r)
    df=pd.DataFrame(rows)
    keys=['category','object','donor']
    old=pd.read_csv(HERE.parents[1]/'costs.csv').set_index(keys)
    assert len(df)==1220 and df.groupby('object').size().eq(4).all()
    np.testing.assert_allclose(df.unchanged,old.loc[df.set_index(keys).index,'unchanged'],atol=1e-8,rtol=0)
    df.to_csv(HERE/'costs.csv',index=False)
    pd.DataFrame(all_bins).to_csv(HERE/'calibrators.csv',index=False)
    m=df.groupby('category').mean(numeric_only=True)
    boot=np.random.default_rng(291516).integers(61,size=(10000,61))
    out={}
    for method,controls in [('calibrated',['baseline','unchanged','swapped','magnitude']),('magnitude',['baseline']),('baseline',['unchanged'])]:
        for c in controls:
            u,v=m[method].to_numpy(),m[c].to_numpy()
            out[method+'_over_'+c]=[100*(1-u.mean()/v.mean()),*np.quantile(100*(1-u[boot].mean(1)/v[boot].mean(1)),[.005,.995])]
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':
    main()
