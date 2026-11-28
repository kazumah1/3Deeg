"""Occurrence-specific pooled choices; reuses the verified repeat input loader."""
from score import codes,viewers,keys,mass,val,mu,sd,cats,panels,movies,fitmovie,fitcat,flip,HERE
import json
import numpy as np
result={}
for name in ['all','reversed']:
    rows=[];sizes=[]
    for c in sorted(set(cats)):
        idx=np.flatnonzero((cats==c)&(panels=='new'))
        use=np.array([name=='all' or flip.loc[(v,c),'order_flip']==1 for v in viewers])
        if not use.any():continue
        sizes.append(int(use.sum()))
        valid=val[use].sum(0)/mass[use].sum()
        query=codes[use].sum(0)[idx]/mass[use].sum()
        query=mu+sd*(query-valid.mean(0))/(valid-valid.mean(0)).std()
        center=fitmovie[fitcat==c].astype(float).mean(0)
        margin=((query-center)@(movies[idx[0]]-movies[idx[1]]))*np.array([[1],[-1]])
        rows.append(((1+np.sign(margin))/2).mean(0))
    x=np.array(rows)*100
    boot=np.random.default_rng(261150).integers(len(x),size=(10000,len(x)))
    result[name]=dict(categories=len(x),viewers_per_pair=[min(sizes),float(np.median(sizes)),max(sizes)],
        accuracy=[list(v) for v in np.vstack([x.mean(0),np.quantile(x[boot].mean(1),[.005,.995],axis=0)]).T])
(HERE/'pool-results.json').write_text(json.dumps(result,indent=2)+'\n')
