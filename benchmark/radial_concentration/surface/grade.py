import json
import runpy
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
here=Path(__file__).resolve().parent
s=runpy.run_path(str(here.parent/'run.py'))
from test_width import TrainingShapeBasis
clouds,ids,cats,order=(s[k] for k in ['clouds','ids','cats','order'])
estimates=dict(s['held_predictions'],measured=s['measures'][0])
targets=clouds[:,order[3072:5120]]
trees=[cKDTree(t) for t in targets]
old=pd.read_csv(s['ROOT']/'benchmark/height_profiles/direct_eeg/costs.csv').set_index(['object','donor'])
rows=[]
for cat in np.unique(cats):
    ix=np.flatnonzero(cats==cat)
    for a,b in combinations(ix,2):
        support=np.setdiff1d(ix,[a,b])
        base=TrainingShapeBasis.fit(clouds[support][:,order[:1024]]).average
        center=base.astype(float).mean(0)
        vectors=base-center
        radii=np.linalg.norm(vectors,axis=1)
        median,outer=np.quantile(radii,[.5,.9])
        logratio=np.log(median/outer)
        assert logratio<0
        for i,j in [(a,b),(b,a)]:
            def loss(shape):
                return (trees[i].query(shape)[0]**2).mean()+(cKDTree(shape).query(targets[i])[0]**2).mean()
            row=dict(category=cat,object=ids[i],donor=ids[j],unchanged=loss(base))
            np.testing.assert_allclose(row['unchanged'],old.loc[(ids[i],ids[j]),'unchanged'],rtol=0,atol=1e-8)
            for method in ['measured','silhouette','eeg','schedule']:
                delta=estimates[method][i]-estimates[method][j]
                for sign in ([1,-1] if method in ['silhouette','eeg'] else [1]):
                    gamma=np.clip(1+sign*.25*delta/logratio,.5,2)
                    gain=np.where(radii>0,radii/outer,1)**(gamma-1)
                    row[method if sign==1 else method+'_swap']=loss(center+vectors*gain[:,None])
            rows.append(row)
df=pd.DataFrame(rows)
assert len(df)==1220 and df.groupby('category').size().eq(20).all()
m=df.groupby('category').mean(numeric_only=True)
draw=np.random.default_rng(291560).integers(61,size=(10000,61))
def avg(k):
    x=m[k].to_numpy()
    return np.r_[x.mean(),x[draw].mean(1)]
out={}
for k,refs in [('measured',['unchanged']),('silhouette',['unchanged','silhouette_swap']),('eeg',['unchanged','eeg_swap','schedule'])]:
    for ref in refs:
        d=100*(1-avg(k)/avg(ref))
        out[k+'_vs_'+ref]=[d[0],*np.quantile(d[1:],[.005,.995])]
df.to_csv(here/'costs.csv',index=False)
(here/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
