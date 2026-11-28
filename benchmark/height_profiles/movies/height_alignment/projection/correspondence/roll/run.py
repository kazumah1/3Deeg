from pathlib import Path
import json
import runpy
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'run.py'))
source=base['source']
cats,groups=base['cats'],base['groups']
assert set(base['angles'])=={'tilted'}
grid=[0,15,-15,30,-30,45,-45,60,-60,75,-75,90]
matrices={angle:{} for angle in grid}
elevation=np.pi/6
for cat in groups:
    mask=cats==cat
    xyz=source['clouds'][mask][:,source['feature_points']]
    features={roll:[] for roll in grid}
    for cloud in xyz:
        x,y,z=cloud.T
        orbit={roll:[] for roll in grid}
        for az in 2*np.pi*np.arange(10)/10:
            u=x*np.cos(az)+z*np.sin(az)
            v=y*np.cos(elevation)-(-x*np.sin(az)+z*np.cos(az))*np.sin(elevation)
            for roll in grid:
                rad=np.deg2rad(roll)
                h=u*np.cos(rad)-v*np.sin(rad)
                up=u*np.sin(rad)+v*np.cos(rad)
                band=np.digitize(-up,np.linspace(-up.max(),-up.min(),5)[1:-1])
                assert len(np.unique(band))==4
                orbit[roll].append([np.ptp(h),np.ptp(up),*(np.ptp(h[band==j]) for j in range(4))])
        for roll in grid:
            features[roll].append(orbit[roll])
    for roll in grid:
        matrix=base['distances'](base['movie'][mask],base['normalized'](features[roll]))[1]
        matrices[roll][cat]=matrix
    np.testing.assert_allclose(matrices[0][cat],base['scores']['tilted'][cat][1],atol=1e-10,rtol=0)
rows=[]
for fold in range(5):
    hold=groups[fold::5]
    train=np.setdiff1d(groups,hold)
    best=min(grid,key=lambda k:np.mean([matrices[k][c].diagonal().mean() for c in train]))
    for cat in hold:
        row=dict(category=cat,fold=fold,angle=best)
        for name,k in [('zero',0),('fit',best)]:
            d=matrices[k][cat]
            ties=d==d.min(1,keepdims=True)
            row[name+'_accuracy']=np.mean(ties.diagonal()/ties.sum(1))
            row[name+'_loss']=d.diagonal().mean()
        rows.append(row)
m=pd.DataFrame(rows).sort_values('category')
assert len(m)==61 and m.category.is_unique
draw=np.random.default_rng(291557).integers(61,size=(10000,61))
def avg(key):
    x=m[key].to_numpy()
    return np.r_[x.mean(),x[draw].mean(1)]
def report(v):
    return [v[0],*np.quantile(v[1:],[.005,.995])]
result=dict(fold_roll=m.groupby('fold').angle.first().tolist(),zero_accuracy=100*m.zero_accuracy.mean(),
            fitted_accuracy=100*m.fit_accuracy.mean(),gain_pp=report(100*(avg('fit_accuracy')-avg('zero_accuracy'))),
            distance_reduction=report(100*(1-avg('fit_loss')/avg('zero_loss'))))
m.to_csv(here/'categories.csv',index=False)
(here/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
