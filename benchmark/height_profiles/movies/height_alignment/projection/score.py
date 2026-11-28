import json
import runpy
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
prior=runpy.run_path(str(here.parent/'run.py'))
clouds,order,cats,groups=(prior[k] for k in ['clouds','order','cats','groups'])
y,first,second=prior['labels']['height']
feature_points=np.setdiff1d(np.arange(clouds.shape[1]),order[1024:5120])
assert len(feature_points)==4096
def project(cloud,elevation):
    x,y,z=cloud[feature_points].T
    features=[]
    angle=np.deg2rad(elevation)
    for azimuth in 2*np.pi*np.arange(10)/10:
        u=x*np.cos(azimuth)+z*np.sin(azimuth)
        depth=-x*np.sin(azimuth)+z*np.cos(azimuth)
        v=y*np.cos(angle)-depth*np.sin(angle)
        band=np.digitize(-v,np.linspace(-v.max(),-v.min(),5)[1:-1])
        assert np.unique(band).size==4
        features.extend([np.ptp(u),np.ptp(v),*(np.ptp(u[band==j]) for j in range(4))])
    return features
features={'movie':prior['x']}
for label,angle in [('level',0),('tilted',30)]:
    features[label]=np.array([project(c,angle) for c in clouds])
rows=[]
for fold in range(5):
    hold=groups[fold::5]
    fit=~np.isin(cats,hold)
    for method,x in features.items():
        pred=(x@prior['slopes'](x[fit],y[fit].reshape(-1,8),cats[fit])).reshape(-1,4,2)
        for cat in hold:
            for a,b in combinations(np.flatnonzero(cats==cat),2):
                rows.append((cat,method,*(prior['accuracy'](pred[a]-pred[b],t[a]-t[b]) for t in (first,second))))
frame=pd.DataFrame(rows,columns=['category','method','primary','second'])
assert frame.groupby(['category','method']).size().eq(10).all()
m=frame.groupby(['category','method']).mean().unstack()
draw=np.random.default_rng(291555).integers(61,size=(10000,61))
out={}
for sample in ['primary','second']:
    table=m[sample].copy()
    table['level_minus_movie']=table.level-table.movie
    out[sample]={}
    for k in table:
        values=100*table[k].to_numpy()
        out[sample][k]=[values.mean(),*np.quantile(values[draw].mean(1),[.005,.995])]
np.testing.assert_allclose(out['primary']['movie'][0],prior['out']['height'][0],rtol=0,atol=1e-10)
(here/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
