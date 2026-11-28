import json
import runpy
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

here=Path(__file__).resolve().parent
benchmark=here.parents[2]
held=benchmark/'held_category_gallery'
helpers=runpy.run_path(str(held/'surface/run.py'))
root=helpers['ROOT']
groups=json.loads((held/'split.json').read_text())
with np.load(root/'runs/diffusion-replication/fit.npz') as f:
    train,ids=f['points'],f['ids'].tolist()
def radial(cloud):
    xyz=cloud.astype(float)
    median,outer=np.quantile(np.linalg.norm(xyz-xyz.mean(0),axis=1),[.5,.9])
    return np.log(median/outer)
cats=np.array([n.rsplit('_',1)[0] for n in ids])
assert set(cats).isdisjoint(groups)
with np.load(helpers['MOVIES']/'measurements.npz') as f:
    keys=f['ids'].tolist()
    x=f['features'][[keys.index(n) for n in ids]].reshape(len(ids),-1)
slope=helpers['slopes'](x,np.array([radial(c) for c in train])[:,None],cats).ravel()
packed=root/'data/neuro-3d/packed'
names=json.loads((packed/'objects.json').read_text())['objects']
raw=np.load(packed/'geometry_point_cloud_simple.npy',mmap_mode='r')
def cloud(n):
    t=raw[names.index(n),:,:3].astype(float)
    t-=t.mean(0)
    return (t/np.linalg.norm(t,axis=1).max()).astype('float32')
a=np.random.default_rng(0).choice(8192,2048,replace=False)
b=np.random.default_rng(261127).choice(np.setdiff1d(np.arange(8192),a),2048,replace=False)
measure=np.random.default_rng(291514).choice(np.setdiff1d(np.arange(8192),np.r_[a,b]),2048,replace=False)
old=pd.read_csv(held/'surface/costs.csv').set_index(['object','sample'])
rows=[]
with ZipFile(root/'data/neuro-3d/archives/video_new.zip') as archive:
    for cat,g in groups.items():
        support=g['support']
        base=helpers['TrainingShapeBasis'].fit(np.stack([cloud(n)[a] for n in support])).average
        center=base.astype(float).mean(0)
        vectors=base-center
        radii=np.linalg.norm(vectors,axis=1)
        median,outer=np.quantile(radii,[.5,.9])
        logratio=np.log(median/outer)
        for pair in g['pairs']:
            assert set(pair).isdisjoint(support+g['flagged'])
            t=[cloud(n) for n in pair]
            truth=np.array([radial(v[measure]) for v in t])
            pred=np.array([helpers['read_movie'](archive,n)[0].ravel()@slope for n in pair])
            for i,n in enumerate(pair):
                other=1-i
                shapes={'unchanged':base}
                for k,v in [('measured',truth),('silhouette',pred),('swap',-pred)]:
                    gamma=np.clip(1+.25*(v[i]-v[other])/logratio,.5,2)
                    shapes[k]=center+vectors*(np.where(radii>0,radii/outer,1)**(gamma-1))[:,None]
                for sample,ix in [('primary',a),('second',b)]:
                    target=t[i][ix]
                    tree=cKDTree(target)
                    loss={k:(tree.query(s)[0]**2).mean()+(cKDTree(s).query(target)[0]**2).mean() for k,s in shapes.items()}
                    np.testing.assert_allclose(loss['unchanged'],old.loc[(n,sample),'unchanged'],atol=1e-8,rtol=0)
                    rows.append(dict(category=cat,object=n,sample=sample,hit=(1+np.sign(pred[i]-pred[other])*np.sign(truth[i]-truth[other]))/2,**loss))
df=pd.DataFrame(rows)
assert len(df)==84 and df.object.nunique()==42 and df.category.nunique()==11
draw=np.random.default_rng(291561).integers(11,size=(10000,11))
out={}
for sample,g in df.groupby('sample'):
    m=g.groupby('category').mean(numeric_only=True)
    def avg(k):
        x=m[k].to_numpy()
        return np.r_[x.mean(),x[draw].mean(1)]
    comparisons={'accuracy':100*avg('hit')}
    for k,ref in [('measured','unchanged'),('silhouette','unchanged'),('silhouette','swap')]:
        comparisons[k+'_vs_'+ref]=100*(1-avg(k)/avg(ref))
    out[sample]={k:[v[0],*np.quantile(v[1:],[.005,.995])] for k,v in comparisons.items()}
df.to_csv(here/'costs.csv',index=False)
(here/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
