from itertools import permutations
from pathlib import Path
import json
import runpy
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.spatial import cKDTree

here=Path(__file__).resolve().parent
gallery=here.parents[2]
root=gallery.parents[3]
joint=pd.read_csv(here.parent/'costs.csv').set_index(['object','sample'])
hard=pd.read_csv(gallery/'single_query/costs.csv').query('size==4').set_index(['object','sample'])
with np.load(root/'runs/diffusion-replication/query.npz') as q:
    ids=q['ids'].tolist()
    codes={k:q[k].astype(float) for k in ['movie','eeg','timing']}
with np.load(root/'runs/diffusion-replication/fit.npz') as f:
    fit=f['video'].astype(float)
    cats=np.array([n.rsplit('_',1)[0] for n in f['ids']])
perms=np.array(list(permutations(range(4))))
def weights(scores):
    sd=scores.std()
    return softmax((scores-scores.mean())/sd) if sd else np.full(len(scores),1/len(scores))
records=[]
def collect(cat,obj,sample,names,shapes,target,tree):
    ix=[ids.index(n) for n in names]
    center=fit[cats==cat].mean(0)
    visual=codes['movie'][ix]-center
    shapes=np.asarray(shapes,dtype=float)
    def loss(shape):
        return (tree.query(shape)[0]**2).mean()+(cKDTree(shape).query(target)[0]**2).mean()
    def blend(w):
        return loss(np.einsum('i,ijk->jk',w,shapes))
    j=names.index(obj)
    scores=visual@(codes['eeg'][ix[j]]-center)
    own=weights(scores)
    np.testing.assert_allclose(own,np.bincount(perms[:,j],weights=weights(scores[perms[:,j]]),minlength=4))
    old=joint.loc[obj,sample]
    independent=hard.loc[obj,sample]
    np.testing.assert_allclose([loss(shapes[scores.argmax()]),loss(shapes.mean(0))],[independent.eeg,old.uniform],rtol=0,atol=1e-10)
    peers=[blend(weights(visual@(codes['eeg'][i]-center))) for i in ix if i!=ix[j]]
    records.append(dict(category=cat,object=obj,sample=sample,own=blend(own),peer=np.mean(peers),
                        schedule=blend(weights(visual@(codes['timing'][ix[j]]-center))),uniform=old.uniform,
                        unchanged=old.unchanged,joint=old.eeg,hard=independent.eeg))
runpy.run_path(str(gallery/'single_query/run.py'))['main'](inspect_shapes=collect)
frame=pd.DataFrame(records)
assert len(frame)==488 and not frame.duplicated(['object','sample']).any()
draw=np.random.default_rng(291550).integers(61,size=(10000,61))
out={}
for sample,g in frame.groupby('sample'):
    assert g.groupby('category').size().eq(4).all()
    m=g.groupby('category').mean(numeric_only=True)
    def avg(col):
        v=m[col].to_numpy()
        return np.r_[v.mean(),v[draw].mean(1)]
    out[sample]={}
    for ref in ['unchanged','uniform','schedule','peer','joint','hard']:
        gain=100*(1-avg('own')/avg(ref))
        out[sample][ref]=[gain[0],*np.quantile(gain[1:],[.005,.995])]
frame.to_csv(here/'costs.csv',index=False)
(here/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
