import argparse
import json
import runpy
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.spatial import cKDTree

here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--mesh-widths',action='store_true')
parser.add_argument('--export-hard-costs',type=Path)
args=parser.parse_args()
measured=args.mesh_widths
if measured and args.export_hard_costs:
    parser.error('Hard choice kit uses optical proposals.')
exports=[]
output=here/'measured' if measured else here
held=here.parents[1]
source=runpy.run_path(str(held/'score.py'))
opt=runpy.run_path(str(here.parent/'run.py'))
root=source['root']
raw=np.load(root/'data/neuro-3d/packed/geometry_point_cloud_simple.npy',mmap_mode='r')
names=json.loads((root/'data/neuro-3d/packed/objects.json').read_text())['objects']
def cloud(n):
    t=raw[names.index(n),:,:3].astype(float)
    t-=t.mean(0)
    return (t/np.linalg.norm(t,axis=1).max()).astype('float32')
with np.load(root/'runs/diffusion-replication/fit.npz') as f:
    train,ids=f['points'],f['ids'].tolist()
cats=np.array([n.rsplit('_',1)[0] for n in ids])
with np.load(opt['MOVIES']/'measurements.npz') as f:
    lookup=dict(zip(f['ids'],f['features']))
slope=opt['slopes'](np.stack([lookup[n].ravel() for n in ids]),np.log(np.stack([opt['spans'](c) for c in train])).reshape(305,8),cats)
a=np.random.default_rng(0).choice(8192,2048,replace=False)
b=np.random.default_rng(261127).choice(np.setdiff1d(np.arange(8192),a),2048,replace=False)
measurement=np.random.default_rng(291514).choice(np.setdiff1d(np.arange(8192),np.r_[a,b]),2048,replace=False)
assert not np.intersect1d(measurement,np.r_[a,b]).size
previous=pd.read_csv(here.parent/'costs.csv').set_index(['object','sample'])
rows=[]
with ZipFile(root/'data/neuro-3d/archives/video_new.zip') as archive:
    for cat,g in source['groups'].items():
        objects=sum(g['pairs'],[])
        if len(objects)!=4:
            continue
        assert cat not in cats and set(objects).isdisjoint(g['support']+g['flagged'])
        base=opt['TrainingShapeBasis'].fit(np.stack([cloud(n)[a] for n in g['support']])).average
        rank=(np.argsort(np.argsort(base[:,1],kind='stable'),kind='stable')+.5)/len(base)
        mid=base[:,[0,2]].mean(0)
        if measured:
            pred=np.stack([np.log(opt['spans'](cloud(n)[measurement])).ravel() for n in objects])
        else:
            pred=np.stack([opt['read_movie'](archive,n)[0].ravel() for n in objects])@slope
        shapes=[]
        for delta in np.clip(pred-pred.mean(0),-np.log(2),np.log(2)).reshape(4,4,2):
            bands=np.column_stack([np.interp(rank,[.125,.375,.625,.875],delta[:,k]) for k in range(2)])
            s=base.copy()
            s[:,[0,2]]=mid+(base[:,[0,2]]-mid)*np.exp(.5*bands)
            shapes.append(s)
        center=source['movies'](g['support']).astype(float).mean(0)
        visual=source['movies'](objects)-center
        ix=[source['keys'].index(n) for n in objects]
        blends={}
        for key in ['eeg','timing']:
            scores=(source[key][ix]-center)@visual.T
            if key=='eeg' and args.export_hard_costs:
                assert ((scores==scores.max(1,keepdims=True)).sum(1)==1).all()
                picks=scores.argmax(1)
            sd=scores.std(1,keepdims=True)
            weights=softmax((scores-scores.mean(1,keepdims=True))/np.where(sd>0,sd,1),axis=1)
            blends[key]=np.einsum('ij,jkl->ikl',weights,np.asarray(shapes,dtype=float))
        for j,n in enumerate(objects):
            t=cloud(n)
            for sample,points in [('primary',a),('second',b)]:
                target=t[points];tree=cKDTree(target)
                def loss(s):
                    return (tree.query(s)[0]**2).mean()+(cKDTree(s).query(target)[0]**2).mean()
                eeg=np.array([loss(s) for s in blends['eeg']])
                baseline=loss(base)
                np.testing.assert_allclose(baseline,previous.loc[(n,sample),'unchanged'],rtol=0,atol=1e-8)
                if args.export_hard_costs:
                    for k,candidate in enumerate(objects):
                        exports.append(dict(category=cat,target=n,sample=sample,movie=candidate,loss=loss(shapes[k]),
                                            unchanged=baseline,picked_movie=objects[picks[j]]))
                rows.append(dict(category=cat,object=n,sample=sample,eeg=eeg[j],peer=np.delete(eeg,j).mean(),
                    timing=loss(blends['timing'][j]),unchanged=baseline,uniform=loss(np.mean(shapes,axis=0,dtype=float)),movie=loss(shapes[j])))
df=pd.DataFrame(rows)
assert not df.duplicated(['object','sample']).any()
if args.export_hard_costs:
    prior=pd.read_csv(here/'costs.csv').set_index(['object','sample']).sort_index()
    replay=df.set_index(['object','sample']).sort_index()
    assert prior.index.equals(replay.index) and replay.shape[0]==80
    np.testing.assert_allclose(replay[['movie','eeg','unchanged']],prior[['movie','eeg','unchanged']],rtol=0,atol=1e-8)
    pd.DataFrame(exports).to_csv(args.export_hard_costs,index=False)
    raise SystemExit(0)
if measured:
    optical=pd.read_csv(here/'costs.csv')
    df=df.merge(optical[['object','sample','movie','eeg']].rename(columns={'movie':'optical_correct','eeg':'optical_eeg'}),on=['object','sample'],validate='one_to_one')
    assert len(df)==80
count=df.category.nunique()
draw=np.random.default_rng(291552 if measured else 291551).integers(count,size=(10000,count))
out={}
for sample,g in df.groupby('sample'):
    assert g.groupby('category').size().eq(4).all()
    m=g.groupby('category').mean(numeric_only=True)
    def avg(k):
        v=m[k].to_numpy()
        return np.r_[v.mean(),v[draw].mean(1)]
    out[sample]={}
    contrasts=[('eeg',r) for r in ['unchanged','uniform','timing','peer']]+[('movie','unchanged')]
    if measured:
        contrasts.extend([('movie','optical_correct'),('eeg','optical_eeg')])
    for key,ref in contrasts:
        gain=100*(1-avg(key)/avg(ref))
        out[sample][key+'_vs_'+ref]=[gain[0],*np.quantile(gain[1:],[.005,.995])]
df.to_csv(output/'costs.csv',index=False)
(output/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(count,df.object.nunique(),out)
