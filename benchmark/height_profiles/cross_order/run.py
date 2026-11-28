"""Cross-viewer transfer of a scalar measured from independent target meshes."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest() == (HERE/'lock.sha256').read_text().split()[0]
packed = ROOT/'data/neuro-3d/packed'
table = pd.read_csv(ROOT/'runs/two-box-resplit/split.csv')
train = table.query("role=='train'")
test = table.query("role=='new'")
names = list(train.object) + list(test.object)
n = len(train)
assert (n,len(test))==(305,122)
ids = json.loads((packed/'objects.json').read_text())['objects']
ix = [ids.index(k) for k in names]
cloud = np.load(packed/'geometry_point_cloud_simple.npy',mmap_mode='r')
def taper(points):
    xyz = points[:,:3].astype(float)
    xyz -= xyz.mean(0)
    xyz /= np.linalg.norm(xyz,axis=1).max()
    parts = np.split(xyz[np.argsort(xyz[:,1],kind='stable')],4)
    spans = [np.maximum(1e-4,np.diff(np.percentile(p[:,[0,2]],[5,95],axis=0),axis=0)) for p in (parts[0],parts[-1])]
    return np.log(spans[1]/spans[0]).mean()
targets = np.array([[taper(cloud[i,sub]) for sub in (slice(None),slice(None,None,2),slice(1,None,2))] for i in ix])
groups = json.loads((ROOT/'benchmark/trial_order/group-results.json').read_text())['viewers']
roster = pd.read_csv(ROOT/'runs/repeat-gallery/source-hashes.csv.gz')
def standardized(x):
    sd = x[:n].std(0)
    return (x-x[:n].mean(0))/np.where(sd>1e-7,sd,1)
def stream(x):
    return x.reshape(len(names),2,x.shape[2],5,-1).mean((1,4)).reshape(len(names),-1)
pos = np.tile(np.linspace(-1,1,72),24)
block = np.repeat(np.linspace(-1,1,24),72)
clock = np.array([pos**i*block**j for i in range(3) for j in range(3)]).T
features = {}
for group in ('common','other'):
    eeg, order = [], []
    for viewer in groups[group]:
        with np.load(packed/f'sub{viewer:02d}_eeg.npz') as z:
            labels = z['label']
            np.testing.assert_array_equal(labels,roster[roster.viewer==viewer].sort_values('row').object)
            rows = np.array([np.flatnonzero(labels==k)[:2] for k in names])
            assert rows.shape==(len(names),2)
            streams=[standardized(stream(z[key][rows,: ,lo:125]).astype(float)) for key,lo in [('stat',75),('dyn',25)]]
            eeg.append(np.concatenate([s/np.sqrt(s.shape[1]) for s in streams],axis=1))
            order.append(standardized(clock[rows].mean(1)))
    features[group] = (np.mean(eeg,axis=0),np.mean(order,axis=0))
movie = np.load(packed/'clip_video.npy')[ix].astype(float)
cats = train.category.to_numpy()
def predict(source,dest):
    x = source[:n].copy()
    y = targets[:n,0].copy()
    for cat in set(cats):
        mask = cats==cat
        x[mask] -= x[mask].mean(0)
        y[mask] -= y[mask].mean()
    gram = x@x.T
    out = []
    for cat, frame in test.groupby('category',sort=True):
        keep = cats!=cat
        a,b = map(names.index,frame.object)
        g = gram[np.ix_(keep,keep)]
        weights = np.linalg.solve(g+np.eye(len(g))*g.diagonal().mean(),y[keep])
        out.append(float(((dest[a]-dest[b])@x[keep].T)@weights))
    return np.array(out)
pairs = [list(map(names.index,frame.object)) for _,frame in test.groupby('category',sort=True)]
a,b = np.array(pairs).T
truth = np.sign(targets[a]-targets[b])
df = pd.DataFrame(dict(first=np.array(names)[a],second=np.array(names)[b],taper_difference=targets[a,0]-targets[b,0]))
def record(key,pred):
    df[key] = (1+np.sign(pred)*truth[:,0])/2
record('movie',predict(movie,movie))
for src,dst in [('common','other'),('other','common')]:
    for j,method in enumerate(['eeg','schedule']):
        record(method+'_'+dst,predict(features[src][j],features[dst][j]))
    df['advantage_'+dst] = df['eeg_'+dst]-df['schedule_'+dst]
df.to_csv(HERE/'pairs.csv',index=False)
boot = np.random.default_rng(291503).integers(61,size=(10000,61))
result = {'stable_labels':int(sum(truth[:,1]==truth[:,2])),'pairs':len(truth)}
for k in df.columns[3:]:
    x = df[k].to_numpy()
    result[k]=[x.mean(),*np.quantile(x[boot].mean(1),[.005,.995])]
(HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
