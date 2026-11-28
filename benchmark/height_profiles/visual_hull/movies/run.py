from itertools import combinations_with_replacement, permutations, product
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
import argparse
import hashlib
import json
import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

here=Path(__file__).resolve().parent
root=here.parents[3]
parser=argparse.ArgumentParser()
parser.add_argument("--tilted",action="store_true")
tilted=parser.parse_args().tilted
if tilted:
    here=here/"tilted"
assert hashlib.sha256((here/"PROTOCOL.md").read_bytes()).hexdigest()==(here/"lock.sha256").read_text().split()[0]
movies=root/"benchmark/height_profiles/movies"
rolls=json.loads((movies/"height_alignment/projection/correspondence/roll/results.json").read_text())["fold_roll"]
with np.load(root/"runs/diffusion-replication/fit.npz") as f:
    ids,clouds=f["ids"],f["points"]
cats=np.array([s.rsplit("_",1)[0] for s in ids])
groups=np.unique(cats)
n=32
grid=-1+(np.arange(n)+.5)*2/n
x,y,z=np.meshgrid(grid,grid,grid,indexing="ij")
angles=np.arange(10)*2*np.pi/10
h=x[None]*np.cos(angles)[:,None,None,None]+z[None]*np.sin(angles)[:,None,None,None]
vertical=y
if tilted:
    azimuth=angles[:,None,None,None]
    depth=-x*np.sin(azimuth)+z*np.cos(azimuth)
    vertical=y*np.cos(np.pi/6)-depth*np.sin(np.pi/6)
cv2.setNumThreads(1)

def read_masks(archive,name,roll):
    masks,boxes=[],[]
    r=np.deg2rad(roll)
    with NamedTemporaryFile(dir=here,suffix=".mp4") as tmp:
        tmp.write(archive.read("video_new/"+name+".mp4"))
        tmp.flush()
        cap=cv2.VideoCapture(tmp.name,cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert frames>=10
        for j in range(10):
            cap.set(cv2.CAP_PROP_POS_FRAMES,frames*j//10)
            ok,img=cap.read()
            assert ok
            img=cv2.resize(img,(160,160),interpolation=cv2.INTER_AREA).astype(float)
            bg=np.median(np.concatenate([img[0],img[-1],img[:,0],img[:,-1]]),axis=0)
            count,labels,stats,_=cv2.connectedComponentsWithStats((abs(img-bg).max(2)>12).astype("uint8"),8)
            assert count>1
            mask=labels==1+stats[1:,cv2.CC_STAT_AREA].argmax()
            yy,xx=np.nonzero(mask)
            u=xx*np.cos(r)-yy*np.sin(r)
            v=xx*np.sin(r)+yy*np.cos(r)
            boxes.append([(u.max()+u.min())/2,(v.max()+v.min())/2,max(np.ptp(u),np.ptp(v))+1])
            masks.append(mask)
        cap.release()
    scale=max(b[2] for b in boxes)/2
    votes=np.zeros(x.shape,dtype=int)
    for j,(uc,vc,_) in enumerate(boxes):
        u,v=uc+scale*h[j],vc-scale*(vertical[j] if tilted else vertical)
        xx=np.rint(u*np.cos(r)+v*np.sin(r)).astype(int)
        yy=np.rint(-u*np.sin(r)+v*np.cos(r)).astype(int)
        valid=(xx>=0)&(xx<160)&(yy>=0)&(yy<160)
        votes[valid]+=masks[j][yy[valid],xx[valid]]
    threshold=min(9,votes.max())
    assert threshold>0
    volume=votes>=threshold
    padded=np.pad(volume,1)
    faces=[]
    for axis,side in product(range(3),[-1,1]):
        neighbour=[slice(1,-1)]*3
        neighbour[axis]=slice(2,None) if side==1 else slice(None,-2)
        points=grid[np.argwhere(volume & ~padded[tuple(neighbour)])]
        points[:,axis]+=side/n
        faces.append(points)
    surface=np.concatenate(faces)
    output=surface[np.random.default_rng(291582).choice(len(surface),1024,replace=len(surface)<1024)]
    output-=output.mean(0)
    return output/np.linalg.norm(output,axis=1).max(),int(threshold)

def tensors(p):
    return (np.einsum("npi,npj->nij",p,p)/p.shape[1],
            np.einsum("npi,npj,npk->nijk",p,p,p)/p.shape[1])

def features(tw,th):
    return np.column_stack([tw[:,i,j] for i,j in combinations_with_replacement(range(3),2)]+
                           [th[:,i,j,k] for i,j,k in combinations_with_replacement(range(3),3)])

with ZipFile(root/"data/neuro-3d/archives/video_new.zip") as archive:
    values=[read_masks(archive,name,rolls[list(groups).index(cat)%5]) for name,cat in zip(ids,cats)]
surfaces=np.stack([v[0] for v in values])
# Roll is itself fitted by fold. For orientation fitting, training movies must use
# the same roll as the held fold; rebuild caches per angle if rolls differ.
by_roll={}
with ZipFile(root/"data/neuro-3d/archives/video_new.zip") as archive:
    for roll in set(rolls):
        by_roll[roll]=np.stack([surfaces[i] if rolls[list(groups).index(cat)%5]==roll else read_masks(archive,name,roll)[0]
                                for i,(name,cat) in enumerate(zip(ids,cats))])
order=np.random.default_rng(261142).permutation(8192)
indices={"other":order[1024:3072],"common":order[3072:5120]}
source=np.setdiff1d(np.arange(8192),np.concatenate(list(indices.values())))
truth=features(*tensors(clouds[:,source].astype(float)))
aligned=np.empty_like(surfaces)
for fold,roll in enumerate(rolls):
    hold=np.isin(cats,groups[fold::5])
    tw,th=tensors(by_roll[roll][~hold])
    best=np.inf
    for axes,signs,angle in product(permutations(range(3)),product([-1,1],repeat=3),np.arange(10)*np.pi/50):
        c,s=np.cos(angle),np.sin(angle)
        rot=np.array([[c,0,s],[0,1,0],[-s,0,c]])@np.eye(3)[:,axes]@np.diag(signs)
        pred=features(rot.T@tw@rot,np.einsum("niab,ij,ak,bl->njkl",th,rot,rot,rot,optimize=True))
        error=np.mean((pred-truth[~hold])**2)
        if error<best:
            best,chosen=error,rot
    aligned[hold]=surfaces[hold]@chosen
prior=pd.read_csv(root/"benchmark/radial_concentration/surface/costs.csv").groupby("object").unchanged.mean()
rows=[]
trees=[cKDTree(s) for s in aligned]
for i,name in enumerate(ids):
    ix=np.flatnonzero(cats==cats[i])
    for sample,points in indices.items():
        target=clouds[i,points]
        tree=cKDTree(target)
        costs=np.array([(tree.query(aligned[j])[0]**2).mean()+(trees[j].query(target)[0]**2).mean() for j in ix])
        rows.append(dict(category=cats[i],object=name,sample=sample,own=costs[ix==i][0],swapped=costs[ix!=i].mean(),prior=prior.loc[name]))
df=pd.DataFrame(rows)
out={"fallbacks":sum(v[1]<9 for v in values)}
draw=np.random.default_rng(291584).integers(61,size=(10000,61))
for sample,g in df.groupby("sample"):
    m=g.groupby("category").mean(numeric_only=True)
    for k in (["swapped","prior"] if sample=="common" else ["swapped"]):
        a,b=m.own.to_numpy(),m[k].to_numpy()
        out[sample+"_vs_"+k]=[100*(1-a.mean()/b.mean()),*np.quantile(100*(1-a[draw].mean(1)/b[draw].mean(1)),[.005,.995])]
if tilted:
    keys=["category","object","sample"]
    level=pd.read_csv(here.parent/"costs.csv")
    df=df.merge(level[keys+["own"]].rename(columns={"own":"level"}),on=keys,validate="one_to_one")
    assert len(df)==610 and df.object.nunique()==305
    for sample,g in df.groupby("sample"):
        m=g.groupby("category")[["own","level"]].mean()
        for label,subset in [("all",m),("outside_alignment_fold",m.loc[~m.index.isin(groups[::5])])]:
            a,b=subset.own.to_numpy(),subset.level.to_numpy()
            draws=np.random.default_rng(291584).integers(len(a),size=(10000,len(a)))
            change=100*(1-a[draws].mean(1)/b[draws].mean(1))
            out[sample+"_vs_level_"+label]=[100*(1-a.mean()/b.mean()),*np.quantile(change,[.005,.995])]
df.to_csv(here/"costs.csv",index=False)
(here/"results.json").write_text(json.dumps(out,indent=2)+"\n")
print(out)
