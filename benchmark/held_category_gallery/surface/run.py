import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
MOVIES=ROOT/'benchmark/height_profiles/movies'
sys.path.insert(0,str(MOVIES))
from extract import measurements
from score import spans, slopes, TrainingShapeBasis

def read_movie(archive,name):
    with NamedTemporaryFile(dir=HERE,suffix='.mp4') as tmp:
        tmp.write(archive.read('video_new/'+name+'.mp4'));tmp.flush()
        cap=cv2.VideoCapture(tmp.name,cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert n>=10,name
        values=[]
        for j in range(10):
            cap.set(cv2.CAP_PROP_POS_FRAMES,n*j//10)
            ok,frame=cap.read()
            assert ok,(name,j)
            try:
                values.append(measurements(frame)[0])
            except ValueError:
                values.append(None)
        cap.release()
    valid=[j for j,v in enumerate(values) if v is not None]
    assert valid,name
    for i,v in enumerate(values):
        if v is None:
            values[i]=values[min(valid,key=lambda j:(min((i-j)%10,(j-i)%10),j))]
    return np.array(values),10-len(valid)

def main(inspect_pair=None):
    for line in (HERE/'lock.sha256').read_text().splitlines():
        value,name=line.split()
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==value
    groups=json.loads((HERE.parent/'split.json').read_text())
    with np.load(ROOT/'runs/diffusion-replication/fit.npz') as f:
        fit,ids=f['points'],f['ids'].tolist()
    with np.load(MOVIES/'measurements.npz') as f:
        optics=dict(zip(f['ids'],f['features']))
    cats=np.array([n.rsplit('_',1)[0] for n in ids])
    model=slopes(np.stack([optics[n].ravel() for n in ids]),np.log(np.stack([spans(c) for c in fit])).reshape(305,8),cats)
    packed=ROOT/'data/neuro-3d/packed'
    raw=np.load(packed/'geometry_point_cloud_simple.npy',mmap_mode='r')
    keys=json.loads((packed/'objects.json').read_text())['objects']
    def cloud(name):
        t=raw[keys.index(name),:,:3].astype(float)
        t-=t.mean(0)
        return (t/np.linalg.norm(t,axis=1).max()).astype('float32')
    a=np.random.default_rng(0).choice(8192,2048,replace=False)
    b=np.random.default_rng(261127).choice(np.setdiff1d(np.arange(8192),a),2048,replace=False)
    def evaluate(pair,base,pred=None):
        rank=(np.argsort(np.argsort(base[:,1],kind='stable'),kind='stable')+.5)/len(base)
        mid=base[:,[0,2]].mean(0)
        if pred is None:
            pred=np.stack([optics[n].ravel() for n in pair])@model
        delta=np.clip(.5*(pred[0]-pred[1]),-np.log(2),np.log(2)).reshape(4,2)
        bands=np.column_stack([np.interp(rank,[.125,.375,.625,.875],delta[:,i]) for i in range(2)])
        surfaces=[base]
        for sign in (1,-1):
            s=base.copy()
            s[:,[0,2]]=mid+(s[:,[0,2]]-mid)*np.exp(sign*.5*bands)
            surfaces.append(s)
        for side,name in enumerate(pair):
            t=cloud(name)
            for sample,ix in [('primary',a),('second',b)]:
                tree=cKDTree(t[ix])
                losses=[(tree.query(s)[0]**2).mean()+(cKDTree(s).query(t[ix])[0]**2).mean() for s in surfaces]
                yield dict(object=name,sample=sample,unchanged=losses[0],movie=losses[1+side],swapped=losses[2-side])
    ref=pd.read_csv(MOVIES/'costs.csv').query("panel=='new' and sample=='primary'")
    c=sorted(ref.category.unique())[0]
    pair=ref[ref.category==c].object.tolist()
    replay=pd.DataFrame(evaluate(pair,TrainingShapeBasis.fit(fit[cats==c][:,a]).average)).query("sample=='primary'")
    np.testing.assert_allclose(replay[['unchanged','movie','swapped']],ref.set_index('object').loc[pair,['unchanged','local','swapped']],atol=1e-8,rtol=0)
    decisions=pd.read_csv(HERE.parent/'objects.csv').set_index('object')
    assert decisions.eeg.sum()==23 and decisions.timing.sum()==21
    assert hashlib.sha256((HERE/'GEOMETRY-CONTROL.md').read_bytes()).hexdigest()==(HERE/'geometry-lock.sha256').read_text().split()[0]
    remaining=np.setdiff1d(np.arange(8192),np.r_[a,b])
    measure=np.random.default_rng(291514).choice(remaining,2048,replace=False)
    geometry_rows=[]
    rows=[];missing={}
    cv2.setNumThreads(1)
    with ZipFile(ROOT/'data/neuro-3d/archives/video_new.zip') as archive:
        for cat,g in groups.items():
            assert cat not in cats
            base=TrainingShapeBasis.fit(np.stack([cloud(n)[a] for n in g['support']])).average
            for pair in g['pairs']:
                true_widths=np.stack([np.log(spans(cloud(n)[measure])).ravel() for n in pair])
                geometry_rows.extend(dict(category=cat,**r) for r in evaluate(pair,base,true_widths))
                for n in pair:
                    optics[n],missing[n]=read_movie(archive,n)
                if inspect_pair is not None:
                    pred=np.stack([optics[n].ravel() for n in pair])@model
                    extra=np.setdiff1d(remaining,measure)
                    check=np.stack([np.log(spans(cloud(n)[extra])).ravel() for n in pair])
                    inspect_pair(cat,pair,base,pred,true_widths,check,evaluate)
                for row in evaluate(pair,base):
                    decision=decisions.loc[row['object']]
                    for label,hit in [('eeg',decision.eeg),('reverse',1-decision.eeg),('schedule',decision.timing)]:
                        row[label]=hit*row['movie']+(1-hit)*row['swapped']
                    rows.append(dict(category=cat,**row))
    df=pd.DataFrame(rows)
    assert len(df)==84 and set(df.object)==set(decisions.index)
    df.to_csv(HERE/'costs.csv',index=False)
    out={'substituted_views':{k:v for k,v in missing.items() if v}}
    boot=np.random.default_rng(291513).integers(11,size=(10000,11))
    for sample,g in df.groupby('sample'):
        m=g.groupby('category').mean(numeric_only=True)
        out[sample]={}
        for method,refs in [('movie',['unchanged','swapped']),('eeg',['unchanged','reverse','schedule'])]:
            for refname in refs:
                x,y=m[method].to_numpy(),m[refname].to_numpy()
                out[sample][method+'_vs_'+refname]=[100*(1-x.mean()/y.mean()),*np.quantile(100*(1-x[boot].mean(1)/y[boot].mean(1)),[.005,.995])]
    geom=pd.DataFrame(geometry_rows).rename(columns={'movie':'geometry','swapped':'geometry_swap'})
    geom.to_csv(HERE/'geometry-costs.csv',index=False)
    for sample,g in geom.groupby('sample'):
        m=g.groupby('category').mean(numeric_only=True)
        for ref in ['unchanged','geometry_swap']:
            x,y=m.geometry.to_numpy(),m[ref].to_numpy()
            out[sample]['geometry_vs_'+ref]=[100*(1-x.mean()/y.mean()),*np.quantile(100*(1-x[boot].mean(1)/y[boot].mean(1)),[.005,.995])]
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':
    main()
