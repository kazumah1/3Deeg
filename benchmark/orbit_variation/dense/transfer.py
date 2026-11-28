"""Test a frozen dense orbit readout on objects omitted from fitting."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import sys
import cv2
import numpy as np
import pandas as pd
from extract_dense import HERE,ROOT,decode
sys.path.insert(0,str(ROOT/'benchmark/height_profiles/direct_eeg'))
from test_width import bins,forecast,gram

def main():
    assert hashlib.sha256((HERE/'EEG-PROTOCOL.md').read_bytes()).hexdigest()==(HERE/'eeg-lock.sha256').read_text().split()[0]
    readiness=json.loads((HERE/'results.json').read_text())
    assert min(readiness[k]['dense'][0] for k in ['all','outside'])>=.8
    with np.load(HERE/'frames.npz') as z:
        train=z['ids'].tolist(); dev=z['features']
    split=pd.read_csv(ROOT/'runs/two-box-resplit/split.csv')
    test=split.query("role=='new'").object.tolist()
    ids=train+test
    assert len(set(ids))==427
    with np.load(ROOT/'benchmark/height_profiles/movies/measurements.npz') as f:
        keys=f['ids'].tolist(); rows=[keys.index(k) for k in test]
        ref=f['features'][rows]; valid=f['areas'][rows]>0
    cv2.setNumThreads(1)
    frames=[];missing=0
    with ZipFile(ROOT/'data/neuro-3d/archives/video_new.zip') as archive:
        for i,k in enumerate(test):
            views,n=decode(archive,k)
            np.testing.assert_allclose(views[::4][valid[i]],ref[i][valid[i]],atol=0,rtol=0)
            frames.append(views);missing+=n
    x=np.concatenate([dev,np.stack(frames)])
    aspects=np.log(x[:,:,0]/x[:,:,1])
    y=aspects.std(1)
    even,odd=aspects[:,::2].std(1),aspects[:,1::2].std(1)
    fit_objects=np.arange(len(ids))<len(train)
    cats=np.array([k.rsplit('_',1)[0] for k in ids])
    groups=np.unique(cats)
    # Form centers separately for development and evaluation, avoiding leakage across object panels.
    labels=np.array([f'{fit}-{cat}' for fit,cat in zip(fit_objects,cats)])
    def centered(y):
        out=y.copy()
        for c in set(labels):
            mask=labels==c
            out[mask]-=out[mask].mean()
        return out
    features={'first_view':[gram(np.log(x[:,0]),labels)],'dynamic':[],'static':[],'schedule':[]}
    roster=pd.read_csv(ROOT/'runs/repeat-gallery/source-hashes.csv.gz')
    pos=np.tile(np.linspace(-1,1,72),24);block=np.repeat(np.linspace(-1,1,24),72)
    clock=np.column_stack([pos**i*block**j for i in range(3) for j in range(3)])
    for v in [1,2,3,4,5,6,8,10,11,12]:
        with np.load(ROOT/f'data/neuro-3d/packed/sub{v:02d}_eeg.npz') as f:
            names=f['label']
            np.testing.assert_array_equal(names,roster[roster.viewer==v].sort_values('row').object)
            ix=np.array([np.flatnonzero(names==k)[:2] for k in ids])
            assert ix.shape==(427,2)
            for arm,field in [('dynamic','dyn'),('static','stat')]:
                features[arm].append(gram(bins(f[field],5)[ix].mean(1),labels))
            features['schedule'].append(gram(clock[ix].mean(1),labels))
    records=[]
    for fold in range(5):
        held=groups[fold::5]
        fit=fit_objects&~np.isin(cats,held)
        pred={k:forecast(g,fit,centered(y)) for k,g in features.items()}
        inner_groups=np.setdiff1d(groups,held)
        residual=np.zeros_like(y)
        for i in range(5):
            hold=fit & np.isin(cats,inner_groups[i::5])
            vpred=forecast(features['first_view'],fit & ~hold,centered(y))
            residual[hold]=y[hold]-vpred[hold]
        rpred=forecast(features['dynamic'],fit,centered(residual))
        for c in held:
            a,b=np.flatnonzero((cats==c)&~fit_objects)
            def win(x,t):
                return (1+np.sign(x[a]-x[b])*np.sign(t[a]-t[b]))/2
            rec={k:win(v,y) for k,v in pred.items()}
            records.append(dict(category=c,first=ids[a],second=ids[b],stability=win(even,odd),
                                residual=win(rpred,y-pred['first_view']),**rec))
    df=pd.DataFrame(records).sort_values('category')
    assert len(df)==61
    df.to_csv(HERE/'transfer-pairs.csv',index=False)
    df['dynamic_minus_static']=df.dynamic-df.static
    df['dynamic_minus_schedule']=df.dynamic-df.schedule
    boot=np.random.default_rng(291521).integers(61,size=(10000,61))
    out={'missing':missing}
    for k in df.select_dtypes('number'):
        v=df[k].to_numpy()
        out[k]=[v.mean(),*np.quantile(v[boot].mean(1),[.005,.995])]
    (HERE/'transfer-results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':
    main()
