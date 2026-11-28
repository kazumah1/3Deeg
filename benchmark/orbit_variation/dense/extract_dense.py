from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
import hashlib
import itertools
import json
import sys

import cv2
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'benchmark/height_profiles/movies'))
from extract import measurements

def decode(archive,key):
    with NamedTemporaryFile(dir=HERE,suffix='.mp4') as tmp:
        tmp.write(archive.read('video_new/'+key+'.mp4'))
        tmp.flush()
        cap=cv2.VideoCapture(tmp.name,cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert count>=40
        wanted={count*j//40 for j in range(40)}
        values=[]
        for i in range(max(wanted)+1):
            assert cap.grab(),(key,i)
            if i in wanted:
                ok,img=cap.retrieve()
                assert ok
                try: values.append(measurements(img)[0])
                except ValueError: values.append(None)
        cap.release()
    good=[i for i,v in enumerate(values) if v is not None]
    assert good and len(values)==40
    for i,v in enumerate(values):
        if v is None:
            values[i]=values[min(good,key=lambda j:(min((i-j)%40,(j-i)%40),j))]
    return np.stack(values),40-len(good)

def main():
    assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==(HERE/'lock.sha256').read_text().split()[0]
    with np.load(ROOT/'runs/diffusion-replication/fit.npz') as z:
        ids=z['ids']
    with np.load(ROOT/'benchmark/height_profiles/movies/measurements.npz') as z:
        keys=z['ids'].tolist()
        cached=z['features'][[keys.index(n) for n in ids]]
    cv2.setNumThreads(1)
    records=[];descriptors=[]
    with ZipFile(ROOT/'data/neuro-3d/archives/video_new.zip') as archive:
        for i,k in enumerate(ids):
            x,missing=decode(archive,k)
            np.testing.assert_allclose(x[::4],cached[i],rtol=0,atol=0)
            aspect=np.log(x[:,0]/x[:,1])
            records.append(dict(category=k.rsplit('_',1)[0],object=k,ev20=aspect[::2].std(),od20=aspect[1::2].std(),
                                ev5=aspect[::8].std(),od5=aspect[4::8].std(),total=aspect.std(),missing=missing))
            descriptors.append(x)
            if (i+1)%50==0: print(i+1,flush=True)
    objects=pd.DataFrame(records).set_index('object')
    pilot=pd.read_csv(HERE.parent/'dense-frames.csv').set_index('object')
    numeric=['ev20','od20','ev5','od5','missing']
    np.testing.assert_allclose(objects.loc[pilot.index,numeric],pilot[numeric],atol=1e-12,rtol=0)
    objects.to_csv(HERE/'objects.csv')
    np.savez_compressed(HERE/'frames.npz',ids=ids,features=descriptors)
    summarize(objects,pilot)

def summarize(objects,pilot):
    numeric=['ev20','od20','ev5','od5','missing']
    rows=[]
    for cat,group in objects.groupby('category'):
        for a,b in itertools.combinations(group.index,2):
            d=group.loc[a,numeric]-group.loc[b,numeric]
            rows.append(dict(category=cat,first=a,second=b,outside=a not in pilot.index and b not in pilot.index,
                             dense=(1+np.sign(d.ev20)*np.sign(d.od20))/2,sparse=(1+np.sign(d.ev5)*np.sign(d.od5))/2))
    frame=pd.DataFrame(rows)
    assert len(frame)==610
    out={'missing_frames':int(objects.missing.sum())}
    for name,g in [('all',frame),('outside',frame[frame.outside])]:
        means=g.groupby('category')[['dense','sparse']].mean()
        assert len(means)==61
        boot=np.random.default_rng(291520).integers(61,size=(10000,61))
        means['gain']=means['dense']-means['sparse']
        out[name]={'pairs':len(g),'objects':len(set(g['first'])|set(g['second']))}
        for k,v in means.items():
            x=v.to_numpy()
            out[name][k]=[x.mean(),*np.quantile(x[boot].mean(1),[.005,.995])]
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':
    main()
