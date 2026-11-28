import hashlib
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
import cv2
import numpy as np
import pandas as pd
from run import ROOT,HERE,wins
sys.path.insert(0,str(ROOT/'benchmark/height_profiles/movies'))
from extract import measurements

assert hashlib.sha256((HERE/'FRAME-CHECK.md').read_bytes()).hexdigest()==(HERE/'frame-lock.sha256').read_text().split()[0]
with np.load(ROOT/'runs/diffusion-replication/fit.npz') as f:
    ids=f['ids']
with np.load(ROOT/'benchmark/height_profiles/movies/measurements.npz') as f:
    keys=f['ids'].tolist();ix=[keys.index(n) for n in ids]
    cached=f['features'][ix];area=f['areas'][ix]
cats=np.array([n.rsplit('_',1)[0] for n in ids])
sample=[i for c in np.unique(cats)[::5] for i in sorted(np.flatnonzero(cats==c),key=lambda i:ids[i])[:2]]
cv2.setNumThreads(1)
rows=[]
with ZipFile(ROOT/'data/neuro-3d/archives/video_new.zip') as archive:
    for i in sample:
        with NamedTemporaryFile(dir=HERE,suffix='.mp4') as tmp:
            tmp.write(archive.read('video_new/'+ids[i]+'.mp4'));tmp.flush()
            cap=cv2.VideoCapture(tmp.name,cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
            n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            assert n>=40
            vals=[]
            for j in range(40):
                cap.set(cv2.CAP_PROP_POS_FRAMES,n*j//40)
                ok,img=cap.read()
                assert ok
                try: vals.append(measurements(img)[0])
                except ValueError: vals.append(None)
            cap.release()
        valid=[j for j,v in enumerate(vals) if v is not None]
        for j,v in enumerate(vals):
            if v is None: vals[j]=vals[min(valid,key=lambda k:(min((j-k)%40,(k-j)%40),k))]
        x=np.stack(vals)
        np.testing.assert_allclose(x[::4],cached[i],atol=0,rtol=0)
        y=np.log(x[:,0]/x[:,1])
        rows.append(dict(category=cats[i],object=ids[i],ev20=y[::2].std(),od20=y[1::2].std(),ev5=y[::8].std(),od5=y[4::8].std(),missing=40-len(valid)))
df=pd.DataFrame(rows)
df.to_csv(HERE/'dense-frames.csv',index=False)
d=df.groupby('category')[['ev20','od20','ev5','od5']].agg(lambda s:s.iloc[0]-s.iloc[1])
result=dict(pairs=len(d),agreement20=wins(d.ev20,d.od20).mean(),agreement5=wins(d.ev5,d.od5).mean(),missing=int(df.missing.sum()),
            median_mask_pixels_by_tenth=np.median(area,axis=0).tolist(),median_width_px_by_tenth=np.median(cached[:,:,0]*160,axis=0).tolist(),
            median_height_px_by_tenth=np.median(cached[:,:,1]*160,axis=0).tolist(),
            near_full_counts=(area>=.95*160**2).sum(0).tolist(),tiny_counts=(area<=25).sum(0).tolist())
(HERE/'dense-results.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
