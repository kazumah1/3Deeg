from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
from itertools import combinations
import json
import runpy

import cv2
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
prior=runpy.run_path(str(here.parents[3]/'run.py'))
rolls=json.loads((here.parent/'results.json').read_text())['fold_roll']
angles=sorted(set([0,*rolls]))
ids,cats,groups=(prior[k] for k in ['ids','cats','groups'])
features={r:[] for r in angles}
missing={r:0 for r in angles}
cv2.setNumThreads(1)
with ZipFile(prior['ROOT']/'data/neuro-3d/archives/video_new.zip') as archive:
    for name in ids:
        values={r:[] for r in angles}
        with NamedTemporaryFile(dir=here,suffix='.mp4') as tmp:
            tmp.write(archive.read('video_new/'+name+'.mp4'));tmp.flush()
            cap=cv2.VideoCapture(tmp.name,cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
            n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            assert n>=10
            for view in range(10):
                cap.set(cv2.CAP_PROP_POS_FRAMES,n*view//10)
                ok,frame=cap.read();assert ok
                img=cv2.resize(frame,(160,160),interpolation=cv2.INTER_AREA).astype(float)
                bg=np.median(np.concatenate([img[0],img[-1],img[:,0],img[:,-1]]),axis=0)
                fg=(np.abs(img-bg).max(2)>12).astype('uint8')
                count,lab,stats,_=cv2.connectedComponentsWithStats(fg,8)
                assert count>1
                y,x=np.nonzero(lab==1+stats[1:,cv2.CC_STAT_AREA].argmax())
                for r in angles:
                    rad=np.deg2rad(r)
                    h=x*np.cos(rad)-y*np.sin(rad)
                    v=x*np.sin(rad)+y*np.cos(rad)
                    height=np.ptp(v)+1
                    bands=np.minimum(3,4*(v-v.min())//height)
                    values[r].append(np.array([np.ptp(h)+1,height,*[np.ptp(h[bands==i])+1 for i in range(4)]])/160 if np.unique(bands).size==4 else None)
            cap.release()
        for r,views in values.items():
            valid=[j for j,v in enumerate(views) if v is not None]
            assert valid
            missing[r]+=10-len(valid)
            features[r].append([views[min(valid,key=lambda k:(min((k-j)%10,(j-k)%10),k))] for j in range(10)])
features={r:np.array(x).reshape(len(ids),-1) for r,x in features.items()}
np.testing.assert_allclose(features[0],prior['x'],rtol=0,atol=1e-12)
y,first,second=prior['labels']['height']
rows=[]
for fold,angle in enumerate(rolls):
    hold=groups[fold::5]
    fit=~np.isin(cats,hold)
    for model,r in [('zero',0),('corrected',angle)]:
        x=features[r]
        pred=(x@prior['slopes'](x[fit],y[fit].reshape(-1,8),cats[fit])).reshape(-1,4,2)
        for cat in hold:
            for a,b in combinations(np.flatnonzero(cats==cat),2):
                rows.append([cat,model,*[prior['accuracy'](pred[a]-pred[b],t[a]-t[b]) for t in (first,second)]])
frame=pd.DataFrame(rows,columns=['category','model','primary','second'])
assert frame.groupby(['category','model']).size().eq(10).all()
m=frame.groupby(['category','model']).mean().unstack()
draw=np.random.default_rng(291558).integers(61,size=(10000,61))
out={'substituted_views':missing}
for sample in ['primary','second']:
    t=m[sample].copy()
    t['advantage']=t.corrected-t.zero
    out[sample]={}
    for k in t:
        v=100*t[k].to_numpy()
        out[sample][k]=[v.mean(),*np.quantile(v[draw].mean(1),[.005,.995])]
(here/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
