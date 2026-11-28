"""Render the alphabetically first second-panel pair, verifying its archived costs."""
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

here=Path(__file__).resolve().parent
gallery=here.parent
root=gallery.parents[3]
sys.path.insert(0,str(gallery.parent))
from score import TrainingShapeBasis, slopes, spans

p=pd.read_csv(gallery/'assignments.csv').sort_values('category').iloc[0]
with np.load(gallery.parent/'measurements.npz') as f:
    names=f['ids'].tolist()
    x=f['features'].reshape(len(names),-1)
with np.load(root/'runs/diffusion-replication/fit.npz') as f:
    train=f['points']
    ids=f['ids'].tolist()
cats=np.array([s.rsplit('_',1)[0] for s in ids])
out=x@slopes(x[[names.index(s) for s in ids]],np.log(np.stack([spans(c) for c in train])).reshape(305,8),cats)
points=np.random.default_rng(0).choice(8192,2048,replace=False)
base=TrainingShapeBasis.fit(train[cats==p.category][:,points]).average
center=base[:,[0,2]].mean(0)
rank=(np.argsort(np.argsort(base[:,1],kind='stable'),kind='stable')+.5)/len(base)
first,second=p['first'],p['second']
delta=np.clip(.5*(out[names.index(first)]-out[names.index(second)]),-np.log(2),np.log(2)).reshape(4,2)
ratios=np.column_stack([np.interp(rank,[.125,.375,.625,.875],delta[:,i]) for i in range(2)])
packed=root/'data/neuro-3d/packed'
meshids=json.loads((packed/'objects.json').read_text())['objects']
raw=np.load(packed/'geometry_point_cloud_simple.npy',mmap_mode='r')
costs=pd.read_csv(gallery/'costs.csv').query("sample=='primary'").set_index('object')
canvas=np.full((490,1150,3),255,dtype=np.uint8)
def caption(x,y,title,scale):
    size,_=cv2.getTextSize(title,cv2.FONT_HERSHEY_SIMPLEX,scale,1)
    cv2.putText(canvas,title,(x-size[0]//2,y),cv2.FONT_HERSHEY_SIMPLEX,scale,(50,45,24),1,cv2.LINE_AA)
for col,title in enumerate(['Stimulus frame','Target surface','Category average','EEG assignment','Exchanged EEG']):
    caption(col*230+115,32,title,.67)
with ZipFile(root/'data/neuro-3d/archives/video_new.zip') as archive:
    for row,(name,sign) in enumerate([(first,1),(second,-1)]):
        top=54+row*210
        with NamedTemporaryFile(dir=here,suffix='.mp4') as temp:
            temp.write(archive.read('video_new/'+name+'.mp4'));temp.flush()
            cap=cv2.VideoCapture(temp.name);ok,img=cap.read();cap.release()
            assert ok
            canvas[top:top+152,39:191]=cv2.resize(img,(152,152),interpolation=cv2.INTER_AREA)
        caption(115,top+177,name,.48)
        target=raw[meshids.index(name),:,:3].astype(float)
        target-=target.mean(0)
        target=(target/np.linalg.norm(target,axis=1).max()).astype('float32')[points]
        for col,key in enumerate(['target','unchanged','eeg','reversed'],1):
            cloud=target if key=='target' else base.copy()
            if key in ('eeg','reversed'):
                cloud[:,[0,2]]=center+(base[:,[0,2]]-center)*np.exp(.5*sign*p[key]*ratios)
            # Fixed oblique view and magnification, same for all surfaces.
            px=.866*cloud[:,0]+.5*cloud[:,2]
            py=.85*cloud[:,1]+.527*(-.5*cloud[:,0]+.866*cloud[:,2])
            xx=col*230+115+px*93
            yy=top+78-py*93
            for a,b in zip(xx,yy):
                cv2.circle(canvas,(round(float(a)),round(float(b))),1,(98,103,35),-1,cv2.LINE_AA)
            if key!='target':
                loss=sum(np.mean(cKDTree(a).query(b)[0]**2) for a,b in [(cloud,target),(target,cloud)])
                np.testing.assert_allclose(loss,costs.loc[name,key],atol=1e-8,rtol=0)
                caption(col*230+115,top+177,f'Error {loss:.5f}',.52)
assert cv2.imwrite(str(here/'pair.png'),canvas)
print(costs.loc[[first,second],['unchanged','eeg','reversed']])
