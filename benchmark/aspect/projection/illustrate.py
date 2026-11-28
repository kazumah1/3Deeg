"""Illustrate the first development object and sibling at fixed orbit phases."""
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
import cv2
import numpy as np
import pandas as pd
from run import ROOT,HERE

with np.load(ROOT/'runs/diffusion-replication/fit.npz') as f:
    names=f['ids'][:2]
    clouds=f['points'][:2]
cases=pd.read_csv(HERE/'objects.csv').set_index('object')
canvas=np.full((430,860,3),248,np.uint8)
def label(t,x,y):
    cv2.putText(canvas,t,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.51,(40,40,40),1,cv2.LINE_AA)
with ZipFile(ROOT/'data/neuro-3d/archives/video_new.zip') as archive:
    for row,(name,cloud) in enumerate(zip(names,clouds)):
        cfg=cases.loc[name]
        assert (cfg.axis,cfg.sign,cfg.elevation)==('z',1,45)
        start=30+row*200
        label(str(name),6,start)
        with NamedTemporaryFile(dir=HERE,suffix='.mp4') as scratch:
            scratch.write(archive.read('video_new/'+name+'.mp4'));scratch.flush()
            cap=cv2.VideoCapture(scratch.name)
            ok,img=cap.read();cap.release()
            assert ok
        canvas[start+5:start+165,8:168]=cv2.resize(img,(160,160))
        for j,deg in enumerate([0,72,144]):
            angle=np.deg2rad(deg)
            x,y,z=cloud.T
            u=x*np.cos(angle)+y*np.sin(angle)
            v=(-x*np.sin(angle)+y*np.cos(angle)-z)/np.sqrt(2)
            uv=np.stack([u,v],axis=1)
            uv-=.5*(uv.max(0)+uv.min(0))
            pts=np.rint(uv*145/np.ptp(uv,axis=0).max()).astype(int)+[290+210*j,start+85]
            canvas[pts[:,1],pts[:,0]]=[140,91,36]
        if row==1:
            for text,xpos in [('Movie frame 1',8),('Projection 0 deg',217),('Projection 72 deg',426),('Projection 144 deg',636)]:
                label(text,xpos,422)
assert cv2.imwrite(str(HERE/'projection-example.png'),canvas)
