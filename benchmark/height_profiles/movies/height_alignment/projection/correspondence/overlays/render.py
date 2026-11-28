from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
import hashlib
import runpy
import cv2
import numpy as np
import pandas as pd


here=Path(__file__).resolve().parent
r=runpy.run_path(str(here.parent/'run.py'))
s=r['source']; ids=s['prior']['ids']; cats=s['cats']
assert set(r['angles'])=={'tilted'}
mesh=r['normalized'](s['features']['tilted'])
examples=[]
for cat in s['groups']:
    ix=np.flatnonzero(cats==cat)
    for j,k in enumerate(r['scores']['tilted'][cat][1].argmin(1)):
        examples.append((ix[j],ix[k]))
selected=[]
for ok in [True,False]:
    subset=[p for p in examples if (p[0]==p[1])==ok]
    selected.extend(sorted(subset,key=lambda p:hashlib.sha256(ids[p[0]].encode()).digest())[:3])
sheet=np.full((6*183+32,800,3),255,np.uint8)
def label(x,y,text):
    cv2.putText(sheet,text,(x,y+10),cv2.FONT_HERSHEY_SIMPLEX,.46,(0,0,0),1,cv2.LINE_AA)
for c,title in enumerate(['Movie frame','Foreground boundary','Linked mesh overlay','Retrieved mesh overlay']):
    label(c*200+8,8,title)
def overlay(frame,i,k,mask):
    movie=r['movie'][i]
    orders=[np.roll(seq,j) for seq in (np.arange(10),np.arange(10)[::-1]) for j in range(10)]
    def loss(seq):
        d=movie-mesh[k,seq]
        return (d[:,:2]**2).mean()+(d[:,2:]**2).mean()
    az=min(orders,key=loss)[0]*2*np.pi/10
    x,y,z=s['clouds'][k,s['feature_points']].T
    u=x*np.cos(az)+z*np.sin(az)
    v=-y*np.cos(np.pi/6)+(-x*np.sin(az)+z*np.cos(az))*np.sin(np.pi/6)
    uv=np.column_stack((u,v)); coords=np.column_stack(np.nonzero(mask))[:,::-1]
    span=np.ptp(uv,axis=0); size=np.ptp(coords,axis=0)
    scale=span@size/(span@span)
    pix=np.rint((uv-(uv.max(0)+uv.min(0))/2)*scale+(coords.max(0)+coords.min(0))/2).astype(int)
    valid=((pix>=0)&(pix<160)).all(1)
    points=np.zeros((160,160),np.uint8)
    points[pix[valid,1],pix[valid,0]]=255
    closed=cv2.morphologyEx(points,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    img=frame.copy()
    cv2.drawContours(img,cv2.findContours(closed,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,(255,40,180),1)
    return img
rows=[]
with ZipFile(s['prior']['ROOT']/'data/neuro-3d/archives/video_new.zip') as archive:
    for row,(i,k) in enumerate(selected):
        with NamedTemporaryFile(dir=here,suffix='.mp4') as f:
            f.write(archive.read('video_new/'+ids[i]+'.mp4'));f.flush()
            cap=cv2.VideoCapture(f.name);ok,frame=cap.read();cap.release();assert ok
        frame=cv2.resize(frame,(160,160),interpolation=cv2.INTER_AREA)
        bg=np.median(np.concatenate([frame[0],frame[-1],frame[:,0],frame[:,-1]]),axis=0)
        fg=(np.abs(frame-bg).max(2)>12).astype('uint8')
        _,lab,stats,_=cv2.connectedComponentsWithStats(fg,8)
        mask=(lab==1+stats[1:,cv2.CC_STAT_AREA].argmax()).astype('uint8')
        outlined=frame.copy()
        cv2.drawContours(outlined,cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,(0,200,0),1)
        rows.append([ids[i],ids[k],mask.sum()/fg.sum()])
        for col,img in enumerate([frame,outlined,overlay(frame,i,i,mask),overlay(frame,i,k,mask)]):
            sheet[row*183+45:row*183+205,col*200+8:col*200+168]=img
        label(8,row*183+31,ids[i]+'   '+('matched' if i==k else 'retrieved '+ids[k]))
assert cv2.imwrite(str(here/'examples.png'),sheet)
pd.DataFrame(rows,columns=['linked','retrieved','component_fraction']).to_csv(here/'examples.csv',index=False)
