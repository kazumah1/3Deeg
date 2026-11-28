from itertools import combinations
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from test_width import ROOT, neural_kernels, forecast, spans, slopes
with np.load(ROOT/'runs/diffusion-replication/fit.npz') as z:
    ids,clouds=z['ids'],z['points']
cats=np.array([n.rsplit('_',1)[0] for n in ids])
groups=np.unique(cats)
with np.load(here.parents[1]/'movies/measurements.npz') as z:
    keys=z['ids'].tolist()
    optics=z['features'][[keys.index(k) for k in ids]].reshape(305,-1)
eeg,clock=neural_kernels(ids,cats)
y=np.log(np.stack([spans(c) for c in clouds])).reshape(305,8)
yc=y.copy()
for cat in groups:
    yc[cats==cat]-=yc[cats==cat].mean(0)
measure=np.random.default_rng(261142).permutation(8192)[1024:3072]
truth=np.log(np.stack([spans(c[measure]) for c in clouds]))
old=pd.read_csv(here.parent/'costs.csv').set_index(['object','donor'])
def parts(v):
    axis=v.mean(0)
    return {'extent':axis.mean(),'anisotropy':axis[0]-axis[1],'local':v-axis}
def hit(x,y):
    return (1+(np.sign(x)*np.sign(y)).mean())/2
rows=[]
for fold in range(5):
    hold=groups[fold::5]
    fit=~np.isin(cats,hold)
    predictions={'eeg':forecast(eeg,fit,yc),'schedule':forecast(clock,fit,yc),'movie':optics@slopes(optics[fit],y[fit],cats[fit])}
    for cat in hold:
        for a,b in combinations(np.flatnonzero(cats==cat),2):
            actual=truth[a]-truth[b]
            rec={'category':cat,'object':ids[a],'donor':ids[b]}
            for method,v in predictions.items():
                pred=(v[a]-v[b]).reshape(4,2)
                np.testing.assert_allclose(hit(pred,actual),old.loc[(ids[a],ids[b]),method+'_sign'],rtol=0,atol=1e-12)
                for k,val in parts(pred).items():
                    rec[method+'_'+k]=hit(val,parts(actual)[k])
            rows.append(rec)
frame=pd.DataFrame(rows)
assert len(frame)==610 and frame.groupby('category').size().eq(10).all()
m=frame.groupby('category').mean(numeric_only=True)
draw=np.random.default_rng(291553).integers(61,size=(10000,61))
out={}
for k in ['local','extent','anisotropy']:
    out[k]={}
    for method in ['eeg','movie','schedule','eeg_minus_schedule']:
        v=(m['eeg_'+k]-m['schedule_'+k] if method=='eeg_minus_schedule' else m[method+'_'+k]).to_numpy()*100
        out[k][method]=[v.mean(),*np.quantile(v[draw].mean(1),[.005,.995])]
(here/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
