import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

here=Path(__file__).resolve().parent
gallery=here.parents[2]
root=gallery.parents[3]
forecast=pd.read_csv(here.parent/'forecasts.csv').set_index(['panel','category'])
archive=pd.read_csv(gallery/'assignments.csv').set_index('category')
with np.load(root/'runs/diffusion-replication/query.npz') as q:
    meta=pd.DataFrame({'panel':q['panels'],'category':q['categories'],'object':q['ids']})
    sources={k:q[k].astype(float) for k in ['movie','eeg','timing']}
assert meta.object.is_unique and len(forecast)==122 and forecast.index.is_unique
rows=[]
for key,group in meta.groupby(['panel','category']):
    i,j=group.index
    visual=sources['movie'][i]-sources['movie'][j]
    eeg,schedule=[(sources[k][i]-sources[k][j])@visual for k in ['eeg','timing']]
    f=forecast.loc[key]
    assert eeg!=0 and schedule!=0 and (eeg>0)==f.correct
    if key[0]=='new':
        assert np.sign(schedule)==np.sign(archive.loc[key[1],'timing_sign_eeg_size'])
    rows.append(dict(panel=key[0],category=key[1],retained=f.confidence>=.75,eeg=eeg>0,schedule=schedule>0))
frame=pd.DataFrame(rows)
assert len(frame)==122
result={}
for (panel,retained),g in frame.groupby(['panel','retained']):
    eeg_only=int((g.eeg & ~g.schedule).sum())
    schedule_only=int((~g.eeg & g.schedule).sum())
    n=eeg_only+schedule_only
    result.setdefault(panel,{})['retained' if retained else 'skipped']=dict(n=len(g),both_correct=int((g.eeg & g.schedule).sum()),
        eeg_only=eeg_only,schedule_only=schedule_only,both_wrong=int((~g.eeg & ~g.schedule).sum()),
        exact_p=binomtest(eeg_only,n).pvalue if n else 1.)
(here/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
