import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit

here=Path(__file__).resolve().parent
gallery=here.parents[1]
sys.path.insert(0,str(gallery))
from run import ROOT, fit_slope, margin
with np.load(ROOT/'runs/diffusion-replication/query.npz') as q:
    ids=pd.DataFrame({'object':q['ids'],'category':q['categories'],'panel':q['panels']})
    eeg=q['eeg'].astype(float)
    movie=q['movie'].astype(float)
assert ids.object.is_unique and len(ids)==244
rows=[]
for (panel,cat),g in ids.groupby(['panel','category']):
    i,j=g.index
    rows.append((panel,cat,margin(eeg[i]-eeg[j],movie[i]-movie[j])))
pairs=pd.DataFrame(rows,columns=['panel','category','margin'])
archive=pd.read_csv(gallery/'assignments.csv').set_index('category')
draw=np.random.default_rng(291545).integers(61,size=(10000,61))
report={}
records=[]
for panel,g in pairs.groupby('panel'):
    probabilities=[]; constant=[]
    g=g.sort_values('category')
    for row in g.itertuples():
        train=pairs.loc[(pairs.panel!=panel)&(pairs.category!=row.category),'margin'].to_numpy()
        assert len(train)==60 and row.margin!=0
        prob=expit(fit_slope(train)*abs(row.margin))
        probabilities.append(prob)
        constant.append(np.mean(train>0))
        if panel=='new':
            np.testing.assert_allclose(prob,(1+abs(archive.loc[row.category,'eeg']))/2,rtol=0,atol=1e-9)
        records.append([panel,row.category,prob,constant[-1],row.margin>0])
    p=np.asarray(probabilities); h=(g.margin>0).to_numpy(); gate=p>=.75
    learned=(p-h)**2
    base=(constant-h)**2
    delta=base-learned
    report[panel]=dict(retained=int(gate.sum()),correct_retained=int(h[gate].sum()),skipped=int((~gate).sum()),
        correct_skipped=int(h[~gate].sum()),retained_mean_forecast=p[gate].mean(),brier=learned.mean(),
        constant_brier=base.mean(),brier_gain=[delta.mean(),*np.quantile(delta[draw].mean(1),[.005,.995])])
pd.DataFrame(records,columns=['panel','category','confidence','constant','correct']).to_csv(here/'forecasts.csv',index=False)
(here/'results.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
