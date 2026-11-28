"""Cross-fit a schedule-to-EEG nuisance model without using second-panel EEG to fit it."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]


def main():
    source=ROOT/'runs/diffusion-replication'
    with np.load(source/'query.npz') as f:
        ids,cats,panels=f['ids'],f['categories'],f['panels']
        eeg,clock,video=[f[k].astype(float) for k in ['eeg','timing','movie']]
    with np.load(source/'fit.npz') as f:
        traincats=np.array([n.rsplit('_',1)[0] for n in f['ids']])
        movies=f['video'].astype(float)
    costs=pd.read_csv(HERE.parents[2]/'costs.csv').query("sample=='primary'").set_index('object')
    original=np.stack([np.flatnonzero((cats==c)&(panels=='original')) for c in sorted(set(cats))])
    records=[]; errors=[]
    for i,cat in enumerate(sorted(set(cats))):
        calib=original[np.arange(61)!=i]
        test=np.flatnonzero((cats==cat)&(panels=='new'))
        assert calib.shape==(60,2) and len(test)==2 and not np.isin(cats[calib],cat).any()
        x=clock[calib[:,0]]-clock[calib[:,1]]
        y=eeg[calib[:,0]]-eeg[calib[:,1]]
        gram=x@x.T
        weights=np.linalg.solve(gram+np.trace(gram)/len(x)*np.eye(len(x)),y)
        nuisance=((clock[test]-clock[calib].mean(axis=(0,1)))@x.T)@weights
        observed=eeg[test[0]]-eeg[test[1]]
        estimated=nuisance[0]-nuisance[1]
        errors.append([np.sum((observed-estimated)**2),np.sum(observed**2)])
        center=movies[traincats==cat].mean(0)
        for j,k in enumerate(test):
            row=dict(category=cat,object=ids[k],unchanged=costs.loc[ids[k],'unchanged'])
            vectors={'eeg':eeg[k]-center,'adjusted':eeg[k]-center-nuisance[j],
                     'learned_schedule':nuisance[j],'raw_schedule':clock[k]-center}
            for key,vector in vectors.items():
                scores=(video[test]-center)@vector
                chosen=np.flatnonzero(scores==scores.max())
                correct=np.mean(chosen==j)
                row[key]=100*correct
                row[key+'_cost']=correct*costs.loc[ids[k],'local']+(1-correct)*costs.loc[ids[k],'swapped']
                if key=='adjusted':
                    row['reversed_cost']=(1-correct)*costs.loc[ids[k],'local']+correct*costs.loc[ids[k],'swapped']
            records.append(row)
    frame=pd.DataFrame(records)
    assert len(frame)==122 and frame.eeg.sum()==7500
    frame.to_csv(HERE/'object-scores.csv',index=False)
    m=frame.groupby('category').mean(numeric_only=True)
    boot=np.random.default_rng(261148).integers(61,size=(10000,61))
    def interval(x):
        return [x.mean(),*np.quantile(x[boot].mean(1),[.005,.995])]
    accuracy={k:interval(m[k].to_numpy()) for k in vectors}
    gaps={k:interval((m.adjusted-m[k]).to_numpy()) for k in ['eeg','learned_schedule','raw_schedule']}
    def reduction(x,y):
        return [100*(1-x.mean()/y.mean()),*np.quantile(100*(1-x[boot].mean(1)/y[boot].mean(1)),[.005,.995])]
    surface={k:reduction(m.adjusted_cost.to_numpy(),m[k].to_numpy()) for k in ['unchanged','reversed_cost','learned_schedule_cost','raw_schedule_cost']}
    err,baseline=np.array(errors).T
    result=dict(nuisance_squared_error_reduction_percent=reduction(err,baseline),accuracy=accuracy,
                adjusted_minus_control_pp=gaps,adjusted_surface_gain=surface,
                identification_passed=bool(accuracy['adjusted'][1]>50 and all(gaps[k][1]>0 for k in ['learned_schedule','raw_schedule'])))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
