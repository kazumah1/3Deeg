"""Relate measured variation across a movie orbit to its recorded EEG responses."""
from pathlib import Path
from itertools import combinations
import hashlib
import json
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'benchmark/height_profiles/direct_eeg'))
from test_width import bins,gram,forecast

def wins(pred,true):
    return (1+np.sign(pred)*np.sign(true))/2

def main():
    assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==(HERE/'lock.sha256').read_text().split()[0]
    with np.load(ROOT/'runs/diffusion-replication/fit.npz') as f:
        ids=f['ids']
    cats=np.array([n.rsplit('_',1)[0] for n in ids])
    groups=np.unique(cats)
    with np.load(ROOT/'benchmark/height_profiles/movies/measurements.npz') as f:
        keys=f['ids'].tolist(); idx=[keys.index(n) for n in ids]
        x=f['features'][idx]
        missing=int((f['areas'][idx]==0).sum())
    aspect=np.log(x[:,:,0]/x[:,:,1])
    measured=aspect.std(1)
    even=aspect[:,::2].std(1)
    odd=aspect[:,1::2].std(1)
    features={'first_view':[gram(np.log(x[:,0]),cats)],'static':[],'dynamic':[],'schedule':[]}
    roster=pd.read_csv(ROOT/'runs/repeat-gallery/source-hashes.csv.gz')
    pos=np.tile(np.linspace(-1,1,72),24)
    block=np.repeat(np.linspace(-1,1,24),72)
    clock=np.column_stack([pos**i*block**j for i in range(3) for j in range(3)])
    for v in [1,2,3,4,5,6,8,10,11,12]:
        with np.load(ROOT/f'data/neuro-3d/packed/sub{v:02d}_eeg.npz') as f:
            labels=f['label']
            np.testing.assert_array_equal(labels,roster[roster.viewer==v].sort_values('row').object)
            rows=np.array([np.flatnonzero(labels==k)[:2] for k in ids])
            assert rows.shape==(305,2) and len(np.unique(rows))==610
            for arm,field in [('dynamic','dyn'),('static','stat')]:
                features[arm].append(gram(bins(f[field],5)[rows].mean(1),cats))
            features['schedule'].append(gram(clock[rows].mean(1),cats))
    y=measured.copy()
    for c in groups:
        y[cats==c]-=y[cats==c].mean()
    records=[]
    for fold in range(5):
        hold=groups[fold::5]
        fit=~np.isin(cats,hold)
        predictions={k:forecast(g,fit,y) for k,g in features.items()}
        for c in hold:
            for a,b in combinations(np.flatnonzero(cats==c),2):
                row=dict(category=c,first=ids[a],second=ids[b],variation_difference=measured[a]-measured[b],
                         stability=wins(even[a]-even[b],odd[a]-odd[b]))
                for k,p in predictions.items():
                    row[k]=wins(p[a]-p[b],row['variation_difference'])
                records.append(row)
    frame=pd.DataFrame(records)
    assert len(frame)==610 and frame.groupby('category').size().eq(10).all()
    frame.to_csv(HERE/'pairs.csv',index=False)
    m=frame.groupby('category').mean(numeric_only=True)
    m['dynamic_minus_static']=m.dynamic-m.static
    m['dynamic_minus_schedule']=m.dynamic-m.schedule
    draws=np.random.default_rng(291519).integers(61,size=(10000,61))
    result={'substituted_views':missing}
    for k in ['stability',*features,'dynamic_minus_static','dynamic_minus_schedule']:
        v=m[k].to_numpy()
        result[k]=[v.mean(),*np.quantile(v[draws].mean(1),[.005,.995])]
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':
    main()
