"""Matched object and target supervision for direct neural versus stimulus features."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent))
from run import elongation


def binned(x,n):
    return x[:,:,:x.shape[-1]//n*n].reshape(len(x),x.shape[1],n,-1).mean(-1).reshape(len(x),-1)


def kernel(features,categories,n_fit):
    x=features.astype(float)
    for c in np.unique(categories):
        ix=np.flatnonzero(categories==c)
        x[ix]-=x[ix].mean(0)
    return x@x[:n_fit].T


def main():
    run=ROOT/'runs/diffusion-replication'
    with np.load(run/'fit.npz') as f, np.load(run/'query.npz') as q:
        train=f['ids'].tolist()
        names=train+q['ids'].tolist()
        n=len(train)
        cats=np.array([s.rsplit('_',1)[0] for s in train])
        target=elongation(f['points'])
        movies=np.concatenate([f['video'],q['movie']])
    assert n==305 and len(set(names))==len(names)==549
    for c in set(cats):
        target[cats==c]-=target[cats==c].mean()
    scores={'movie':[kernel(movies,cats,n)],'eeg':[],'schedule':[]}
    packed=ROOT/'data/neuro-3d/packed'
    roster=pd.read_csv(ROOT/'runs/repeat-gallery/source-hashes.csv.gz')
    for v in [1,2,3,4,5,6,8,10,11,12]:
        with np.load(packed/f'sub{v:02d}_eeg.npz') as data:
            labels=data['label']
            np.testing.assert_array_equal(labels,roster.query('viewer==@v').sort_values('row').object)
            ix=np.array([np.flatnonzero(labels==s)[:2] for s in names])
            assert ix.shape==(549,2) and np.unique(ix).size==1098
            stat,dyn=data['stat'],data['dyn']
        features=[binned(stat[:,:,75:125],5),binned(dyn[:,:,25:125],5),
                  np.concatenate([binned(dyn,20),binned(stat,10)],axis=1)]
        for feat in features:
            scores['eeg'].append(kernel(feat[ix].mean(1),cats,n))
        pos=np.tile(np.linspace(-1,1,72),24)
        block=np.repeat(np.linspace(-1,1,24),72)
        clock=np.stack([pos**i*block**j for i in range(3) for j in range(3)],axis=1)
        scores['schedule'].append(kernel(clock[ix].mean(1),cats,n))
    prior=json.loads((HERE.parent/'pair-scores.json').read_text())
    rows=[]
    for c in sorted(set(cats)):
        inside=np.flatnonzero(cats!=c)
        assert len(inside)==300
        forecasts={}
        for method,blocks in scores.items():
            combined=sum(g[:,inside]/g[inside,inside].mean() for g in blocks)/len(blocks)
            forecasts[method]=combined@np.linalg.solve(combined[inside]+np.eye(len(inside)),target[inside])
        for pair in (p for p in prior if p['category']==c):
            a,b=map(names.index,[pair['first'],pair['second']])
            assert min(a,b)>=n
            predictions={m:f[a]-f[b] for m,f in forecasts.items()}
            np.testing.assert_allclose(predictions['movie'],pair['predictions']['movie'],rtol=1e-6,atol=1e-8)
            values={m:50*(1+np.sign(v)*np.sign(pair['target_difference'])) for m,v in predictions.items()}
            rows.append(dict(category=c,panel=pair['panel'],sample=pair['sample'],first=pair['first'],second=pair['second'],
                             previous=100*pair['scores']['eeg'],**values))
    df=pd.DataFrame(rows);df.to_csv(HERE/'decisions.csv',index=False)
    boot=np.random.default_rng(261151).integers(61,size=(10000,61))
    result={}
    for (panel,sample),g in df.groupby(['panel','sample']):
        assert len(g)==61 and g.category.nunique()==61
        terms={k:g[k].to_numpy() for k in ['movie','eeg','schedule','previous']}
        for k in ['schedule','previous']:
            terms['eeg_minus_'+k]=terms['eeg']-terms[k]
        result.setdefault(panel,{})[sample]={k:[x.mean(),*np.quantile(x[boot].mean(1),[.005,.995])] for k,x in terms.items()}
    new=result['new']
    result['passed']=all(new['all'][k][1]>v and all(new[s][k][0]>v for s in ['A','B'])
                         for k,v in [('eeg',50),('eeg_minus_schedule',0),('eeg_minus_previous',0)])
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
