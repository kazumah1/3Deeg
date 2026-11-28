"""Replay gallery shape selection with nonoverlapping and exhaustive viewer pools."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]


def main():
    with np.load(ROOT/'runs/eeg-viewer-dependence/contributions.npz') as f:
        viewers=f['viewers'].tolist()
        ix=f['keys'].tolist()
        contributions=f['query'].astype(float)
    assert viewers==sorted(viewers) and len(set(viewers))==10
    with np.load(ROOT/'runs/diffusion-replication/query.npz') as q:
        assert ix==q['ids'].tolist()
        movie=q['movie'].astype(float)
        timing=q['timing'].astype(float)
    assignments=pd.read_csv(HERE.parent/'assignments.csv').sort_values('category')
    gallery=pd.read_csv(HERE.parents[1]/'costs.csv').query("panel=='new'")
    first=[ix.index(s) for s in assignments['first']]
    second=[ix.index(s) for s in assignments['second']]
    visual=movie[first]-movie[second]
    evidence=np.einsum('vij,ij->vi',contributions[:,first]-contributions[:,second],visual)
    full=np.sign(evidence.sum(0))
    np.testing.assert_array_equal(full,assignments.hard)
    schedule=np.sign(((timing[first]-timing[second])*visual).sum(1))
    pools={'A':np.arange(0,10,2),'B':np.arange(1,10,2),'all':np.arange(10)}
    report={'viewer_ids':{k:[viewers[i] for i in indices] for k,indices in pools.items()}}
    boot=np.random.default_rng(261146).integers(61,size=(10000,61))
    def accuracy(sign):
        return np.mean(50*(1+sign))
    signs={k:np.sign(evidence[sel].sum(0)) for k,sel in pools.items()}
    report['agreement_count']=int((signs['A']==signs['B']).sum())
    subsets=[]
    for sample,group in gallery.groupby('sample'):
        assert group.groupby('category').size().eq(2).all()
        costs=group.groupby('category').mean(numeric_only=True).loc[assignments.category]
        base=costs.unchanged.to_numpy()
        def select(sign):
            return np.where(sign>0,costs.local,np.where(sign<0,costs.swapped,base))
        report[sample]={}
        for label,sign in signs.items():
            fitted=select(sign)
            stats={'accuracy':accuracy(sign)}
            for key,ref in [('unchanged',base),('reversed',select(-sign)),('schedule',select(schedule))]:
                delta=100*(1-fitted[boot].mean(1)/ref[boot].mean(1))
                stats[key]=[100*(1-fitted.mean()/ref.mean()),*np.quantile(delta,[.005,.995])]
            report[sample][label]=stats
        if sample=='primary':
            for n in range(1,11):
                for subset in combinations(range(10),n):
                    sign=np.sign(evidence[list(subset)].sum(0))
                    subsets.append(dict(viewers=','.join(str(viewers[i]) for i in subset),n=n,accuracy=accuracy(sign),
                                        gain=100*(1-select(sign).mean()/base.mean())))
    frame=pd.DataFrame(subsets)
    assert len(frame)==1023
    frame.to_csv(HERE/'subsets.csv',index=False)
    frame.groupby('n')[['accuracy','gain']].agg(['median','min','max']).to_csv(HERE/'pool-sizes.csv')
    report['passed']=all(report['primary'][g][k][1]>0 and report['second'][g][k][0]>0 for g in ['A','B'] for k in ['unchanged','reversed','schedule'])
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
