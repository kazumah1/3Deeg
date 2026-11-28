from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from score import main as replay,ROOT

def main():
    assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==(HERE/'lock.sha256').read_text().split()[0]
    choices=np.indices((4,)*5).reshape(5,-1)
    records=[]
    def inspect(cat,options,near,sign,clock):
        assert options.shape==(10,4,3)
        pair=options[np.arange(10),near].sum(0)
        np.testing.assert_array_equal(np.sign(pair[:2]),[sign,clock])
        complement=options[np.arange(10),3-near].sum(0)
        left=options[np.arange(5)[:,None],choices].sum(0)
        right=options[5+np.arange(5)[:,None],choices].sum(0)
        count=left[:,None,2]+right[None,:,2]
        balanced=count==5
        assert balanced.any() and count.size==4**10
        entry=dict(category=cat,nearest=(1+sign)/2,complement=(1+np.sign(complement[0]))/2,
                   balanced_fraction=balanced.mean())
        for col,arm in enumerate(['eeg','schedule']):
            hit=(1+np.sign(left[:,None,col]+right[None,:,col]))/2
            entry['uniform_'+arm]=hit.mean()
            entry['balanced_'+arm]=hit[balanced].mean()
        records.append(entry)
    replay(inspect)
    frame=pd.DataFrame(records).set_index('category').sort_index()
    assert len(frame)==61 and frame.nearest.sum()==42
    frame.to_csv(HERE/'categories.csv')
    source=ROOT/'benchmark/height_profiles/movies/costs.csv'
    optical=pd.read_csv(source).query("panel=='new'").groupby(['sample','category']).mean(numeric_only=True)
    draw=np.random.default_rng(291535).integers(61,size=(10000,61))
    def avg(x):
        x=np.asarray(x)
        return np.r_[x.mean(),x[draw].mean(1)]
    def summary(v):
        return [v[0],*np.quantile(v[1:],[.005,.995])]
    result={'nearest':summary(avg(frame.nearest)),'complement':summary(avg(frame.complement)),
            'nearest_minus_complement':summary(avg(frame.nearest-frame.complement)),
            'agreement':summary(avg(frame.nearest==frame.complement)),
            'balanced_fraction_range':[frame.balanced_fraction.min(),frame.balanced_fraction.max()]}
    for arm in ['uniform','balanced']:
        hit=frame[arm+'_eeg'];clock=frame[arm+'_schedule']
        out={'eeg':summary(avg(hit)),'schedule':summary(avg(clock)),'difference':summary(avg(hit-clock)),
             'invariant':int(hit.isin([0,1]).sum())}
        for sample in ['primary','second']:
            costs=optical.loc[sample].reindex(frame.index)
            def cost(h):
                return avg(h*costs.local+(1-h)*costs.swapped)
            out[sample]={k:summary(100*(1-cost(hit)/v)) for k,v in [('unchanged',avg(costs.unchanged)),('schedule',cost(clock))]}
        result[arm]=out
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':
    main()
