import argparse
import numpy as np
import pandas as pd
from replay import D,OMIT

def main(write):
    raw=pd.read_csv(D/'outline-costs.csv.gz')
    assert len(raw)==488 and not raw.duplicated(['object','sample']).any()
    choices=pd.read_csv(D/'outline-predictions.csv')
    assert len(choices)==488 and not choices.duplicated(['category','panel','method']).any()
    out=[];ids=[]
    for n in [61,58]:
        g=raw if n==61 else raw[~raw.category.isin(OMIT)]
        p=choices if n==61 else choices[~choices.category.isin(OMIT)]
        draw=np.random.default_rng(261152).integers(n,size=(10000,n))
        for (panel,sample),t in g.groupby(['panel','sample']):
            assert (t.groupby('category').size()==2).all()
            c=t.groupby('category').mean(numeric_only=True)
            assert len(c)==n
            comparisons={'outline':['average','outline_reversed','movie','direct'],'direct':['average','direct_reversed'],
                         'gallery_eeg':['average','gallery_eeg_reversed','gallery_timing','outline'],
                         'gallery_timing':['average','gallery_timing_reversed']}
            for method,controls in comparisons.items():
                for ref in controls:
                    x,y=c[method].to_numpy(),c[ref].to_numpy()
                    ci=np.quantile(100*(1-x[draw].mean(1)/y[draw].mean(1)),[.005,.995])
                    out.append([n,panel,sample,method,ref,100*(1-x.mean()/y.mean()),*ci])
        for (panel,method),t in p[p.method.str.startswith('gallery_')].groupby(['panel','method']):
            sign=t.sort_values('category').assignment.to_numpy()
            assert len(sign)==n and set(sign)<={1,0,-1}
            acc=(sign+1)/2
            ci=np.quantile(acc[draw].mean(1),[.005,.995])
            ids.append([n,panel,method,int((sign==1).sum()),int((sign==0).sum()),acc.mean(),*ci])
    for path,rows,cols in [('outline-effects.csv',out,['categories','panel','sample','method','control','estimate','lower99','upper99']),
                           ('gallery-accuracy.csv',ids,['categories','panel','method','correct','ties','fraction','lower99','upper99'])]:
        f=pd.DataFrame(rows,columns=cols)
        if write:f.to_csv(D/path,index=False)
        else:pd.testing.assert_frame_equal(f,pd.read_csv(D/path),rtol=1e-10,atol=1e-12)
    print('Verified silhouette comparisons and gallery assignments.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--write',action='store_true');main(p.parse_args().write)
