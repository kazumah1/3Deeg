import argparse
from pathlib import Path
import numpy as np
import pandas as pd

D=Path(__file__).resolve().parent
def analyze(costs):
    keys=['panel','category','object','sample']
    assert len(costs)==488 and not costs.duplicated(keys).any()
    records=[]
    for n in [61,58]:
        group=costs if n==61 else costs[~costs.category.isin(['17_computer_keyboard','34_keg','50_pottery'])]
        ix=np.random.default_rng(261150).integers(n,size=(10000,n))
        for (panel,sample),s in group.groupby(['panel','sample']):
            assert (s.groupby('category').size()==2).all()
            table=s.groupby('category').mean(numeric_only=True)
            assert len(table)==n
            for b in ['average','reverse','rotated']:
                a,y=table.projected.to_numpy(),table[b].to_numpy()
                ci=np.quantile(100*(1-a[ix].mean(1)/y[ix].mean(1)),[.005,.995])
                records.append([n,panel,sample,b,100*(1-a.mean()/y.mean()),*ci])
    return pd.DataFrame(records,columns=['categories','panel','sample','comparison','percent','lower99','upper99'])
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--write',action='store_true');opts=arg.parse_args()
    res=analyze(pd.read_csv(D/'refit-capacity-costs.csv.gz'));path=D/'refit-capacity-effects.csv'
    if opts.write:res.to_csv(path,index=False)
    else:pd.testing.assert_frame_equal(res,pd.read_csv(path),rtol=1e-10,atol=1e-12)
    print('Checked the four-coordinate capacity calculations.')
