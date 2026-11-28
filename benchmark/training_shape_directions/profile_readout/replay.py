"""Recreate the direct readout's surface results and its geometric agreement estimates."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

D=Path(__file__).resolve().parent
OMIT={'17_computer_keyboard','34_keg','50_pottery'}

def main(write):
    costs=pd.read_csv(D/'costs.csv.gz'); dirs=pd.read_csv(D/'directions.csv')
    assert len(costs)==1952 and not costs.duplicated(['object','source','sample']).any()
    assert costs.groupby(['category','panel','source','sample']).size().eq(2).all()
    assert costs.groupby(['object','sample']).average.nunique().eq(1).all()
    assert len(dirs)==976 and not dirs.duplicated(['category','panel','source','sample']).any()
    effects=[];direction=[]
    for n in [61,58]:
        cc=costs if n==61 else costs[~costs.category.isin(OMIT)]
        dd=dirs if n==61 else dirs[~dirs.category.isin(OMIT)]
        draw=np.random.default_rng(261152).integers(n,size=(10000,n))
        for (panel,sample),p in cc.groupby(['panel','sample']):
            grouped=p.groupby(['source','category']).mean(numeric_only=True)
            for source in ['eeg','movie','timing','true_profile']:
                t=grouped.loc[source].sort_index()
                assert len(t)==n
                arrs={k:t[k].to_numpy() for k in t}
                comps=[('profile','average'),('profile','profile_reversed')]
                if source!='true_profile':
                    comps.extend([('profile','direct'),('profile','shuffled'),('direct','average'),('direct','direct_reversed')])
                if source=='eeg':
                    clock=grouped.loc['timing'].reindex(t.index);arrs['timing']=clock.profile.to_numpy()
                    comps.append(('profile','timing'))
                for action,comp in comps:
                    a,b=arrs[action],arrs[comp]
                    assert np.isfinite(a).all() and np.isfinite(b).all()
                    lo,hi=np.quantile(100*(1-a[draw].mean(1)/b[draw].mean(1)),[.005,.995])
                    effects.append([n,panel,sample,source,action,comp,100*(1-a.mean()/b.mean()),lo,hi])
                g=dd[(dd.panel==panel)&(dd['sample']==sample)&(dd.source==source)].set_index('category').loc[t.index]
                for metric in ['profile_cos','coef_cos']:
                    v=g[metric].to_numpy()
                    lo,hi=np.quantile(v[draw].mean(1),[.005,.995])
                    direction.append([n,panel,sample,source,metric,v.mean(),lo,hi])
    for fn,cols,rows in [('effects.csv',['action','comparison'],effects),('agreement.csv',['metric'],direction)]:
        out=pd.DataFrame(rows,columns=['categories','panel','sample','source']+cols+['estimate','lower99','upper99'])
        path=D/fn
        if write:out.to_csv(path,index=False)
        else:pd.testing.assert_frame_equal(pd.read_csv(path),out,rtol=1e-10,atol=1e-12)
    print('Verified category-paired surface and direction estimates.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--write',action='store_true');main(p.parse_args().write)
