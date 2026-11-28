"""Replay projection, surface costs and within-pair agreement on the original checkpoint."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

D=Path(__file__).resolve().parent
CONTRASTS=[(m,b) for m in ['full','projected','residual','target_projected'] for b in ['average',m+'_reverse']]
CONTRASTS += [('projected','rotated'),('target_projected','target_rotated'),('projected','full'),
              ('full','residual'),('residual','full'),('full','projected'),('rotated','average')]

def interval(point,boot):
    return [point,*np.quantile(boot,[.005,.995])]

def summaries():
    costs=pd.read_csv(D/'costs.csv.gz')
    dirs=pd.read_csv(D/'directions.csv')
    components=pd.read_csv(D/'components.csv')
    exclusions=set((D/'geometry-exclusions.txt').read_text().splitlines())
    assert len(costs)==288 and not costs.duplicated(['object','sample']).any()
    assert len(dirs)==144 and not dirs.duplicated(['category','sample']).any()
    assert len(components)==144 and len(exclusions)==6
    coeff=pd.read_csv(D/'coefficients.csv')
    # Recompute agreement from the exported coordinates, checking the sign convention.
    for c,g in coeff.groupby('category'):
        for sample in ['A','B']:
            a=g.eeg.to_numpy();b=g['mesh_'+sample].to_numpy()
            num=np.linalg.norm(a)*np.linalg.norm(b)
            cos=(a@b)/num if num else 0.
            np.testing.assert_allclose(dirs.loc[(dirs.category==c)&(dirs['sample']==sample),'cosine'],cos,atol=1e-10)
    out=[];diagnostics=[]
    for n in [72,66]:
        cats=sorted(set(costs.category)-(exclusions if n==66 else set()))
        assert len(cats)==n
        draw=np.random.default_rng(261150).integers(n,size=(10000,n))
        for sample in ['A','B']:
            raw=costs[(costs['sample']==sample)&(costs.category.isin(cats))]
            assert (raw.groupby('category').size()==2).all()
            f=raw.groupby('category').mean(numeric_only=True).loc[cats]
            for m,b in CONTRASTS:
                x,y=f[m].to_numpy(),f[b].to_numpy()
                out.append([n,sample,m,b,*interval(100*(1-x.mean()/y.mean()),100*(1-x[draw].mean(1)/y[draw].mean(1)))])
            diag=dirs[dirs['sample']==sample].set_index('category').loc[cats].join(components.groupby('category')[['energy','rotated_energy']].mean())
            for k in ['energy','rotated_energy','cosine','positive','geometry_cosine','ratio']:
                v=diag[k].to_numpy()
                reduce=np.nanmedian if k=='ratio' else np.mean
                diagnostics.append([n,sample,k,*interval(reduce(v),reduce(v[draw],axis=1))])
    return pd.DataFrame(out,columns=['categories','sample','edit','comparison','percent','lower99','upper99']),pd.DataFrame(diagnostics,columns=['categories','sample','measurement','value','lower99','upper99'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--write',action='store_true');args=p.parse_args()
    for name,df in zip(['effects.csv','summary.csv'],summaries(),strict=True):
        if args.write:df.to_csv(D/name,index=False)
        else:pd.testing.assert_frame_equal(df,pd.read_csv(D/name),rtol=1e-10,atol=1e-12)
    print('Saved projection results.' if args.write else 'All projection contrasts, coefficient directions and intervals reproduced.')
