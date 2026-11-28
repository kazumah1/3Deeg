from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from run import main as replay

def main():
    assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==(HERE/'lock.sha256').read_text().split()[0]
    keys=['panel','category','object','sample']
    archive=pd.read_csv(HERE.parent/'costs.csv').set_index(keys)
    rows=[]
    def collect(panel,cat,name,sample,arm,f,b):
        cd=(f*f).mean()+(b*b).mean()
        np.testing.assert_allclose(cd,archive.loc[(panel,cat,name,sample),arm],atol=1e-8,rtol=0)
        p=(f<=.05).mean();r=(b<=.05).mean()
        rows.append(dict(panel=panel,category=cat,object=name,sample=sample,arm=arm,forward=f.mean(),
                         backward=b.mean(),distance=f.mean()+b.mean(),median=np.median(f)+np.median(b),
                         precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0,squared=cd))
    replay(collect)
    df=pd.DataFrame(rows)
    assert len(df)==1464 and not df.duplicated(keys+['arm']).any()
    df.to_csv(HERE/'scores.csv',index=False)
    boot=np.random.default_rng(291532).integers(61,size=(10000,61))
    out={}
    for (panel,sample),g in df.groupby(['panel','sample']):
        means=g.groupby(['arm','category']).mean(numeric_only=True)
        entry={}
        for arm in ['unchanged','swapped']:
            results={}
            for k in ['distance','median','forward','backward','f1','precision','recall']:
                x=means.loc['aligned',k].to_numpy();y=means.loc[arm,k].to_numpy()
                u=np.r_[x.mean(),x[boot].mean(1)];v=np.r_[y.mean(),y[boot].mean(1)]
                gain=100*(u-v) if k in ['f1','precision','recall'] else 100*(1-u/v)
                results[k]=[gain[0],*np.quantile(gain[1:],[.005,.995])]
            entry[arm]=results
        out[panel+'_'+sample]=entry
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['new_primary'])
if __name__=='__main__':
    main()
