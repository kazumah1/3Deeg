from pathlib import Path
from tempfile import TemporaryDirectory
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
    old=pd.read_csv(HERE.parent/'costs.csv').set_index(['category','object','sample'])
    rows=[]
    def collect(cat,name,sample,arm,f,b):
        cd=(f**2).mean()+(b**2).mean()
        np.testing.assert_allclose(cd,old.loc[(cat,name,sample),arm],atol=1e-8,rtol=0)
        p=(f<=.05).mean();r=(b<=.05).mean()
        rows.append(dict(category=cat,object=name,sample=sample,arm=arm,distance=f.mean()+b.mean(),
                         median=np.median(f)+np.median(b),precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0))
    with TemporaryDirectory(dir=HERE) as output:
        replay(output_dir=Path(output),inspect_distances=collect)
    df=pd.DataFrame(rows)
    assert len(df)==1464 and not df.duplicated(['object','sample','arm']).any()
    df.to_csv(HERE/'scores.csv',index=False)
    draws=np.random.default_rng(291533).integers(61,size=(10000,61))
    result={}
    for sample,g in df.groupby('sample'):
        m=g.groupby(['arm','category']).mean(numeric_only=True)
        out={}
        for arm in ['unchanged','reversed','timing','timing_sign_eeg_size']:
            out[arm]={}
            for metric in ['distance','median','precision','recall','f1']:
                u=m.loc['eeg',metric].to_numpy();v=m.loc[arm,metric].to_numpy()
                x=np.r_[u.mean(),u[draws].mean(1)];y=np.r_[v.mean(),v[draws].mean(1)]
                gain=100*(1-x/y) if metric in ['distance','median'] else 100*(x-y)
                out[arm][metric]=[gain[0],*np.quantile(gain[1:],[.005,.995])]
        result[sample]=out
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:(v['distance'],v['f1']) for k,v in result['primary'].items()})
if __name__=='__main__':
    main()
