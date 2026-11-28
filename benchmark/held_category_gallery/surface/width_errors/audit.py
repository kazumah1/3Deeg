"""Attribute the visual-to-mesh gap to errors in signed width changes."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from run import main as replay

def agreement(a,b):
    return (1+np.sign(a)*np.sign(b))/2

def main():
    assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==(HERE/'lock.sha256').read_text().split()[0]
    index=['category','object','sample']
    p_ref=pd.read_csv(HERE.parent/'costs.csv').set_index(index).movie
    t_ref=pd.read_csv(HERE.parent/'geometry-costs.csv').set_index(index).geometry
    scores=[]; measurements=[]
    def inspect(cat,pair,base,pred,true,check,evaluate):
        def change(x):
            return np.clip((x[0]-x[1])/2,-np.log(2),np.log(2))
        p,t,c=map(change,[pred,true,check])
        for i in range(8):
            measurements.append(dict(category=cat,first=pair[0],second=pair[1],band=i//2+1,axis='xz'[i%2],
                                     predicted=p[i],measured=t[i],replicate=c[i],sign_agreement=agreement(p[i],t[i]),
                                     reliability=agreement(t[i],c[i]),pred_size=abs(p[i]),true_size=abs(t[i])))
        for arm,d in [('P',p),('S',np.sign(t)*abs(p)),('M',np.sign(p)*abs(t)),('T',t)]:
            for row in evaluate(pair,base,np.stack([d,-d])):
                scores.append(dict(category=cat,object=row['object'],sample=row['sample'],arm=arm,
                                   cost=row['movie'],base=row['unchanged']))
    replay(inspect)
    df=pd.DataFrame(scores)
    table=df.pivot(index=index,columns='arm',values='cost')
    for arm,ref in [('P',p_ref),('T',t_ref)]:
        np.testing.assert_allclose(table[arm],ref.reindex(table.index),atol=1e-9,rtol=0)
    table['base']=df.groupby(index).base.first()
    table.to_csv(HERE/'costs.csv')
    raw=pd.DataFrame(measurements)
    assert len(raw)==21*8 and len(table)==84
    raw.to_csv(HERE/'widths.csv',index=False)
    boot=np.random.default_rng(291515).integers(11,size=(10000,11))
    result={}
    def avg(x):
        return np.r_[x.mean(),x[boot].mean(1)]
    def summarize(v):
        return [v[0],*np.quantile(v[1:],[.005,.995])]
    for sample,g in table.groupby(level='sample'):
        m=g.groupby(level='category').mean()
        p,s,h,t,base=[avg(m[k].to_numpy()) for k in ['P','S','M','T','base']]
        direction=50*((p-s)+(h-t))/base
        magnitude=50*((p-h)+(s-t))/base
        np.testing.assert_allclose(direction+magnitude,100*(p-t)/base,atol=1e-10)
        result[sample]={k:summarize(v) for k,v in [('direction',direction),('magnitude',magnitude),
                        ('direction_minus_magnitude',direction-magnitude),('repair_sign',100*(p-s)/base),
                        ('repair_magnitude',100*(p-h)/base),('repair_both',direction+magnitude)]}
    m=raw.groupby('category').mean(numeric_only=True)
    result['descriptors']={k:summarize(avg(m[k].to_numpy())) for k in ['sign_agreement','reliability','pred_size','true_size']}
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':
    main()
