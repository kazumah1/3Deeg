from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
gallery=here.parents[1]
assert hashlib.sha256((here/'PROTOCOL.md').read_bytes()).hexdigest()==(here/'lock.sha256').read_text().split()[0]
draw=np.random.default_rng(291609).integers(61,size=(10000,61))
report={}
ledger=[]
for panel,src in [('original',here.parent/'transfer'),('second',gallery)]:
    coef=pd.read_csv(src/'assignments.csv').set_index('category')
    costs=pd.read_csv(src/'costs.csv')
    assert coef.index.is_unique and len(coef)==61 and costs.groupby(['category','sample']).size().eq(2).all()
    frames={}
    for sample,g in costs.groupby('sample'):
        m=g.groupby('category').mean(numeric_only=True).sort_index()
        positive=coef.loc[m.index,'eeg'].to_numpy()>0
        assert (coef.eeg!=0).all()
        frames[sample]=np.stack([m.unchanged,np.where(positive,m.eeg,m.reversed),np.where(positive,m.reversed,m.eeg)],axis=1)
    for grade,fit in [('primary','second'),('second','primary')]:
        search,test=frames[fit],frames[grade]
        ix=np.arange(61)
        sign=search[:,1:].argmin(axis=1)+1
        action=search.argmin(axis=1)
        double=test[ix,sign]
        triple=test[ix,action]
        out={'selection_counts':np.bincount(action,minlength=3).tolist(),
             'linked_beats_exchanged':int((test[:,1]<test[:,2]).sum()),
             'direction_agreement':int((sign==test[:,1:].argmin(axis=1)+1).sum())}
        for label,loss,ref in [('two_vs_identity',double,test[:,1]),('three_vs_identity',triple,test[:,1]),('three_vs_unchanged',triple,test[:,0])]:
            gains=100*(1-loss[draw].mean(1)/ref[draw].mean(1))
            out[label]=[100*(1-loss.mean()/ref.mean()),*np.quantile(gains,[.005,.995])]
        report[panel+'_'+grade]=out
        for i,cat in enumerate(sorted(coef.index)):
            ledger.append(dict(panel=panel,grade=grade,category=cat,choice=['unchanged','linked','exchanged'][action[i]],linked=test[i,1],exchanged=test[i,2],unchanged=test[i,0],selected=triple[i]))
pd.DataFrame(ledger).to_csv(here/'categories.csv',index=False)
(here/'results.json').write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k.endswith('primary')})
