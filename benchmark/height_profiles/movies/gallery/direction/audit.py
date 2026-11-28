from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE=Path(__file__).resolve().parent
def sign_test(values):
    values=np.asarray(values)
    wins=int((values>0).sum()); n=int((values!=0).sum())
    if n==0:
        return dict(wins=0,non_ties=0,ties=len(values),p=None,ci99=None)
    test=binomtest(wins,n,.5)
    ci=test.proportion_ci(.99,method='exact')
    return dict(wins=wins,non_ties=n,ties=len(values)-n,p=test.pvalue,ci99=[ci.low,ci.high])

def main():
    assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==(HERE/'lock.sha256').read_text().split()[0]
    assignments=pd.read_csv(HERE.parent/'assignments.csv').set_index('category').sort_index()
    alt='timing_sign_eeg_size'
    direction=np.sign(assignments.eeg)*np.sign(assignments[alt])
    assert len(direction)==61 and direction.index.is_unique
    np.testing.assert_allclose(abs(assignments.eeg[direction!=0]),abs(assignments.loc[direction!=0,alt]),atol=1e-12)
    costs=pd.read_csv(HERE.parent/'costs.csv')
    coverage=pd.read_csv(HERE.parent/'coverage/scores.csv')
    counts=direction.value_counts()
    out=dict(same=int(counts.get(1,0)),opposite=int(counts.get(-1,0)),zero=int(counts.get(0,0)))
    selected=direction.index[direction==-1]
    out['identity']=sign_test(assignments.loc[selected,'eeg'])
    details=assignments[['eeg',alt]].assign(direction=direction)
    for sample in ['primary','second']:
        s=costs[costs['sample']==sample].groupby('category')[['eeg',alt,'reversed']].mean()
        u=coverage[coverage['sample']==sample].groupby(['category','arm']).distance.mean().unstack()
        for metric,df in [('squared',s),('unsquared',u)]:
            df=df.reindex(direction.index)
            np.testing.assert_allclose(df.loc[direction==1,alt],df.loc[direction==1,'eeg'],rtol=0,atol=1e-12)
            np.testing.assert_allclose(df.loc[selected,alt],df.loc[selected,'reversed'],rtol=0,atol=1e-12)
            gain=df[alt]-df.eeg
            loo=100*(gain.sum()-gain)/(df[alt].sum()-df[alt])
            largest=gain.idxmax()
            identity=assignments.loc[selected,'eeg']>0
            delta=gain.loc[selected]
            out[sample+'_'+metric]=dict(surface=sign_test(delta),gain=100*gain.sum()/df[alt].sum(),
                 loo_range=[loo.min(),loo.max()],largest=largest,without_largest=loo[largest],
                 correct_id_surface_wins=int(((delta>0)&identity).sum()),wrong_id_surface_wins=int(((delta>0)&~identity).sum()))
            details[sample+'_'+metric+'_difference']=gain
    details.to_csv(HERE/'pairs.csv')
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':
    main()
