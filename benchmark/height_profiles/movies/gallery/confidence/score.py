"""Replay the forecast-confidence gate without fitting thresholds to surface costs."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
assert hashlib.sha256((here/'PROTOCOL.md').read_bytes()).hexdigest()==(here/'lock.sha256').read_text().split()[0]
assign=pd.read_csv(here.parent/'assignments.csv').set_index('category').sort_index()
cost=pd.read_csv(here.parent/'costs.csv')
confidence=(1+assign.eeg.abs())/2
assert len(assign)==61 and confidence.between(.5,1).all() and assign.index.is_unique
gate=confidence.ge(.75)
hit=assign.hard.eq(1)
result={'edited_pairs':int(gate.sum()),'correct_edited':int((gate&hit).sum()),
        'correct_skipped':int((~gate&hit).sum()),'skipped_pairs':int((~gate).sum())}
draw=np.random.default_rng(291544).integers(61,size=(10000,61))
def avg(values):
    x=np.asarray(values)
    return np.r_[x.mean(),x[draw].mean(1)]
rate=avg(gate)
for sample,group in cost.groupby('sample'):
    assert len(group)==122 and group.object.is_unique
    for cat,g in group.groupby('category'):
        assert set(g.object)==set(assign.loc[cat,['first','second']])
    enabled=group.category.map(gate)
    assert enabled.notna().all()
    group=group.assign(policy=np.where(enabled,group.eeg,group.unchanged),
                       schedule=np.where(enabled,group.timing_sign_eeg_size,group.unchanged))
    pair=group.groupby('category').mean(numeric_only=True).loc[assign.index]
    old,edit,policy=map(avg,[pair.unchanged,pair.eeg,pair.policy])
    delta=group.unchanged-group.policy
    out={'improved_objects':int((delta>1e-12).sum()),'worsened_objects':int((delta< -1e-12).sum()),
         'tied_objects':int((delta.abs()<=1e-12).sum())}
    for k,ref in [('always',edit),('unchanged',old),('random',rate*edit+(1-rate)*old),('schedule',avg(pair.schedule))]:
        gains=100*(1-policy/ref)
        out[k]=[gains[0],*np.quantile(gains[1:],[.005,.995])]
    result[sample]=out
(here/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
