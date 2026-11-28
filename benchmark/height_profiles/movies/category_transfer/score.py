from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

here = Path(__file__).resolve().parent
rows = pd.read_csv(here.parent/'costs.csv')
assert not rows.duplicated(['object','sample']).any()
assert set(rows.panel)=={'original','new'} and set(rows['sample'])=={'primary','second'}
assert rows.groupby('object')['sample'].nunique().eq(2).all()
assert rows.groupby(['panel','category','sample']).size().eq(2).all()
assert not set(rows.query("panel=='original'").object) & set(rows.query("panel=='new'").object)
costs = rows.groupby(['panel','sample','category'])[['unchanged','local']].mean()
orig = costs.loc['original','primary']
gain = 1-orig.local/orig.unchanged
enabled = gain>0
assert len(orig)==61
draw = np.random.default_rng(291540).integers(61,size=(10000,61))
def means(values):
    x = np.asarray(values)
    return np.r_[x.mean(), x[draw].mean(1)]
def contrast(actual,ref):
    v = 100*(1-means(actual)/means(ref))
    return [v[0],*np.quantile(v[1:],[.005,.995])]
report = {'enabled':int(enabled.sum())}
for sample in ['primary','second']:
    target = costs.loc['new',sample]
    assert orig.index.equals(target.index)
    benefit = 1-target.local/target.unchanged
    gated = np.where(enabled,target.local,target.unchanged)
    report[sample] = dict(vs_always=contrast(gated,target.local),vs_never=contrast(gated,target.unchanged),
                          spearman=float(spearmanr(gain,benefit).statistic),
                          sign_agreement=int((enabled==(benefit>0)).sum()),
                          always_predict_benefit=int((benefit>0).sum()))
    if sample=='primary':
        pd.DataFrame(dict(original_gain=gain,new_gain=benefit,edit=enabled)).to_csv(here/'categories.csv')
(here/'results.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
