from pathlib import Path
import json
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
held = here.parents[3] / 'held_category_gallery'
choices = pd.read_csv(held/'objects.csv')
radial = pd.read_csv(here.parent/'costs.csv')
local = pd.read_csv(held/'surface/costs.csv')
keys = ['category','object','sample']
assert len(choices)==42 and choices.object.is_unique
assert choices[['eeg','timing']].isin([0,1]).all().all()
assert choices.eeg.sum()==23 and choices.timing.sum()==21
rows = radial.merge(choices,on=['category','object'],validate='many_to_one')
rows = rows.merge(local[keys+['unchanged','eeg']].rename(columns={'unchanged':'local_base','eeg':'local_eeg'}),on=keys,validate='one_to_one')
assert len(rows)==84 and rows.groupby('object')['sample'].nunique().eq(2).all()
np.testing.assert_allclose(rows.unchanged,rows.local_base,rtol=0,atol=1e-8)
rows['matched'] = np.where(rows.eeg==1,rows.silhouette,rows.swap)
rows['reverse'] = np.where(rows.eeg==1,rows.swap,rows.silhouette)
rows['schedule'] = np.where(rows.timing==1,rows.silhouette,rows.swap)
rows['uniform'] = (rows.silhouette+rows.swap)/2
np.testing.assert_allclose((rows.matched+rows.reverse)/2,rows.uniform)
draw = np.random.default_rng(291562).integers(11,size=(10000,11))
out = {}
for sample,g in rows.groupby('sample'):
    m = g.groupby('category').mean(numeric_only=True)
    assert len(m)==11 and len(g)==42
    def means(key):
        data=m[key].to_numpy()
        return np.r_[data.mean(),data[draw].mean(1)]
    out[sample]={}
    for key in ['unchanged','reverse','schedule','uniform','local_eeg']:
        gain=100*(1-means('matched')/means(key))
        out[sample][key]=[gain[0],*np.quantile(gain[1:],[.005,.995])]
(here/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
