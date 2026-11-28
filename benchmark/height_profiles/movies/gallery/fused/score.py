import json
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
gallery = here.parent
benchmark = gallery.parents[2]
assign = pd.read_csv(gallery/'assignments.csv').set_index('category')
fused = pd.read_csv(benchmark/'diffusion_replication/visual-costs.csv').query("arm == 'new'")
raw = fused.merge(assign,on='category',validate='many_to_one')
assert raw.category.nunique()==len(assign)==61 and raw.groupby('category').size().eq(2).all()
assert raw.object.is_unique and (raw['first']!=raw['second']).all()
assert ((raw.object==raw['first']) & (raw.donor==raw['second']) |
        (raw.object==raw['second']) & (raw.donor==raw['first'])).all()
local = pd.read_csv(gallery.parent/'costs.csv').query("panel=='new' and sample=='primary'")
archive = pd.read_csv(gallery/'costs.csv').query("sample=='primary'")
r = raw.merge(local[['category','object','local','swapped']],on=['category','object'],validate='one_to_one')
r = r.merge(archive[['category','object','hard','unchanged']].rename(columns={'hard':'hard_local'}),on=['category','object'],validate='one_to_one')
assert len(r)==122 and (r[['hard','timing_sign_eeg_size']]!=0).all().all()
positive = r.hard>0
np.testing.assert_allclose(r.average,r.unchanged,rtol=0,atol=1e-8)
np.testing.assert_allclose(np.where(positive,r.local,r.swapped),r.hard_local,rtol=0,atol=1e-8)
r['fused_eeg'] = np.where(positive,r.fusion,r.fusion_swap)
r['exchanged'] = np.where(positive,r.fusion_swap,r.fusion)
r['schedule'] = np.where(r.timing_sign_eeg_size>0,r.fusion,r.fusion_swap)
r['uniform'] = (r.fusion+r.fusion_swap)/2
controls = ['exchanged','unchanged','schedule','uniform','hard_local','fusion']
m = r.groupby('category')[['fused_eeg',*controls]].mean()
m.to_csv(here/'category-losses.csv')
ix = np.random.default_rng(291542).integers(61,size=(10000,61))
def avg(col):
    x = m[col].to_numpy()
    return np.r_[x.mean(),x[ix].mean(1)]
out = {}
for ref in controls:
    delta = 100*(1-avg('fused_eeg')/avg(ref))
    out[ref] = [delta[0],*np.quantile(delta[1:],[.005,.995])]
(here/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
