"""Compare expected hard-choice costs at ten observations per target."""
from itertools import combinations
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
root = here.parents[3]
assert hashlib.sha256((here/'PROTOCOL.md').read_bytes()).hexdigest() == (here/'lock.sha256').read_text().split()[0]
gallery = root/'benchmark/height_profiles/movies/gallery'
pairs = pd.read_csv(gallery/'assignments.csv').sort_values('category')
categories = pairs.category.tolist()
with np.load(root/'runs/eeg-viewer-dependence/contributions.npz') as f:
    keys = f['keys'].tolist()
    people = f['viewers'].tolist()
    contributions = f['query'].astype(float)
with np.load(root/'runs/diffusion-replication/query.npz') as f:
    assert keys == f['ids'].tolist()
    movie = f['movie'].astype(float)
a,b = [[keys.index(x) for x in pairs[col]] for col in ['first','second']]
evidence = np.einsum('vij,ij->vi',contributions[:,a]-contributions[:,b],movie[a]-movie[b])
subsets = list(combinations(range(10),5))
margin = np.stack([evidence[list(ix)].sum(0) for ix in subsets])
assert margin.shape == (252,61) and (margin != 0).all()
hit = margin > 0
old = pd.read_csv(gallery/'viewers/subsets.csv').set_index('viewers').loc[[','.join(str(people[i]) for i in ix) for ix in subsets]]
np.testing.assert_allclose(hit.mean(1)*100,old.accuracy)
five = hit.mean(0)
ten = pd.read_csv(here.parent/'repeat_choices/categories.csv').set_index('category').loc[categories,'uniform_eeg'].to_numpy()
assert np.all((ten >= 0) & (ten <= 1))
optical = pd.read_csv(gallery.parent/'costs.csv').query("panel=='new'")
draw = np.random.default_rng(291537).integers(61,size=(10000,61))
def avg(x):
    return np.r_[x.mean(), x[draw].mean(1)]
def summary(x):
    return [x[0],*np.quantile(x[1:],[.005,.995])]
result = {'accuracy_percent_five':100*five.mean(),'accuracy_percent_ten':100*ten.mean(),
          'accuracy_difference_pp':summary(100*avg(ten-five))}
for sample,g in optical.groupby('sample'):
    assert g.groupby('category').size().eq(2).all()
    costs = g.groupby('category').mean(numeric_only=True).loc[categories]
    correct, wrong = costs.local.to_numpy(), costs.swapped.to_numpy()
    if sample == 'primary':
        np.testing.assert_allclose(100*(1-np.where(hit,correct,wrong).mean(1)/costs.unchanged.mean()),old.gain,atol=1e-10)
    loss5,loss10 = [avg(h*correct+(1-h)*wrong) for h in (five,ten)]
    result[sample] = {'gain_ten_vs_five':summary(100*(1-loss10/loss5)),
                      'gain_vs_unchanged_five':100*(1-loss5[0]/costs.unchanged.mean()),
                      'gain_vs_unchanged_ten':100*(1-loss10[0]/costs.unchanged.mean())}
(here/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
