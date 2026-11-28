from pathlib import Path
import json
import runpy
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
root = here.parents[2]
gallery = root/'benchmark/height_profiles/movies/gallery'
pairs = pd.read_csv(gallery/'assignments.csv').sort_values('category')
groups = json.loads((here.parent/'group-results.json').read_text())['viewers']
split = pd.read_csv(root/'runs/two-box-resplit/split.csv').set_index('object')
movie = np.load(root/'data/neuro-3d/packed/clip_video.npy')
roster = pd.read_csv(root/'runs/repeat-gallery/source-hashes.csv.gz')
with np.load(root/'runs/eeg-viewer-dependence/contributions.npz') as z:
    ids = z['keys'].tolist()
    people = z['viewers']
    codes = z['query'].astype(float)
with np.load(root/'runs/diffusion-replication/query.npz') as z:
    assert ids == z['ids'].tolist()
    movies = z['movie'].astype(float)
a,b = [[ids.index(obj) for obj in pairs[c]] for c in ['first','second']]
visual = movies[a]-movies[b]
neural = np.einsum('vij,ij->vi',codes[:,a]-codes[:,b],visual)
smooth = runpy.run_path(str(root/'runs/schedule-control/run.py'))['smooth']
timing = []
for v in people:
    rows = roster[roster.viewer==v].sort_values('row')
    assert np.array_equal(rows.row,np.arange(1728))
    objects = split.loc[rows.object]
    fit = objects.role.eq('train').to_numpy()
    target = np.zeros((len(rows),movie.shape[1]))
    target[fit] = movie[objects['index'].to_numpy()[fit]]
    prediction = smooth(target,fit)[0]
    def pooled(obj):
        ix = rows.loc[rows.object==obj,'row'].to_numpy()[:2]
        assert len(ix)==2
        return prediction[ix].mean(0)
    timing.append([(pooled(x)-pooled(y)) @ diff for x,y,diff in zip(pairs.first,pairs.second,visual)])
timing = np.asarray(timing)
np.testing.assert_array_equal(np.sign(neural.sum(0)),pairs.hard)
np.testing.assert_array_equal(np.sign(timing.sum(0)),np.sign(pairs.timing_sign_eeg_size))
optical = pd.read_csv(gallery.parent/'costs.csv').query("panel=='new'")
draw = np.random.default_rng(291538).integers(61,size=(10000,61))
def avg(x):
    return np.r_[x.mean(), x[draw].mean(1)]
def summary(x):
    return [x[0],*np.quantile(x[1:],[.005,.995])]
out = {}
hits = {}
for label in ['common','other']:
    keep = np.isin(people,groups[label])
    assert keep.sum()==5
    margins = [x[keep].sum(0) for x in [neural,timing]]
    assert all((x!=0).all() for x in margins)
    hit, clock = [x>0 for x in margins]
    hits[label] = hit
    out[label] = dict(eeg_correct=int(hit.sum()),schedule_correct=int(clock.sum()))
    for sample,g in optical.groupby('sample'):
        assert g.groupby('category').size().eq(2).all()
        costs = g.groupby('category').mean(numeric_only=True).loc[pairs.category]
        eeg, schedule = [avg(np.where(h,costs.local,costs.swapped)) for h in [hit,clock]]
        out[label][sample] = dict(vs_unchanged=summary(100*(1-eeg/avg(costs.unchanged.to_numpy()))),
                                  vs_schedule=summary(100*(1-eeg/schedule)))
out['agree'] = int((hits['common']==hits['other']).sum())
(here/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
