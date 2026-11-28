"""Replay the previous panel and apply its movie readout to omitted categories."""
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
root = here.parents[1]
runs = root/'runs'
for line in (here/'lock.sha256').read_text().splitlines():
    checksum, filename = line.split()
    assert hashlib.sha256((here/filename).read_bytes()).hexdigest() == checksum
groups = json.loads((here/'split.json').read_text())
split = pd.read_csv(runs/'two-box-resplit/split.csv').set_index('object')
video = np.load(root/'data/neuro-3d/packed/clip_video.npy')
def movies(names):
    return video[split.loc[list(names),'index']]
train = split.query("role=='train'").index
cal = np.load(runs/'eeg-viewer-dependence/contributions.npz')
codes = np.load(runs/'held-category-gallery/codes.npz')
keys = codes['keys'].tolist()
mass = cal['mass'].sum()
val = cal['validation'].sum(0)/mass
eeg = cal['train_mean'] + cal['train_sd']*(codes['codes'].sum(0)/mass-val.mean(0))/(val-val.mean(0)).std()
roster = pd.read_csv(runs/'repeat-gallery/source-hashes.csv.gz')
smooth = runpy.run_path(str(runs/'schedule-control/run.py'))['smooth']
estimates = []
for viewer in cal['viewers']:
    rows = roster[roster.viewer==viewer].sort_values('row')
    mask = rows.object.isin(train).to_numpy()
    response = np.zeros((len(rows),video.shape[1]))
    response[mask] = movies(rows.object[mask])
    fitted,_ = smooth(response, mask)
    positions = np.array([np.flatnonzero(rows.object==k)[:2] for k in keys])
    estimates.append(fitted[positions].mean(1))
mu = movies(train).mean(0)
base = runs/'diffusion-replication'
scale = json.loads((base/'inputs.json').read_text())['timing_validation_scale']
timing = mu + scale*(np.mean(estimates,axis=0)-mu)
old = np.load(base/'query.npz')
n = len(old['ids'])
assert keys[:n]==old['ids'].tolist()
np.testing.assert_allclose(eeg[:n],old['eeg'],rtol=0,atol=2e-5)
np.testing.assert_allclose(timing[:n],old['timing'],rtol=0,atol=2e-5)

def evaluate(pair, support):
    center = movies(support).astype(float).mean(0)
    gallery = movies(pair)-center
    for i, name in enumerate(pair):
        idx = keys.index(name)
        row = dict(category=split.loc[name,'category'],object=name)
        for method, query in [('eeg',eeg[idx]),('timing',timing[idx])]:
            scores = gallery@(query-center)
            selected = scores==scores.max()
            row[method] = selected[i]/selected.sum()
        yield row

replay = []
for cat, frame in split.query("role=='new'").groupby('category'):
    replay.extend(evaluate(frame.index, split.query("category==@cat and role=='train'").index))
assert sum(row['eeg'] for row in replay)==75
rows = [row for group in groups.values() for pair in group['pairs'] for row in evaluate(pair,group['support'])]
df = pd.DataFrame(rows)
df.to_csv(here/'objects.csv',index=False)
cats = df.groupby('category')[['eeg','timing']].mean()
cats['difference'] = cats.eeg-cats.timing
rng = np.random.default_rng(41277)
draws = cats.to_numpy()[rng.integers(len(cats),size=(10000,len(cats)))].mean(1)
result = dict(replay_correct=75, replay_total=len(replay),categories=len(cats),objects=len(df),
              correct=df[['eeg','timing']].sum().to_dict(), category_means=cats.mean().to_dict(),
              intervals=dict(zip(cats.columns,np.percentile(draws,[.5,99.5],axis=0).T.tolist())))
(here/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
