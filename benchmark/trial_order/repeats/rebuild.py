"""Recover each occurrence using the archived stream weights and ridge penalties."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
P=ROOT/'data/neuro-3d/packed'
RUN=ROOT/'runs/repeat-readout'
split=pd.read_csv(ROOT/'runs/two-box-resplit/split.csv')
roster=pd.read_csv(ROOT/'runs/repeat-gallery/source-hashes.csv.gz')
streams=pd.read_csv(HERE/'streams.csv').set_index(['viewer','stream'])
video=np.load(P/'clip_video.npy').astype('float32')
with np.load(ROOT/'runs/eeg-viewer-dependence/contributions.npz') as z:
    viewers,keys=z['viewers'],z['keys']
    expected=z['query']; val_expected=z['validation']
    va=z['validation_keys'];mass=z['mass']
    train_mean=z['train_mean'];train_sd=z['train_sd']
names=split.object.tolist()
assert names==json.loads((P/'objects.json').read_text())['objects']
def bins(x,n):
    return x[:,:,:x.shape[-1]//n*n].reshape(len(x),x.shape[1],n,-1).mean(-1).reshape(len(x),-1).astype('float32')
parser = argparse.ArgumentParser()
mode = parser.add_mutually_exclusive_group()
mode.add_argument('--held-category-split', type=Path)
mode.add_argument('--four-original', action='store_true')
args = parser.parse_args()
extra = []
if args.held_category_split:
    groups = json.loads(args.held_category_split.read_text())
    extra = [name for group in groups.values() for pair in group['pairs'] for name in pair]
    assert set(extra) <= set(split.query("role=='excluded'").object)
all_keys = list(keys) + extra
if args.four_original:
    with np.load(ROOT/'runs/diffusion-replication/query.npz') as query:
        np.testing.assert_array_equal(query['ids'],keys)
        original_indices=np.flatnonzero(query['panels']=='original')
    all_keys=keys[original_indices].tolist()
out=[];errors=[]
for j,v in enumerate(viewers):
    with np.load(P/f'sub{v:02d}_eeg.npz') as z:
        labels=z['label']; stat=z['stat']; dyn=z['dyn']
    ref=roster[roster.viewer==v].sort_values('row')
    np.testing.assert_array_equal(labels,ref.object)
    fit=np.isin(labels,split.query("role=='train'").object)
    y=video[[names.index(n) for n in labels[fit]]]
    rows=np.array([np.flatnonzero(labels==k)[:4 if args.four_original else 2] for k in all_keys])
    valid=np.array([np.flatnonzero(labels==k) for k in va])
    sums=0.;vsum=0.
    for key in ['stat','dynwin','full']:
        if key=='stat': x=bins(stat[:,:,75:125],5)
        elif key=='dynwin': x=bins(dyn[:,:,25:125],5)
        else: x=np.concatenate([bins(dyn,20),bins(stat,10)],axis=1)
        tr=x[fit]; x=(x-tr.mean(0))/(tr.std(0)+1e-6)
        tr=x[fit]; mu=tr.mean(0); ym=y.mean(0)
        u,s,vt=np.linalg.svd(tr-mu,full_matrices=False)
        cfg=streams.loc[(v,key)]
        w=vt.T@((s/(s*s+cfg.alpha))[:,None]*(u.T@(y-ym)))
        val=(x[valid].mean(1)-mu)@w+ym
        vc=val.mean(0);sd=(val-vc).std()
        sums+=cfg.weight*((((x[rows]-mu)@w+ym)-vc)/sd)
        vsum+=cfg.weight*(val-vc)/sd
    recovery = sums[:,:2].mean(1)-expected[j,original_indices] if args.four_original else sums[:len(keys)].mean(1)-expected[j]
    err=max(abs(recovery).max(),abs(vsum-val_expected[j]).max())
    assert err<1e-4,(v,err)
    out.append(sums);errors.append(float(err))
    print(v,err,flush=True)
if args.four_original:
    np.savez(RUN/'four-original.npz', codes=np.stack(out), viewers=viewers, keys=all_keys, errors=errors)
elif extra:
    dest = ROOT/'runs/held-category-gallery'
    dest.mkdir(exist_ok=True)
    np.savez(dest/'codes.npz', codes=np.stack(out).mean(2), keys=np.array(all_keys), errors=errors)
else:
    np.savez(RUN/'occurrences.npz',codes=np.stack(out),viewers=viewers,keys=keys,errors=errors)
