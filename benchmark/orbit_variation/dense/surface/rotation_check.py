"""A shared column permutation should leave the ridge predictions invariant."""
from run import ROOT,HERE,cal,np,json

with np.load(ROOT/'runs/diffusion-replication/fit.npz') as f:
    ids=f['ids'];y=np.log(np.stack([cal.spans(c) for c in f['points']])).reshape(305,8)
with np.load(HERE.parent/'frames.npz') as f:
    np.testing.assert_array_equal(f['ids'],ids)
    frames=f['features'].reshape(305,10,4,6).mean(2)
cats=np.array([k.rsplit('_',1)[0] for k in ids])
groups=np.unique(cats)
error=0.
for fold in range(5):
    held=groups[fold::5]
    train=np.setdiff1d(groups,held)
    pairs=cal.pairs(cats,held)
    baseline=cal.changes(cal.model_predictions(frames.reshape(305,60),y,cats,train),pairs)
    for shift in range(1,10):
        x=np.roll(frames,shift,axis=1).reshape(305,60)
        probe=cal.changes(cal.model_predictions(x,y,cats,train),pairs)
        error=max(error,float(abs(probe-baseline).max()))
assert error<1e-10
(HERE/'rotation-check.json').write_text(json.dumps({'common_shifts':9,'pairs_per_shift':610,'max_width_difference':error},indent=2)+'\n')
print(error)
