"""Generate a calibrated-in-pixels depth-cue manipulation and score image correspondence."""
import hashlib
import json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
height, width, margin = 48, 96, 4
shifts = np.arange(-3,4)
profile = np.rint(3*np.sin(np.linspace(0,np.pi,height))**2).astype(int)


def make_views(seed):
    rng = np.random.default_rng(seed)
    field = rng.integers(0,2,size=(height,width+2*margin),dtype=np.uint8)
    column = np.arange(width) + margin
    left = field[:,column]
    right = [field[np.arange(height)[:,None],column-d[:,None]] for d in (profile,-profile)]
    # Midgray frame defines the same aperture in every image.
    return [np.pad(view*255,2,constant_values=127) for view in (left,*right)]


def recover(left,right):
    l,r = left[2:-2,2:-2],right[2:-2,2:-2]
    col = np.arange(margin,width-margin)
    matches = np.stack([(l[:,col]==r[:,col+s]).mean(1) for s in shifts])
    return shifts[matches.argmax(0)]


if __name__=="__main__":
    assert hashlib.sha256((here/"PROTOCOL.md").read_bytes()).hexdigest()==(here/"lock.sha256").read_text().split()[0]
    views = [make_views(291576+i) for i in range(64)]
    exact, shuffled, sham = [],[],[]
    for i,(left,positive,negative) in enumerate(views):
        assert np.array_equal(left,make_views(291576+i)[0])
        for j,(right,truth) in enumerate([(positive,profile),(negative,-profile)],start=1):
            np.testing.assert_array_equal(left!=127,right!=127)
            exact.extend(recover(left,right)==truth)
            shuffled.extend(recover(left,views[(i+1)%len(views)][j])==truth)
        sham.extend(recover(left,left)==0)
    results=dict(seeds=len(views),paired_rows=len(exact),matched_exact=float(np.mean(exact)),
                 unrelated_exact=float(np.mean(shuffled)),zero_disparity_exact=float(np.mean(sham)))
    assert results["matched_exact"]>=.99 and results["unrelated_exact"]<.4 and results["zero_disparity_exact"]==1
    (here/"results.json").write_text(json.dumps(results,indent=2)+"\n")
    print(results)
