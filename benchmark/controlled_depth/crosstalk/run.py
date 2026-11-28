from pathlib import Path
import hashlib
import json
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from check import make_views, profile, width, margin

assert hashlib.sha256((here/"PROTOCOL.md").read_bytes()).hexdigest() == (here/"lock.sha256").read_text().split()[0]
columns = np.arange(margin,width-margin)
row = np.arange(len(profile))[:,None]


def predict(observed, fraction, eye_direction):
    dominant = (observed>=128)*255.
    own = dominant[:,columns]
    errors = []
    for sign in [1,-1]:
        other = dominant[row,columns-eye_direction*sign*profile[:,None]]
        predicted = np.rint((1-fraction)*own+fraction*other)
        errors.append(np.mean((observed[:,columns]-predicted)**2))
    return np.sign(errors[1]-errors[0])


rng = np.random.default_rng(291704)
views = [make_views(seed) for seed in range(291640,291704)]
results = []
for fraction in [0,.001,.005,.01,.05]:
    for sd in [0,2,8]:
        hits = {"left":[],"right":[]}
        for frames in views:
            left,positive,negative = [im[2:-2,2:-2].astype(float) for im in frames]
            for sign,right in [(1,positive),(-1,negative)]:
                for eye,own,other,direction in [("left",left,right,1),("right",right,left,-1)]:
                    noise = rng.normal(0,sd,own.shape)
                    observed = np.rint(np.clip((1-fraction)*own+fraction*other+noise,0,255))
                    decision = predict(observed,fraction,direction)
                    hits[eye].append((1+sign*decision)/2)
        results.append(dict(leak=fraction,noise_sd=sd,
                            **{eye:float(np.mean(scores)) for eye,scores in hits.items()}))
assert results[0]["left"]==results[0]["right"]==.5
(here/"results.json").write_text(json.dumps(results,indent=2)+"\n")
print([(r["leak"],r["noise_sd"],r["left"],r["right"]) for r in results])
