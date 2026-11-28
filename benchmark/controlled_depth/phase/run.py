from pathlib import Path
import hashlib
import json
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from check import profile, width, height
assert hashlib.sha256((here/"PROTOCOL.md").read_bytes()).hexdigest()==(here/"lock.sha256").read_text().split()[0]
omega = 2*np.pi/16
# Six repeated carrier cycles give identical per-cycle template errors.
x = omega*np.arange(16)
phase_shift = omega*profile[:,None]
offsets = np.linspace(-.012,.012,13)[:,None,None]


def mixture(phase,delta,leak,digital):
    own = 127.5+96*np.cos(phase+x)
    ghost = 127.5+96*np.cos(phase+x+delta)
    if digital:
        own,ghost = np.rint(own),np.rint(ghost)
    mixed = (1-leak)*own+leak*ghost
    return np.rint(mixed) if digital else mixed


def rotation(delta,leak):
    return np.angle(1-leak+leak*np.exp(1j*delta))


def infer(observed,leak,eye):
    phase = np.angle(((observed-127.5)*np.exp(-1j*x)).mean(1))[:,None]
    costs = []
    for sign in [1,-1]:
        delta = eye*sign*phase_shift
        fit = phase-rotation(delta,leak)
        candidates = mixture(fit+offsets,delta,leak,True)
        costs.append(((candidates-observed)**2).sum(2).min(0).sum())
    return np.sign(costs[1]-costs[0])


results = {}
for leak in [0,.005,.01,.05]:
    worst, mismatches, pixels = 0.,0,0
    hits = {1:[],-1:[]}
    stereo = []
    for seed in range(291705,291769):
        phi = np.random.default_rng(seed).uniform(-np.pi,np.pi,(height,1))
        for sign in [1,-1]:
            left = mixture(phi,-sign*phase_shift,leak,True)
            right_phase = phi-sign*phase_shift
            right = mixture(right_phase,sign*phase_shift,leak,True)
            # Bound the shift search inside one half-cycle to avoid periodic aliases.
            l,r = np.tile(left,(1,width//16)),np.tile(right,(1,width//16))
            cols = np.arange(4,width-4)
            errors = np.stack([((l[:,cols]-r[:,cols+s])**2).mean(1) for s in range(-3,4)])
            stereo.extend((errors.argmin(0)-3)==sign*profile)
            for eye,phase,observed in [(-1,phi,left),(1,right_phase,right)]:
                delta = eye*sign*phase_shift
                opposite = phase+2*rotation(delta,leak)
                difference = mixture(phase,delta,leak,False)-mixture(opposite,-delta,leak,False)
                worst = max(worst,float(abs(difference).max()))
                mismatches += int((observed!=mixture(opposite,-delta,leak,True)).sum())
                pixels += observed.size
                hits[eye].append((1+sign*infer(observed,leak,eye))/2)
    assert worst<1e-9
    results[str(leak)] = dict(analog_max_residual=worst,digital_mismatch=mismatches/pixels,
                              left_accuracy=np.mean(hits[-1]),right_accuracy=np.mean(hits[1]),stereo_rows=np.mean(stereo))
assert results["0"]["stereo_rows"]>=.99
(here/"results.json").write_text(json.dumps(results,indent=2)+"\n")
print(results)
