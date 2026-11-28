"""Replay complete one-to-one assignments using only the bundled loss ledger."""
import csv
from itertools import permutations
import json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
with (here/"costs.csv").open() as stream:
    rows = list(csv.DictReader(stream))
out = {}
for sample in ["primary","second"]:
    tables = {"all": [], "within_panel": []}
    for cat in sorted({r["category"] for r in rows}):
        group = [r for r in rows if r["sample"]==sample and r["category"]==cat]
        ids = sorted({r["target"] for r in group})
        ix = np.arange(4)
        assert len(ids)==4 and len(group)==16
        cells = {(r["target"],r["donor"]): float(r["loss"]) for r in group}
        costs = np.array([[cells[i,j] for j in ids] for i in ids])
        panels = {r["target"]:r["panel"] for r in group}
        for mode,table in tables.items():
            options = [p for p in permutations(ix) if mode=="all" or all(panels[ids[i]]==panels[ids[j]] for i,j in enumerate(p))]
            assert len(options)==(24 if mode=="all" else 4) and list(options[0])==list(ix)
            table.append([costs[ix,p].mean() for p in options])
    for mode,table in tables.items():
        scores = np.asarray(table)
        identity = scores[:,0].mean()
        rng = np.random.default_rng(291570)
        hits = 0
        for batch in range(100):
            choices = rng.integers(scores.shape[1],size=(1000,len(scores)))
            hits += int((scores[np.arange(len(scores)),choices].mean(1)<=identity).sum())
        out[sample+"_"+mode] = dict(gain=100*(1-identity/scores.mean()),draws_as_good=hits,
            tail=(1+hits)/100001, best_in_categories=int((scores[:,0]==scores.min(1)).sum()),categories=len(scores))
print(json.dumps(out,indent=2))
