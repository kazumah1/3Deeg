import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

here = Path(__file__).resolve().parent
gallery = here.parents[1]
assert hashlib.sha256((here/'PROTOCOL.md').read_bytes()).hexdigest() == (here/'lock.sha256').read_text().split()[0]
sys.path.insert(0, str(gallery))
from run import main

main(output_dir=here, panel='original')
original = pd.read_csv(here/'costs.csv')
second = pd.read_csv(gallery/'costs.csv')
assert set(original.object).isdisjoint(second.object)
assert original.object.nunique() == second.object.nunique() == 122
draw = np.random.default_rng(291600).integers(61, size=(10000,61))
report = {}
for sample in ('primary','second'):
    panels = [f[f['sample']==sample].groupby('category').mean(numeric_only=True) for f in (original,second)]
    first, last = panels
    assert len(first)==61 and first.index.equals(last.index)
    for control in ('unchanged','reversed'):
        a,b = [p[control]-p.eeg for p in panels]
        def corr(x,y):
            rx,ry = [rankdata(z,axis=-1) for z in (x,y)]
            rx -= rx.mean(axis=-1,keepdims=True)
            ry -= ry.mean(axis=-1,keepdims=True)
            return (rx*ry).sum(axis=-1)/np.sqrt((rx**2).sum(axis=-1)*(ry**2).sum(axis=-1))
        lo,hi = np.quantile(corr(a.to_numpy()[draw],b.to_numpy()[draw]),[.005,.995])
        report[f'{sample}_{control}'] = [corr(a,b),lo,hi]
        if sample=='primary' and control=='unchanged':
            leaders = a.nlargest(3).index
            report['original_leaders_second_gain_pct'] = (100*b.loc[leaders]/last.loc[leaders,control]).to_dict()
            report['common_leaders'] = sorted(set(leaders)&set(b.nlargest(3).index))
(here/'results.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
