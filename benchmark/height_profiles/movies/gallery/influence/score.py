from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
assert hashlib.sha256((here/'PROTOCOL.md').read_bytes()).hexdigest() == (here/'lock.sha256').read_text().split()[0]
archive = json.loads((here.parent/'checked-results.json').read_text())
costs = pd.read_csv(here.parent/'costs.csv')
assert len(costs) == 244 and not costs.duplicated(['object', 'sample']).any()
assert (costs.groupby(['category','sample']).size() == 2).all()
means = costs.groupby(['sample','category'])[['unchanged','eeg','reversed']].mean()
primary = means.loc['primary']
assert len(primary) == 61
report = {}
for sample, frame in means.groupby(level='sample'):
    frame = frame.droplevel('sample')
    assert frame.index.equals(primary.index)
    report[sample] = {'both': int(((frame.eeg < frame.unchanged) & (frame.eeg < frame.reversed)).sum())}
    for control in ['unchanged','reversed']:
        diff = frame[control] - frame.eeg
        gain = 100 * diff.sum() / frame[control].sum()
        np.testing.assert_allclose(gain, archive[sample][control][0])
        worst = (primary[control] - primary.eeg).nlargest(3).index
        keep = ~frame.index.isin(worst)
        leave_one = 100*(diff.sum()-diff)/(frame[control].sum()-frame[control])
        report[sample][control] = dict(gain=gain, wins=int((diff>0).sum()), median=100*(diff/frame[control]).median(),
            leave_one=[leave_one.min(), leave_one.max()], largest=list(worst),
            share=100*diff.loc[worst].sum()/diff.sum(), after_three=100*diff[keep].sum()/frame.loc[keep,control].sum())
(here/'results.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report['primary'],indent=2))
print('second', [report['second'][key]['after_three'] for key in ['unchanged','reversed']])
