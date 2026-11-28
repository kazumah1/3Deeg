"""Build the portable, offline walkthrough from the archived per-object scores."""
import csv
import json
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
arms = {'unchanged':'Unchanged shape','reversed':'Exchanged EEG','timing_sign_eeg_size':'Recording order at the same edit size'}
data = {}
with (here/'costs.csv').open() as f:
    for row in csv.DictReader(f):
        objects = data.setdefault(row['sample'], {}).setdefault(row['category'], {})
        assert row['object'] not in objects
        objects[row['object']] = {k:float(row[k]) for k in ['eeg', *arms]}
expected = json.loads((here/'checked-results.json').read_text())
assert set(data)=={'primary','second'} and data['primary'].keys()==data['second'].keys()
for sample, groups in data.items():
    assert len(groups)==61 and all(len(pair)==2 for pair in groups.values())
    assert all(pair.keys()==data['primary'][category].keys() for category,pair in groups.items())
    def pooled(arm):
        return mean(mean(obj[arm] for obj in pair.values()) for pair in groups.values())
    for arm in arms:
        assert abs(100*(1-pooled('eeg')/pooled(arm))-expected[sample][arm][0])<1e-10
template = (here/'walkthrough.template').read_text()
payload = dict(scores=data,arms=arms,intervals=expected)
(here/'walkthrough.html').write_text(template.replace('DATA_PAYLOAD',json.dumps(payload,separators=(',',':')).replace('<','\\u003c')))
