from pathlib import Path
import csv, hashlib, json
from collections import defaultdict
here = Path(__file__).resolve().parent
source = here.parents[1] / 'runs/two-box-resplit'
flags = json.loads((source/'lock.json').read_text())['flags']
excluded = {f[k] for f in flags for k in ('a','b')}
groups = defaultdict(list)
for row in csv.DictReader((source/'split.csv').open()):
    if row['role'] == 'excluded':
        groups[row['category']].append(row['object'])
lock = {}
for category, objects in groups.items():
    safe = sorted(set(objects)-excluded, key=lambda x:hashlib.sha256(('held-gallery-v1/'+x).encode()).digest())
    n = 4 if len(safe)>=6 else 2 if len(safe)>=4 else 0
    lock[category] = dict(pairs=[safe[i:i+2] for i in range(0,n,2)], support=safe[n:], flagged=sorted(set(objects)&excluded))
(here/'split.json').write_text(json.dumps(lock,indent=2)+'\n')
