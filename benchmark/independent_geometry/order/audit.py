"""Check both-order coverage using logged presentation rounds and within-round positions."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def audit(roster, trials):
    identities = {}
    pairs = defaultdict(list)
    for row in roster['objects']:
        obj = row['object']
        if not obj or obj in identities or row['role'] not in ('support', 'evaluation'):
            raise ValueError('Invalid roster identity or role')
        identities[obj] = row['category']
        if row['role'] == 'evaluation':
            if row['pair'] is None:
                raise ValueError('Missing evaluation pair')
            pairs[row['category'], row['pair']].append(obj)
    if not pairs or any(len(v) != 2 for v in pairs.values()):
        raise ValueError('Expected two distinct evaluation objects per pair')

    rounds = defaultdict(lambda: defaultdict(list))
    positions = set()
    trials_seen = set()
    for row in trials:
        viewer, trial, block, obj = (row[k].strip() for k in ('participant','trial','round','object'))
        if not all((viewer,trial,block,obj)) or identities.get(obj) != row['category']:
            raise ValueError('Unknown object, category mismatch or empty trial identifier')
        pos = int(row['position'])
        if (viewer,trial) in trials_seen or (viewer,block,pos) in positions:
            raise ValueError('Repeated trial or ambiguous logged position')
        trials_seen.add((viewer,trial))
        positions.add((viewer,block,pos))
        rounds[viewer,block][obj].append(pos)
    if not rounds:
        raise ValueError('No logged rounds')
    viewers = sorted({v for v,_ in rounds})
    cells = []
    for (cat, pair), siblings in sorted(pairs.items()):
        a,b = sorted(siblings)
        for viewer in viewers:
            counts = Counter()
            for (v,_), observations in rounds.items():
                if v != viewer:
                    continue
                x,y = observations.get(a,[]),observations.get(b,[])
                if len(x)>1 or len(y)>1:
                    counts['ambiguous'] += 1
                elif not x or not y:
                    counts['incomplete'] += 1
                else:
                    counts['earlier' if x[0]<y[0] else 'later'] += 1
            cells.append(dict(category=cat,pair=pair,first=a,second=b,participant=viewer,
                              **{k:counts[k] for k in ('earlier','later','incomplete','ambiguous')}))
    return dict(pairs=len(pairs),participants=len(viewers),cells=cells,
                both_orders=sum(min(c['earlier'],c['later'])>=1 for c in cells),
                twice_each=sum(min(c['earlier'],c['later'])>=2 for c in cells))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('roster', type=Path)
    parser.add_argument('log', type=Path)
    args=parser.parse_args()
    with args.log.open() as f:
        print(json.dumps(audit(json.loads(args.roster.read_text()),csv.DictReader(f)),indent=2))
