"""Select complete, position-balanced sibling crossovers from observed logs."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

def retained(roster, participants, rows):
    pairs = defaultdict(list)
    identities = {}
    for r in roster['objects']:
        obj = r['object']
        if not obj or obj in identities or r['role'] not in ('support','evaluation'):
            raise ValueError('Invalid roster entry')
        identities[obj] = r['category']
        if r['role'] == 'evaluation':
            if r['pair'] is None:
                raise ValueError('Missing pair')
            pairs[r['category'],r['pair']].append(obj)
    if not pairs or any(len(v)!=2 for v in pairs.values()):
        raise ValueError('Expected two siblings per pair')
    if not participants or len(set(participants)) != len(participants) or not all(participants):
        raise ValueError('Invalid participant roster')
    records = defaultdict(list)
    slots, trials = set(), set()
    for r in rows:
        viewer,obj,trial = (r[k] for k in ('participant','object','trial'))
        block,pos = int(r['round']),int(r['position'])
        if viewer not in participants or obj not in identities or identities[obj]!=r['category'] or not trial:
            raise ValueError('Unknown viewer, object, category or missing trial')
        if not 1<=block<=6 or pos<1 or r['kept'] not in ('0','1'):
            raise ValueError('Invalid round, position or kept flag')
        if (viewer,trial) in trials or (viewer,block,pos) in slots:
            raise ValueError('Repeated trial or slot')
        trials.add((viewer,trial))
        slots.add((viewer,block,pos))
        records[viewer,block,obj].append((pos,trial,r['kept']=='1'))
    cells = []
    for viewer in participants:
        for (category,pair),siblings in sorted(pairs.items()):
            reasons = Counter()
            selected = []
            for block in (1,2,3):
                four = [records[viewer,b,s] for b in (block,block+3) for s in sorted(siblings)]
                if any(len(x)!=1 for x in four):
                    reasons['missing_or_repeated']+=1
                    continue
                a,b,c,d = (x[0] for x in four)
                if a[0]!=d[0] or b[0]!=c[0]:
                    reasons['positions_not_exchanged']+=1
                elif not all(x[2] for x in (a,b,c,d)):
                    reasons['rejected_epoch']+=1
                else:
                    selected.extend(x[1] for x in (a,b,c,d))
            cells.append(dict(participant=viewer,category=category,pair=pair,complete=len(selected)//4,
                              trials=selected,exclusions=dict(reasons)))
    return cells

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('roster',type=Path)
    p.add_argument('observed',type=Path)
    p.add_argument('--participants',required=True,nargs='+')
    args=p.parse_args()
    with args.observed.open() as stream:
        print(json.dumps(retained(json.loads(args.roster.read_text()),args.participants,csv.DictReader(stream)),indent=2))
