"""Generate planned trial positions for a new six-round acquisition."""
import argparse
import csv
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

def planned_trials(roster, participants, seed):
    objects = sorted(roster['objects'], key=lambda row: row['object'])
    ids = [row['object'] for row in objects]
    groups = defaultdict(list)
    support = []
    categories = {}
    if not ids or len(set(ids)) != len(ids) or any(not key for key in ids):
        raise ValueError('Expected distinct nonempty object IDs.')
    for row in objects:
        name = row['object']
        categories[name] = row['category']
        if row['role'] == 'evaluation' and row.get('pair') is not None:
            groups[row['category'], row['pair']].append(name)
        elif row['role'] == 'support':
            support.append(name)
        else:
            raise ValueError('Invalid role or missing evaluation pair.')
    if not groups or any(len(pair) != 2 for pair in groups.values()):
        raise ValueError('Each evaluation pair must have two objects.')
    if not participants or len(set(participants)) != len(participants) or not all(participants):
        raise ValueError('Expected distinct nonempty participant IDs.')
    swaps = {a:b for pair in groups.values() for a,b in [pair,pair[::-1]]}
    for viewer in sorted(participants):
        material = json.dumps([seed,viewer], ensure_ascii=False).encode()
        rng = random.Random(int.from_bytes(hashlib.sha256(material).digest(),'big'))
        rounds = [rng.sample(ids,len(ids)) for _ in range(3)]
        for first in rounds[:]:
            fillers = iter(rng.sample(support,len(support)))
            rounds.append([swaps[obj] if obj in swaps else next(fillers) for obj in first])
        for block,order in enumerate(rounds,1):
            for pos,obj in enumerate(order,1):
                yield dict(participant=viewer, trial=f'r{block}-p{pos}', round=block, position=pos,
                           category=categories[obj],object=obj)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roster',type=Path)
    parser.add_argument('--participants',nargs='+',required=True)
    parser.add_argument('--seed',type=int,required=True)
    args=parser.parse_args()
    writer=csv.DictWriter(sys.stdout,fieldnames=['participant','trial','round','position','category','object'])
    writer.writeheader()
    writer.writerows(planned_trials(json.loads(args.roster.read_text()),args.participants,args.seed))
