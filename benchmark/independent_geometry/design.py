"""Plan an object-disjoint external pilot and calculate exact paired-test sensitivity."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binom
from coverage import coverage

def roster(manifest):
    audit=coverage(manifest)
    if audit['shared_mesh_bytes']:
        raise ValueError('Resolve shared mesh bytes before assigning objects to this pilot.')
    counts=audit['objects_per_category']
    if len(counts)!=6 or set(counts.values())!={13}:
        raise ValueError('This design describes the six-by-thirteen roster. Report actual coverage before adapting it.')
    groups=defaultdict(set)
    with manifest.open() as src:
        for row in csv.DictReader(src):
            groups[row['category']].add(row['object'])
    rows=[]
    for cat,objects in sorted(groups.items()):
        def key(oid):
            return hashlib.sha256(json.dumps(['geometry-pilot-v1',cat,oid],ensure_ascii=False).encode()).digest()
        for i,oid in enumerate(sorted(objects,key=key)):
            rows.append(dict(category=cat,object=oid,role='support' if i<5 else 'evaluation',
                             pair=None if i<5 else (i-5)//2+1))
    return dict(manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),coverage=audit,objects=rows)

def critical(d):
    # Smallest integer k on the favorable side with two-sided exact p <= .01.
    d=np.asarray(d)
    k=binom.isf(.005,d,.5).astype(int)+1
    assert np.all(2*binom.sf(k-1,d,.5)<=.01+1e-12)
    assert np.all((k==0)|(2*binom.sf(k-2,d,.5)>.01-1e-12))
    return k

def sensitivity(n,q,w):
    d=np.arange(n+1)
    return float(binom.pmf(d,n,q)@binom.sf(critical(d)-1,d,w))

def report():
    ns=[12,18,24,36]
    scenarios=[]
    for q in [.36,.50]:
        for w in [.65,.75,.9,1.]:
            scenarios.append(dict(disagreement=q,conditional_eeg_win=w,
                                  power={n:sensitivity(n,q,w) for n in ns}))
    return dict(alpha_two_sided=.01,minimum_wins={d:int(critical(d)) if critical(d)<=d else None for d in range(25)},
                planning_scenarios=scenarios)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path)
    args=p.parse_args()
    print(json.dumps(roster(args.manifest) if args.manifest else report(),indent=2))
