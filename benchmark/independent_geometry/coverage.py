"""Check a local trial-to-asset manifest before reading EEG amplitudes."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

def coverage(manifest):
    root=manifest.resolve().parent
    with manifest.open() as src:
        reader=csv.DictReader(src)
        needed={'participant','trial','category','object','mesh'}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError('Missing trial-to-mesh fields')
        rows=list(reader)
    if not rows:
        raise ValueError('Empty manifest')
    trials=set()
    identities={}
    repetitions=Counter()
    hashes={}
    for r in rows:
        if not all(r[k].strip() for k in needed):
            raise ValueError('Empty identifier or mesh path')
        key=(r['participant'],r['trial'])
        if key in trials:
            raise ValueError('Repeated participant/trial key')
        trials.add(key)
        mesh=(root/r['mesh']).resolve()
        if not mesh.is_relative_to(root) or not mesh.is_file() or mesh.stat().st_size==0:
            raise ValueError('Invalid mesh path in manifest')
        if mesh not in hashes:
            with mesh.open('rb') as f:
                hashes[mesh]=hashlib.file_digest(f,'sha256').hexdigest()
        asset=(r['category'],hashes[mesh])
        if identities.setdefault(r['object'],asset)!=asset:
            raise ValueError('An object maps to multiple categories or mesh files')
        repetitions[r['participant'],r['object']]+=1
    by_category=defaultdict(set)
    by_content=defaultdict(set)
    for obj,(cat,digest) in identities.items():
        by_category[cat].add(obj)
        by_content[digest].add(obj)
    viewers=sorted({p for p,_ in repetitions})
    hist=Counter(repetitions[p,o] for p in viewers for o in identities)
    return dict(trials=len(trials),participants=len(viewers),objects=len(identities),
                objects_per_category={c:len(v) for c,v in sorted(by_category.items())},
                repeat_histogram=dict(sorted(hist.items())),
                shared_mesh_bytes=[sorted(v) for v in by_content.values() if len(v)>1])

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('manifest',type=Path)
    print(json.dumps(coverage(args.parse_args().manifest),indent=2))
