"""Check declared EEG-3D exposure against the paired benchmark's exact IDs."""
import argparse
import csv
import json
from pathlib import Path

def inspect(manifest, roster):
    with roster.open(newline='', encoding='utf-8-sig') as stream:
        roles = {row['object']: row['role'] for row in csv.DictReader(stream)}
    with manifest.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        if not {'stage','object'}.issubset(reader.fieldnames or ()):
            raise ValueError('The exposure CSV needs stage and object columns.')
        stages = {}
        for row in reader:
            stage, obj = row['stage'].strip(), row['object'].strip()
            if not stage or not obj:
                raise ValueError('Empty stage or object.')
            stages.setdefault(stage,set()).add(obj)
    if not stages:
        raise ValueError('No declared exposures. Verify provenance separately.')
    report = {}
    for stage, ids in stages.items():
        report[stage] = {k:sorted(o for o in ids if roles.get(o,'unknown')==k)
                         for k in ('original','new','excluded','unknown')}
        report[stage]['declared_objects'] = len(ids)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('exposure_csv',type=Path)
    args=p.parse_args()
    report=inspect(args.exposure_csv,Path(__file__).with_name('split.csv'))
    print(json.dumps(report,indent=2))
    raise SystemExit(int(any(r[k] for r in report.values() for k in ('original','new','excluded','unknown'))))
