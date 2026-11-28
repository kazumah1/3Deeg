"""Build a train/validation-only packed directory for encoder timing."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np

root=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(root))
from n3d.paired_split import paired_splits

def prepare(source, destination):
    if destination.exists():
        raise FileExistsError(destination)
    meta=json.loads((source/'objects.json').read_text())
    ids=np.array(meta['objects'])
    splits=paired_splits(meta['objects'])
    selected=np.r_[splits['train'],splits['val']]
    assert len(np.unique(selected))==366 and not np.intersect1d(selected,splits['test']).size
    with TemporaryDirectory(dir=destination.parent) as temp:
        staging=Path(temp)/'payload'
        packed=staging/'packed'
        packed.mkdir(parents=True)
        names=ids[selected]
        (packed/'objects.json').write_text(json.dumps(dict(objects=names.tolist(),categories=meta['categories'])))
        for key in ('clip_video','color_label','geometry_point_cloud_simple'):
            data=np.load(source/(key+'.npy'),mmap_mode='r')
            np.save(packed/(key+'.npy'),data[selected])
        total=0
        for v in (1,2,3,4,5,6,8,10,11,12):
            filename=f'sub{v:02d}_eeg.npz'
            with np.load(source/filename) as f:
                labels=f['label']
                keep=np.isin(labels,names)
                subset=labels[keep]
                unique,counts=np.unique(subset,return_counts=True)
                assert set(unique)==set(names) and (counts==2).all()
                np.savez(packed/filename,label=subset,stat=f['stat'][keep],dyn=f['dyn'][keep])
                total+=len(subset)
        report=dict(train=ids[splits['train']].tolist(),validation=ids[splits['val']].tolist(),
                    viewers=10,records=total,packed_bytes=sum(f.stat().st_size for f in packed.iterdir()))
        (staging/'pilot-roster.json').write_text(json.dumps(report))
        staging.rename(destination)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('packed',type=Path)
    p.add_argument('destination',type=Path)
    args=p.parse_args()
    result=prepare(args.packed,args.destination)
    print(result['records'],result['packed_bytes'])
