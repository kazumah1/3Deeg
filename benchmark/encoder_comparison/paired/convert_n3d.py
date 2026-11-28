"""Convert a paired n3d.encoder trial export into the frozen-embedding kit format."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def convert(folder, archive, packed, participants, output):
    if not participants or len(set(participants)) != len(participants):
        raise ValueError('List each exported participant once, in encoder export order.')
    objects = json.loads((packed/'objects.json').read_text())['objects']
    if len(set(objects)) != len(objects):
        raise ValueError('Packed object IDs must be unique.')
    index = {name:i for i,name in enumerate(objects)}
    split = pd.read_csv(folder/'split.csv')
    features, names = [], []
    with np.load(archive, allow_pickle=False) as source:
        for prefix, roles in [('train',['train']), ('test',['original','new'])]:
            ids = split.loc[split.role.isin(roles),'object'].tolist()
            names.extend(ids)
            expected = {index[name] for name in ids}
            sub, obj, fg = [source[f'{prefix}_trial_{k}'] for k in ('sub','obj','f_g')]
            if fg.ndim!=2 or obj.ndim!=1 or sub.shape!=obj.shape or len(obj)!=len(fg):
                raise ValueError(f'Malformed trial arrays in {prefix}.')
            if set(sub)!=set(range(len(participants))) or not np.isfinite(fg).all():
                raise ValueError(f'Invalid viewer indices or embeddings in {prefix}.')
            pooled = []
            for si, participant in enumerate(participants):
                with np.load(packed/f'{participant}_eeg.npz',allow_pickle=False) as rec:
                    labels = rec['label']
                group = np.flatnonzero(sub==si)
                if set(obj[group])!=expected:
                    raise ValueError(f'Export roster mismatch for {participant}, {prefix}.')
                means=[]
                for name in ids:
                    trial_rows=group[obj[group]==index[name]]
                    if len(trial_rows)!=np.count_nonzero(labels==name) or len(trial_rows)<2:
                        raise ValueError(f'Incomplete trial export for {participant}, {name}.')
                    means.append(fg[trial_rows[:2]].mean(0,dtype=np.float64))
                pooled.append(means)
            features.append(np.array(pooled,dtype=np.float32))
    np.savez_compressed(output, ids=np.array(names), embeddings=np.concatenate(features,axis=1),
                        participants=np.array(participants),records_per_object=2)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('export',type=Path)
    parser.add_argument('packed_dir',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--participants',nargs='+',required=True)
    args=parser.parse_args()
    convert(Path(__file__).resolve().parent,args.export,args.packed_dir,args.participants,args.output)
