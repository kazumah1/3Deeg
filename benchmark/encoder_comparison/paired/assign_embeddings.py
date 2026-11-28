"""Fit movie readouts on training IDs and write paired predictions without grading."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

def load_index(values, label):
    ids = pd.Index(values)
    if not ids.is_unique or ids.hasnans or not all(isinstance(s,str) and s for s in ids):
        raise ValueError(f'{label} requires unique nonempty string object IDs.')
    return ids

def align(ids, required, label):
    idx = ids.get_indexer(required)
    if (idx < 0).any():
        raise ValueError(f'{label} is missing {sum(idx < 0)} required object IDs.')
    return idx

def assign(folder, embeddings, packed, output):
    q = pd.read_csv(folder/'queries.csv')
    split = pd.read_csv(folder/'split.csv')
    train = split.loc[split.role=='train','object'].tolist()
    test = sorted(set(q.eeg_a) | set(q.eeg_b))
    assert len(set(train))==305 and len(test)==244 and set(train).isdisjoint(test)
    needed = train + test
    with np.load(embeddings, allow_pickle=False) as archive:
        ids = load_index(archive['ids'], 'EEG')
        x = archive['embeddings']
    if x.ndim != 3 or x.shape[1]!=len(ids) or min(x.shape)==0 or not np.isrealobj(x):
        raise ValueError('Expected real embeddings with axes viewer, object, feature.')
    objects = load_index(json.loads((packed/'objects.json').read_text())['objects'], 'Movie')
    movie = np.load(packed/'clip_video.npy', mmap_mode='r')
    if movie.ndim!=2 or len(movie)!=len(objects):
        raise ValueError('Movie feature rows must match objects.json.')
    movie = movie[align(objects,needed,'Movie')].astype(float)
    if not np.isfinite(movie).all():
        raise ValueError('Nonfinite required movie features.')
    n = len(train)
    target = movie[:n]-movie[:n].mean(0)
    forecast = np.zeros((len(test),movie.shape[1]))
    rows = align(ids,needed,'EEG')
    for viewer in x:
        features = viewer[rows].astype(float)
        if not np.isfinite(features).all():
            raise ValueError('Nonfinite required EEG embeddings.')
        sd = features[:n].std(0)
        features = (features-features[:n].mean(0))/np.where(sd>0,sd,1.)
        tr = features[:n]
        gram = tr@tr.T
        penalty = gram.trace()/n
        if penalty==0:
            continue
        gram.flat[::n+1] += penalty
        forecast += (features[n:]@tr.T)@np.linalg.solve(gram,target)
    idx = pd.Index(test)
    a,b,c,d = [align(idx,q[k],k) for k in ('eeg_a','eeg_b','movie_1','movie_2')]
    margin = ((forecast[a]-forecast[b])*(movie[n:][c]-movie[n:][d])).sum(1)
    if not np.isfinite(margin).all():
        raise ValueError('Nonfinite assignment margins.')
    pd.DataFrame(dict(pair=q.pair,picked_movie_a=np.where(margin>=0,q.movie_1,q.movie_2))).to_csv(output,index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('embeddings',type=Path)
    p.add_argument('packed',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    assign(Path(__file__).resolve().parent,args.embeddings,args.packed,args.output)
