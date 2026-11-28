from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import argparse
import hashlib
import json
import subprocess
import sys
import numpy as np
import pandas as pd
from scipy.linalg import solve

here=Path(__file__).resolve().parent
root=here.parents[3]
parser=argparse.ArgumentParser()
parser.add_argument("--features",choices=["temporal","covariance","power"],default="temporal")
parser.add_argument("--within-category",action="store_true")
args=parser.parse_args()
mode=args.features
if args.within_category:
    if mode!="temporal":
        parser.error("Within-category fitting is registered for temporal features.")
    here=here.parent/"within_category"
if mode!="temporal":
    here=here.parent/"covariance"
assert hashlib.sha256((here/'PROTOCOL.md').read_bytes()).hexdigest()==(here/'lock.sha256').read_text().split()[0]
if mode=="power":
    here=here/"power"
packed=root/'data/neuro-3d/packed'
with np.load(root/'runs/diffusion-replication/fit.npz') as f:
    train, movie=f['ids'],f['video'].astype(float)
with np.load(root/'runs/diffusion-replication/query.npz') as f:
    query, gallery=f['ids'],f['movie'].astype(float)
assert len(set(train))==305 and len(set(query))==244 and set(train).isdisjoint(query)
all_ids=np.r_[train,query]
views=[]
with np.load(root/'runs/eeg-viewer-dependence/contributions.npz') as f:
    viewers=f['viewers']
assert set(viewers)==set(range(1,13))-{7,9}
rows=pd.read_csv(root/'runs/repeat-gallery/source-hashes.csv.gz')
rows=rows[rows.viewer.isin(viewers)]
assert rows.static.is_unique and rows.dynamic.is_unique
for viewer in viewers:
    with np.load(packed/f'sub{viewer:02d}_eeg.npz') as f:
        labels=f['label']
        np.testing.assert_array_equal(labels,rows[rows.viewer==viewer].sort_values('row').object)
        pick=np.array([np.flatnonzero(labels==k)[:2] for k in all_ids])
        assert pick.shape==(549,2)
        features=[]
        for key in ('stat','dyn'):
            eeg=f[key]
            if mode=="temporal":
                bins=eeg.reshape(len(labels),64,10,-1).mean(-1,dtype=float)
                features.append(bins[pick].mean(1).reshape(len(all_ids),-1))
            else:
                vectors=[]
                upper=np.triu_indices(64)
                for indices in pick:
                    records=eeg[indices].astype(float)
                    records-=records.mean(-1,keepdims=True)
                    cov=(records@records.transpose(0,2,1)).mean(0)/records.shape[-1]
                    scale=np.trace(cov)/64
                    assert np.isfinite(scale) and scale>0
                    shrunk=.9*cov/scale+.1*np.eye(64)
                    if mode=="power":
                        vector=np.log(np.diag(shrunk))
                    else:
                        values,basis=np.linalg.eigh(shrunk)
                        assert values.min()>0
                        log_cov=(basis*np.log(values))@basis.T
                        vector=log_cov[upper]*np.where(upper[0]==upper[1],1.,np.sqrt(2.))
                    vectors.append(vector)
                features.append(np.stack(vectors))
            del eeg
    x=np.column_stack(features)
    tr=x[:len(train)]
    sd=tr.std(0)
    x=(x-tr.mean(0))/np.where(sd>0,sd,1.)
    tr=x[:len(train)]
    target=movie-movie.mean(0)
    if args.within_category:
        cats=np.array([name.rsplit("_",1)[0] for name in train])
        tr=tr.copy()
        for cat in np.unique(cats):
            idx=cats==cat
            assert idx.sum()==5
            tr[idx]-=tr[idx].mean(0)
            target[idx]-=target[idx].mean(0)
    gram=tr@tr.T
    gram.flat[::len(train)+1]+=np.diag(gram).mean()
    coef=solve(gram,target,assume_a='pos')
    views.append((x[len(train):]@tr.T)@coef)
forecast=np.mean(views,axis=0)
assert np.isfinite(forecast).all()
with TemporaryDirectory(dir=here) as tmp:
    kit=Path(tmp)
    with ZipFile(root/'docs/eeg-followup/paired-encoder-comparison.zip') as z:
        z.extractall(kit)
    q=pd.read_csv(kit/'queries.csv')
    ids=pd.Index(query)
    a,b,c,d=[ids.get_indexer(q[k]) for k in ('eeg_a','eeg_b','movie_1','movie_2')]
    assert min(np.r_[a,b,c,d])>=0
    margin=((forecast[a]-forecast[b])*(gallery[c]-gallery[d])).sum(1)
    result=here/'predictions.csv'
    pd.DataFrame(dict(pair=q.pair,picked_movie_a=np.where(margin>=0,q.movie_1,q.movie_2))).to_csv(result,index=False)
    output=subprocess.check_output([sys.executable,'score.py',str(result)],cwd=kit)
    (here/'results.json').write_bytes(output)
    for panel,stats in json.loads(output).items():
        print(panel,stats['primary'])
