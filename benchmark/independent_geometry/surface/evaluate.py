"""Evaluate disjoint paired surface predictions conditional on a locked object roster."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

ARMS=['eeg','exchanged','unchanged','matched_schedule','uniform_gallery','true_movie']
KEYS=['category','pair','object']

def evaluate(roster,losses,archive=False):
    if roster.object.duplicated().any() or not roster.role.isin(['support','evaluation']).all():
        raise ValueError('Invalid or repeated roster identity')
    ev=roster[roster.role=='evaluation'][KEYS].copy()
    if ev.empty or ev.isna().any().any() or not ev.groupby(KEYS[:2]).size().eq(2).all():
        raise ValueError('Each evaluation pair needs two distinct named objects')
    if losses.duplicated(['object','sample']).any() or set(losses['sample'])!={'primary','second'}:
        raise ValueError('Expected one score per object and grading sample')
    if not np.isfinite(losses[ARMS]).all().all() or (losses[ARMS]<0).any().any():
        raise ValueError('Surface losses must be finite and nonnegative')
    out={}
    for sample,frame in losses.groupby('sample'):
        if set(frame.object)!=set(ev.object):
            raise ValueError('Scored identities differ from locked roster')
        paired=ev.merge(frame[['object',*ARMS]],on='object',validate='one_to_one').groupby(KEYS[:2])[ARMS].mean()
        groups=[g.to_numpy() for _,g in paired.groupby(level=0)]
        cat=paired.groupby(level=0).mean()
        if len(cat)<2:
            raise ValueError('At least two categories required for leave-one-category-out analysis')
        means=cat.mean().to_numpy()
        omitted=(cat.sum().to_numpy()-cat.to_numpy())/(len(cat)-1)
        rng=np.random.default_rng(291536)
        draws=None
        if min(map(len,groups))>=2:
            draws=sum(g[rng.integers(len(g),size=(10000,len(g)))].mean(axis=1) for g in groups)/len(groups)
        archived=None
        if archive:
            ix=np.random.default_rng(261145).integers(len(cat),size=(10000,len(cat)))
            archived=cat.to_numpy()[ix].mean(1)
        def percent(u,v):
            if np.any(v<=0):
                return None
            return 100*(1-u/v)
        def interval(matrix,i):
            if matrix is None:
                return None
            gain=percent(matrix[:,0],matrix[:,i])
            return None if gain is None else np.quantile(gain,[.005,.995]).tolist()
        controls={}
        for i,arm in enumerate(ARMS[1:],1):
            loo=percent(omitted[:,0],omitted[:,i])
            controls[arm]=dict(difference=float(means[i]-means[0]),percent=percent(means[0],means[i]),
                               fixed_category_99=interval(draws,i),
                               leave_one_category_range=None if loo is None else [loo.min(),loo.max()],
                               category_differences=(cat[arm]-cat.eeg).to_dict())
            if archive:
                controls[arm]['archive_category_99']=interval(archived,i)
        out[sample]=dict(objects=len(ev),pairs=len(paired),categories=len(cat),controls=controls)
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('roster',type=Path)
    parser.add_argument('costs',type=Path)
    args=parser.parse_args()
    roster=pd.DataFrame(json.loads(args.roster.read_text())['objects'])
    data=pd.read_csv(args.costs,dtype={'object':str})
    print(json.dumps(evaluate(roster,data),indent=2,allow_nan=False))
