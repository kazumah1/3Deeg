"""Grade one edit/keep decision per target on both surface samples."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

def evaluate(grading,picks):
    if list(picks.columns)!=['key','edit'] or not picks.key.is_unique or set(picks.key)!=set(grading.key) or not picks.edit.isin([0,1]).all():
        raise ValueError('Supply exactly key,edit and one binary decision per evaluation key.')
    data=grading.merge(picks.rename(columns={'edit':'gate'}),on='key',validate='many_to_one')
    out={}
    for sample,g in data.groupby('sample'):
        t=g.assign(choice=np.where(g.gate,g.edit,g.base),clock=np.where(g.gate,g.schedule,g.base)).groupby('group').mean(numeric_only=True)
        boot=np.random.default_rng(291512).integers(len(t),size=(10000,len(t)))
        def avg(col):
            x=t[col].to_numpy()
            return np.r_[x.mean(),x[boot].mean(1)]
        rate=avg('gate')
        refs={'unchanged':avg('base'),'always':avg('edit'),'random':rate*avg('edit')+(1-rate)*avg('base'),'schedule':avg('clock')}
        record={'edits':int(g.gate.sum()),'total':len(g)}
        for k,ref in refs.items():
            gain=100*(1-avg('choice')/ref)
            record[k]=[gain[0],*np.quantile(gain[1:],[.005,.995])]
        out[sample]=record
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('predictions',type=Path)
    args=parser.parse_args()
    folder=Path(__file__).resolve().parent
    print(json.dumps(evaluate(pd.read_csv(folder/'grading.csv'),pd.read_csv(args.predictions)),indent=2))
