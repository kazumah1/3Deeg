"""Make edit decisions using calibration objects and evaluation-time EEG features."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

def features(frame):
    x=frame[['first','second']].to_numpy()
    return np.log1p(np.column_stack([x.mean(1),np.abs(x[:,0]-x[:,1])]))

def predict(calibration,inputs,rule):
    if rule=='agreement':
        return (inputs['first']*inputs['second']>0).to_numpy()
    if rule=='always':
        return np.ones(len(inputs),dtype=bool)
    x=features(calibration)
    mu=x.mean(0)
    sd=x.std(0)
    assert (sd>0).all() and np.isfinite(x).all()
    x=(x-mu)/sd
    y=calibration.benefit.to_numpy()
    w=np.linalg.solve(x.T@x+len(x)*np.eye(x.shape[1]),x.T@(y-y.mean()))
    return y.mean()+((features(inputs)-mu)/sd)@w>0

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('rule',choices=['ridge','agreement','always'])
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    folder=Path(__file__).resolve().parent
    inputs=pd.read_csv(folder/'inputs.csv',dtype={'key':str})
    cal=pd.read_csv(folder/'calibration.csv',dtype={'key':str})
    pd.DataFrame(dict(key=inputs.key,edit=predict(cal,inputs,args.rule).astype(int))).to_csv(args.output,index=False)
