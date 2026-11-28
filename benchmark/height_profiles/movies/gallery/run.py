"""Use calibrated paired EEG identification confidence to scale gallery-derived edits."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(HERE.parent))
from score import TrainingShapeBasis, slopes, spans


def margin(x, visual):
    norm=np.linalg.norm(x)*np.linalg.norm(visual)
    return np.dot(x,visual)/norm if norm else 0.


def fit_slope(margins):
    scale=np.sqrt(np.mean(margins**2))
    if not scale:return 0.
    standardized=margins/scale
    if standardized.sum()<=0:return 0.
    def loss(beta):
        return np.logaddexp(0,-beta*standardized).sum()+.5*beta**2
    # At the optimum beta**2/2 cannot exceed the zero-slope objective.
    best=minimize_scalar(loss,bounds=(0,np.sqrt(2*len(margins)*np.log(2))),method='bounded')
    assert best.success
    return best.x/scale


def main(viewer_indices=None, output_dir=HERE, inspect_distances=None, panel="new"):
    with np.load(ROOT/'runs/diffusion-replication/query.npz') as q:
        names=q['ids'].tolist()
        metadata=pd.DataFrame(dict(object=names,panel=q['panels'],category=q['categories']))
        codes={k:q[k].astype(float) for k in ['movie','eeg','timing']}
    if viewer_indices is not None:
        with np.load(ROOT/'runs/eeg-viewer-dependence/contributions.npz') as data:
            assert data['keys'].tolist()==names
            codes['eeg']=data['query'][viewer_indices].astype(float).sum(axis=0)
    pairs=[]
    for (panel,cat),g in metadata.groupby(['panel','category']):
        i,j=g.index
        visual=codes['movie'][i]-codes['movie'][j]
        pairs.append(dict(panel=panel,category=cat,first=names[i],second=names[j],
                     **{k:margin(codes[k][i]-codes[k][j],visual) for k in ('eeg','timing')}))
    pairs=pd.DataFrame(pairs)
    with np.load(HERE.parent/'measurements.npz') as f:
        optical_names=f['ids'].tolist();x=f['features'].reshape(len(optical_names),-1)
    with np.load(ROOT/'runs/diffusion-replication/fit.npz') as f:
        fit_ids=f['ids'].tolist();train=f['points']
    cats=np.array([n.rsplit('_',1)[0] for n in fit_ids])
    outputs=x@slopes(x[[optical_names.index(n) for n in fit_ids]],np.log(np.stack([spans(c) for c in train])).reshape(305,8),cats)
    packed=ROOT/'data/neuro-3d/packed'
    raw=np.load(packed/'geometry_point_cloud_simple.npy',mmap_mode='r')
    mesh_ids=json.loads((packed/'objects.json').read_text())['objects']
    prior=pd.read_csv(HERE.parent/'costs.csv').set_index(['object','sample'])
    a=np.random.default_rng(0).choice(8192,2048,replace=False)
    b=np.random.default_rng(261127).choice(np.setdiff1d(np.arange(8192),a),2048,replace=False)
    rows=[];assignments=[]
    for p in pairs[pairs.panel==panel].itertuples():
        calibration=pairs[(pairs.panel=='original')&(pairs.category!=p.category)]
        assert len(calibration)==60
        coefficients={k:2*expit(fit_slope(calibration[k].to_numpy())*getattr(p,k))-1 for k in ['eeg','timing']}
        coefficients['timing_sign_eeg_size']=abs(coefficients['eeg'])*np.sign(p.timing)
        coefficients.update(hard=np.sign(p.eeg),reversed=-coefficients['eeg'])
        assignments.append(dict(category=p.category,first=p.first,second=p.second,margin=p.eeg,**coefficients))
        base=TrainingShapeBasis.fit(train[cats==p.category][:,a]).average
        center=base[:,[0,2]].mean(0)
        rank=(np.argsort(np.argsort(base[:,1],kind='stable'),kind='stable')+.5)/len(base)
        delta=np.clip(.5*(outputs[optical_names.index(p.first)]-outputs[optical_names.index(p.second)]),-np.log(2),np.log(2)).reshape(4,2)
        ratios=np.column_stack([np.interp(rank,[.125,.375,.625,.875],delta[:,i]) for i in range(2)])
        for sign,n in [(1,p.first),(-1,p.second)]:
            target=raw[mesh_ids.index(n),:,:3].astype(float)
            target-=target.mean(0)
            target=(target/np.linalg.norm(target,axis=1).max()).astype('float32')
            for sample,ix in [('primary',a),('second',b)]:
                tree=cKDTree(target[ix]);ref=prior.loc[(n,sample)]
                costs={'unchanged':ref.unchanged}
                if inspect_distances is not None:
                    inspect_distances(p.category,n,sample,'unchanged',tree.query(base)[0],cKDTree(base).query(target[ix])[0])
                for k,c in coefficients.items():
                    surface=base.copy()
                    surface[:,[0,2]]=center+(base[:,[0,2]]-center)*np.exp(.5*sign*c*ratios)
                    forward=tree.query(surface)[0]
                    backward=cKDTree(surface).query(target[ix])[0]
                    costs[k]=(forward**2).mean()+(backward**2).mean()
                    if inspect_distances is not None:
                        inspect_distances(p.category,n,sample,k,forward,backward)
                expected=ref.local if p.eeg>0 else ref.swapped if p.eeg<0 else ref.unchanged
                assert abs(costs['hard']-expected)<1e-8
                rows.append(dict(category=p.category,object=n,sample=sample,**costs))
    decisions=pd.DataFrame(assignments)
    archive=pd.read_csv(ROOT/'benchmark/training_shape_directions/profile_readout/outline-predictions.csv').query("method=='gallery_eeg' and panel==@panel").set_index('category')
    if viewer_indices is None:
        np.testing.assert_array_equal(decisions.hard,archive.loc[decisions.category,'assignment'])
    decisions.to_csv(output_dir/'assignments.csv',index=False)
    table=pd.DataFrame(rows);table.to_csv(output_dir/'costs.csv',index=False)
    boot=np.random.default_rng(261145).integers(61,size=(10000,61))
    out={}
    for sample,g in table.groupby('sample'):
        means=g.groupby('category').mean(numeric_only=True)
        x=means.eeg.to_numpy();out[sample]={}
        for k in ['unchanged','reversed','timing','hard','timing_sign_eeg_size']:
            y=means[k].to_numpy()
            out[sample][k]=[100*(1-x.mean()/y.mean()),*np.quantile(100*(1-x[boot].mean(1)/y[boot].mean(1)),[.005,.995])]
    out['passed']=all(out['primary'][k][1]>0 and out['second'][k][0]>0 for k in ['unchanged','reversed','timing'])
    print(json.dumps(out,indent=2))
if __name__=='__main__':
    main()
