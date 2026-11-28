"""Score locked one-occurrence selections with the existing paired gallery."""
import hashlib
import json
import runpy
import numpy as np
import pandas as pd
from select_rows import HERE,ROOT

def main(inspect_options=None):
    for lock in ['lock.sha256','rows.sha256']:
        digest,name=(HERE/lock).read_text().split()
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest
    selected=pd.read_csv(HERE/'rows.csv')
    runs=ROOT/'runs'
    split=pd.read_csv(runs/'two-box-resplit/split.csv')
    all_ids=split.object.tolist()
    roster=pd.read_csv(runs/'repeat-gallery/source-hashes.csv.gz')
    movie=np.load(ROOT/'data/neuro-3d/packed/clip_video.npy')
    with np.load(runs/'repeat-readout/occurrences.npz') as z:
        codes=z['codes'];people=z['viewers'];keys=z['keys'].tolist()
    with np.load(runs/'eeg-viewer-dependence/contributions.npz') as z:
        np.testing.assert_array_equal(keys,z['keys'])
        sd=z['train_sd'];mass=z['mass'].sum()
        val=z['validation'].sum(0)/mass
        scale=sd/(val-val.mean(0)).std()/mass
    smooth=runpy.run_path(str(runs/'schedule-control/run.py'))['smooth']
    clock={}
    train=set(split.query("role=='train'").object)
    for v in people:
        h=roster[roster.viewer==v].sort_values('row')
        np.testing.assert_array_equal(h.row,np.arange(len(h)))
        fit=h.object.isin(train).to_numpy()
        target=np.zeros((len(h),movie.shape[1]))
        target[fit]=movie[[all_ids.index(n) for n in h.object[fit]]]
        clock[v]=smooth(target,fit)[0]
    gallery=ROOT/'benchmark/height_profiles/movies/gallery'
    prior=pd.read_csv(gallery/'assignments.csv').set_index('category')
    optical=pd.read_csv(gallery.parent/'costs.csv').query("panel=='new'").set_index(['object','sample'])
    scores=[]
    for (cat,arm),g in selected.groupby(['category','arm']):
        g=g.sort_values('viewer')
        np.testing.assert_array_equal(people,g.viewer)
        a,b=g.iloc[0][['first','second']]
        assert (a,b)==tuple(prior.loc[cat,['first','second']])
        diff=(movie[all_ids.index(a)]-movie[all_ids.index(b)]).astype(float)
        ia,ib=keys.index(a),keys.index(b)
        pooled=(codes[np.arange(10),ia,g.i]-codes[np.arange(10),ib,g.j]).sum(0)*scale
        timed=np.mean([clock[t.viewer][t.r]-clock[t.viewer][t.s] for t in g.itertuples()],axis=0)
        sign=np.sign(pooled@diff);schedule=np.sign(timed@diff)
        all_diff=(codes[:,ia].mean(1)-codes[:,ib].mean(1)).sum(0)*scale
        assert np.sign(all_diff@diff)==prior.loc[cat,'hard']
        full_clock=[]
        for v in people:
            h=roster[roster.viewer==v].sort_values('row')
            rr=h[h.object==a].row.to_numpy()[:2];ss=h[h.object==b].row.to_numpy()[:2]
            full_clock.append(clock[v][rr].mean(0)-clock[v][ss].mean(0))
        assert np.sign(np.mean(full_clock,axis=0)@diff)==np.sign(prior.loc[cat,'timing_sign_eeg_size'])
        if arm=='nearest' and inspect_options is not None:
            per_viewer=[]
            for j,v in enumerate(people):
                h=roster[roster.viewer==v].sort_values('row')
                rr=h[h.object==a].row.to_numpy()[:2]
                ss=h[h.object==b].row.to_numpy()[:2]
                per_viewer.append([(((codes[j,ia,i].astype(float)-codes[j,ib,l])*scale)@diff,
                                    (clock[v][r]-clock[v][s])@diff,int(r<s))
                                   for i,r in enumerate(rr) for l,s in enumerate(ss)])
            inspect_options(cat,np.asarray(per_viewer),g.i.to_numpy()*2+g.j.to_numpy(),sign,schedule)
        hit=(1+sign)/2;control=(1+schedule)/2
        for sample in ['primary','second']:
            p=optical.loc[[(a,sample),(b,sample)],:].mean(numeric_only=True)
            scores.append(dict(category=cat,arm=arm,sample=sample,hit=hit,clock_hit=control,
                    eeg=hit*p.local+(1-hit)*p.swapped,schedule=control*p.local+(1-control)*p.swapped,unchanged=p.unchanged))
    df=pd.DataFrame(scores)
    df.to_csv(HERE/'scores.csv',index=False)
    result={}
    for sample,g in df.groupby('sample'):
        balanced=g[g.arm=='balanced'].set_index('category').sort_index()
        near=g[g.arm=='nearest'].set_index('category').loc[balanced.index]
        boot=np.random.default_rng(291534).integers(len(near),size=(10000,len(near)))
        def avg(x):
            a=x.to_numpy()
            return np.r_[a.mean(),a[boot].mean(1)]
        out={'nearest_accuracy':avg(near.hit),'balanced_accuracy':avg(balanced.hit),
             'schedule_accuracy':avg(balanced.clock_hit),'balanced_minus_schedule':avg(balanced.hit-balanced.clock_hit),
             'balanced_minus_nearest':avg(balanced.hit-near.hit)}
        for k in ['schedule','unchanged']:
            out['gain_vs_'+k]=100*(1-avg(balanced.eeg)/avg(balanced[k]))
        result[sample]={k:[v[0],*np.quantile(v[1:],[.005,.995])] for k,v in out.items()}
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['primary'])
if __name__=='__main__':
    main()
