from itertools import permutations
import json
from pathlib import Path
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
gallery=here.parent
root=gallery.parents[3]
with np.load(root/'runs/diffusion-replication/query.npz') as q:
    ids=pd.DataFrame({'object':q['ids'],'category':q['categories'],'panel':q['panels']})
    codes={k:q[k].astype(float) for k in ['movie','eeg','timing']}
with np.load(root/'runs/diffusion-replication/fit.npz') as f:
    train=f['video'].astype(float)
    cats=np.array([obj.rsplit('_',1)[0] for obj in f['ids']])
    assert set(f['ids']).isdisjoint(ids.object)
perms=np.array(list(permutations(range(4))))
def joint(score):
    total=score[np.arange(4),perms].sum(axis=1)
    order=total.argsort()
    assert total[order[-1]]-total[order[-2]]>1e-12
    return perms[order[-1]]
rng=np.random.default_rng(291546)
rows=[]
for cat,g in ids.groupby('category'):
    ix=g.index
    assert len(ix)==4 and g.panel.value_counts().tolist()==[2,2] and (cats==cat).sum()==5
    center=train[cats==cat].mean(0)
    movies=codes['movie'][ix]-center
    score=(codes['eeg'][ix]-center)@movies.T
    schedule=(codes['timing'][ix]-center)@movies.T
    choice=joint(score)
    rr,cc=rng.permutation(4),rng.permutation(4)
    np.testing.assert_array_equal(cc[joint(score[rr][:,cc])],choice[rr])
    assert np.all((score==score.max(1,keepdims=True)).sum(1)==1)
    for j,(_,r) in enumerate(g.iterrows()):
        rows.append(dict(category=cat,object=r.object,panel=r.panel,joint_movie=g.object.iloc[choice[j]],
                         independent_movie=g.object.iloc[score[j].argmax()],eeg=choice[j]==j,
                         independent=score[j].argmax()==j,schedule=joint(schedule)[j]==j))
frame=pd.DataFrame(rows)
prior=pd.read_csv(gallery/'single_query/costs.csv').query("size==4 and sample=='primary'").set_index('object')
check=frame.set_index('object').loc[prior.index]
np.testing.assert_array_equal(check.independent*100,prior.accuracy)
assert frame.object.is_unique and len(frame)==244 and len(prior)>=122
m=frame.groupby('category')[['eeg','independent','schedule']].mean()
draw=np.random.default_rng(291546).integers(61,size=(10000,61))
out={'perfect':int((m.eeg==1).sum()),'hits':frame.groupby('panel')[['eeg','independent','schedule']].sum().to_dict()}
for name,ref in [('chance',.25),('independent',m.independent),('schedule',m.schedule)]:
    v=(100*(m.eeg-ref)).to_numpy()
    out[name]=[v.mean(),*np.quantile(v[draw].mean(1),[.005,.995])]
(here/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
