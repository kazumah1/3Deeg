from pathlib import Path
import json
import runpy
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
choices=runpy.run_path(str(here.parents[1]/'score.py'))['frame']
costs=pd.read_csv(here.parent/'costs.csv')
old=json.loads((here.parent/'results.json').read_text())
choices['outcome']=np.select(
    [choices.joint_movie==choices.independent_movie, choices.eeg, choices.independent],
    ['unchanged choice','wrong to correct','correct to wrong'],default='changed but still wrong')
df=costs.merge(choices[['category','object','outcome']],on=['category','object'],validate='many_to_one')
assert len(df)==488 and not df.duplicated(['object','sample']).any()
rows=[]
for sample,g in df.groupby('sample'):
    total=g.independent.sum()
    assert g.groupby('category').size().eq(4).all()
    sample_rows=[]
    for group,v in g.groupby('outcome'):
        gain=v.independent-v.eeg
        if group=='unchanged choice':
            np.testing.assert_allclose(gain,0,atol=1e-10,rtol=0)
        sample_rows.append(dict(sample=sample,outcome=group,objects=len(v),better=int((gain>1e-10).sum()),
                                worse=int((gain< -1e-10).sum()),gain_pp=100*gain.sum()/total))
    summary=pd.DataFrame(sample_rows).set_index('outcome')
    assert summary.loc['wrong to correct','objects']-summary.loc['correct to wrong','objects']==26
    np.testing.assert_allclose(summary.gain_pp.sum(),old[sample]['independent'][0],atol=1e-10)
    rows.extend(sample_rows)
out=pd.DataFrame(rows)
out.to_csv(here/'transitions.csv',index=False)
print(out.round(3).to_string(index=False))
