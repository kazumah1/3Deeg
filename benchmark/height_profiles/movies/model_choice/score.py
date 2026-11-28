import json
from pathlib import Path
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
rows=pd.read_csv(here.parent/'costs.csv').query("sample=='primary'")
assert len(rows)==244 and rows.object.is_unique and rows[['local','fusion']].notna().all().all()
assert rows.groupby(['category','panel']).size().eq(2).all()
costs=rows.groupby(['panel','category'])[['local','fusion']].mean()
old,new=costs.loc['original'],costs.loc['new']
assert len(new)==61 and new.index.equals(old.index)
previous=old.local<old.fusion
oracle=new.local<new.fusion
draw=np.random.default_rng(291541).integers(61,size=(10000,61))
def gain(cost,reference):
    a,b=np.asarray(cost),np.asarray(reference)
    interval=np.quantile(100*(1-a[draw].mean(1)/b[draw].mean(1)),[.005,.995])
    return [100*(1-a.mean()/b.mean()),*interval]
out={'original_local_wins':int(previous.sum()),'second_local_wins':int(oracle.sum()),'agreement':int((previous==oracle).sum())}
for rule,pick in [('original_choice',previous),('target_informed',oracle)]:
    loss=np.where(pick,new.local,new.fusion)
    out[rule]={k:gain(loss,new[k]) for k in ('local','fusion')}
(here/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
