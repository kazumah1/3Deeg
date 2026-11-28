"""Audit released row positions; no claim that release order equals acquisition timestamps."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
src=ROOT/'runs/repeat-gallery/source-hashes.csv.gz'
records=pd.read_csv(src)
roles=pd.read_csv(ROOT/'runs/two-box-resplit/split.csv').set_index('object')
viewers=[1,2,3,4,5,6,8,10,11,12]
records=records[records.viewer.isin(viewers)].copy()
assert records.static.is_unique and records.dynamic.is_unique
records['block']=records.row//72
records['slot']=records.row%72
records['category']=records.object.map(roles.category)
records['panel']=records.object.map(roles.role)
assert records.groupby(['viewer','block']).category.nunique().eq(72).all()
lists={}
for viewer,g in records.groupby('viewer'):
    g=g.sort_values('row')
    assert g.row.tolist()==list(range(1728))
    lists[viewer]=g.object.tolist()
anchor=lists[1]
result=dict(source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),viewers=viewers,
            distinct_full_sequences=len(set(map(tuple,lists.values()))),
            same_row_object_fraction_other_viewers={str(v):sum(a==b for a,b in zip(anchor,lists[v],strict=True))/1728 for v in viewers[1:]})
rows=[]
for (viewer,panel,category),g in records[records.panel.isin(['original','new'])].groupby(['viewer','panel','category']):
    groups=[h.sort_values('row') for _,h in g.groupby('object')]
    assert len(groups)==2 and all(len(h)==(4 if panel=='original' else 2) for h in groups)
    a,b=groups
    for r in range(1,len(a)):
        first=np.array([h.iloc[0].row for h in groups])
        later=np.array([h.iloc[r].row for h in groups])
        def changed(x,y):
            return int(np.sign(x[1]-x[0])*np.sign(y[1]-y[0])<0)
        rows.append(dict(viewer=viewer,panel=panel,category=category,repeat=r+1,
            first_object=a.iloc[0].object,second_object=b.iloc[0].object,
            order_flip=changed(first,later),slot_order_flip=changed(first%72,later%72),
            slot_changed_count=int(np.sum(first%72!=later%72)),block_changed_count=int(np.sum(first//72!=later//72))))
df=pd.DataFrame(rows)
df.to_csv(HERE/'repeat-pairs.csv',index=False)
result['per_viewer_range']={}
for (panel,r),g in df.groupby(['panel','repeat']):
    totals=g.groupby('viewer')[['order_flip','slot_order_flip','slot_changed_count','block_changed_count']].sum()
    result['per_viewer_range'][f'{panel}_repeat1_vs_{r}']={k:[int(s.min()),int(s.max())] for k,s in totals.items()}
print(json.dumps(result,indent=2))
