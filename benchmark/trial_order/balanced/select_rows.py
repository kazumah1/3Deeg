"""Select occurrences using release row metadata alone."""
from pathlib import Path
import hashlib
from itertools import product
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
def main():
    assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==(HERE/'lock.sha256').read_text().split()[0]
    objs=pd.read_csv(ROOT/'runs/two-box-resplit/split.csv').query("role=='new'")
    roster=pd.read_csv(ROOT/'runs/repeat-gallery/source-hashes.csv.gz')
    viewers=[1,2,3,4,5,6,8,10,11,12]
    rows=[]
    for cat,g in objs.groupby('category'):
        first,second=sorted(g.object)
        candidates=[]
        for v in viewers:
            h=roster[roster.viewer==v]
            a=np.sort(h[h.object==first].row)[:2]
            b=np.sort(h[h.object==second].row)[:2]
            options=[(abs(int(a[i]-b[j])),i,j,int(a[i]),int(b[j])) for i,j in product(range(2),repeat=2)]
            candidates.append([min((o for o in options if (o[3]<o[4])==s),default=None) for s in [False,True]])
        feasible=[]
        for signs in product(range(2),repeat=10):
            if sum(signs)!=5:continue
            picks=[c[s] for c,s in zip(candidates,signs)]
            if None not in picks:
                feasible.append((sum(o[0] for o in picks),[(o[1],o[2]) for o in picks],picks))
        if not feasible:continue
        for arm,picks in [('balanced',min(feasible)[2]),('nearest',[min(o for o in c if o is not None) for c in candidates])]:
            for v,(gap,i,j,r,s) in zip(viewers,picks):
                rows.append(dict(category=cat,first=first,second=second,viewer=v,arm=arm,i=i,j=j,r=r,s=s,gap=gap))
    pd.DataFrame(rows).to_csv(HERE/'rows.csv',index=False)
if __name__=='__main__':
    main()
