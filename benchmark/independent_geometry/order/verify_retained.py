from itertools import product
from collections import Counter
from crossover import planned_trials
from retained import retained

roster={'objects':[dict(object=x,category='C',role='evaluation',pair=1) for x in 'AB']}
rows=[dict(r,kept='1') for r in planned_trials(roster,['P'],17)]
counts=Counter()
for bits in product('01',repeat=12):
    for row,keep in zip(rows,bits):
        row['kept']=keep
    cell=retained(roster,['P'],rows)[0]
    counts[cell['complete']]+=1
    use=[r for r in rows if r['trial'] in cell['trials']]
    assert all(r['kept']=='1' for r in use)
    for key in ('round','position'):
        assert Counter(r[key] for r in use if r['object']=='A')==Counter(r[key] for r in use if r['object']=='B')
assert counts=={0:3375,1:675,2:45,3:1}
assert retained(roster,['P','absent'],rows)[1]['complete']==0
for row in rows:
    if row['round']==4: row['position']=3-row['position']
cell=retained(roster,['P'],rows)[0]
assert cell['complete']==2 and cell['exclusions']=={'positions_not_exchanged':1}
for p in [.95,.90,.80]:
    q=p**4
    print(p,round(100*(1-(1-q)**3),2),round(100*(3*q*q*(1-q)+q**3),2),round(6*q,2))
