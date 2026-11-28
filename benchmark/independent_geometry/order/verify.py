"""Exercise six-round schedules with known ground truth, including incomplete logs."""
from itertools import product
from audit import audit

roster={'objects':[dict(category='shape',object=x,role='evaluation',pair=1) for x in 'ab']}
def log(order):
    return [dict(participant='p',trial=f'{r}-{pos}',round=str(r),position=pos,object=obj,category='shape')
            for r,reverse in enumerate(order) for pos,obj in enumerate('ba' if reverse else 'ab')]
reports=[audit(roster,log(order)) for order in product((False,True),repeat=6)]
assert sum(r['both_orders'] for r in reports)==62
assert sum(r['twice_each'] for r in reports)==50
rows=log([0,1,0,1,0,1])
assert audit(roster,rows[::-1])==audit(roster,rows)
assert audit(roster,rows[:-1])['cells'][0]['incomplete']==1
extra=dict(rows[0],position=3,trial='extra')
assert audit(roster,[*rows,extra])['cells'][0]['ambiguous']==1
for bad in ([*rows,rows[0]],[*rows,dict(rows[0],trial='another')]):
    try: audit(roster,bad)
    except ValueError: continue
    raise AssertionError('Duplicate accepted')
print('Verified all 64 six-round orders, missing and ambiguous observations, duplicate rejection and row-order invariance.')
