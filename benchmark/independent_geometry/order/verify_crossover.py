"""Exercise the schedule and score an order-only shortcut on synthetic rosters."""
from collections import Counter
from crossover import planned_trials
from audit import audit

roster={'objects':[dict(category=str(c),object=f'{c}_{j:02}',role='support' if j<5 else 'evaluation',
                        pair=None if j<5 else (j-5)//2) for c in range(6) for j in range(13)]}
participants=['V1','V2','V3']
for seed in range(20):
    rows=list(planned_trials(roster,participants,seed))
    assert len(rows)==3*78*6
    assert rows==list(planned_trials({'objects':roster['objects'][::-1]},participants[::-1],seed))
    replay=[{k:str(v) for k,v in r.items()} for r in rows]
    check=audit(roster,replay)
    assert check['both_orders']==check['twice_each']==72
    for c in check['cells']:
        assert c['earlier']==c['later']==3
        def exposure(obj):
            return Counter(r['position'] for r in rows if r['participant']==c['participant'] and r['object']==obj)
        assert exposure(c['first'])==exposure(c['second'])
    for viewer in participants:
        for block in range(1,7):
            subset=[r for r in rows if r['participant']==viewer and r['round']==block]
            assert len(set(r['object'] for r in subset))==78
    assert rows[:78]!=list(planned_trials(roster,participants,seed+1))[:78]
print('20 seeds, 1,440 viewer-pair schedules checked for balanced order and identical slot exposure.')
