from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
assert hashlib.sha256((here/"PATH-PROTOCOL.md").read_bytes()).hexdigest()==(here/"path.sha256").read_text().split()[0]
one_target = here.parents[1]
gallery = one_target.parents[2]
keys = ["category","object","sample"]
blend = pd.read_csv(one_target/"costs.csv")[keys+["own","hard"]]
hard = pd.read_csv(gallery/"single_query/costs.csv").query("size==4")
frame = blend.merge(hard,on=keys,validate="one_to_one")
assert len(frame)==488 and frame.groupby(["category","sample"]).size().eq(4).all()
np.testing.assert_allclose(frame.hard,frame.eeg,rtol=0,atol=1e-10)
prior = json.loads((here/"results.json").read_text())
draw = np.random.default_rng(291572).integers(61,size=(10000,61))
out = {}
for sample,part in frame.groupby("sample"):
    part = part.copy()
    part["blend_to_hard"] = part.own-part.hard
    part["hard_to_true"] = part.hard-part.oracle
    part["total"] = part.own-part.oracle
    part["help"] = part.hard_to_true.clip(lower=0)
    part["harm"] = part.hard_to_true.clip(upper=0)
    np.testing.assert_allclose(part.loc[part.accuracy==100,"hard_to_true"],0,atol=1e-10)
    table = part.groupby("category").mean(numeric_only=True)
    base = table.own.to_numpy()
    wrong = part[part.accuracy==0]
    stats = dict(correct=int((part.accuracy==100).sum()),wrong=len(wrong),
                 partial=int((~part.accuracy.isin([0,100])).sum()),
                 corrections_help=int((wrong.hard_to_true>1e-10).sum()),
                 corrections_hurt=int((wrong.hard_to_true< -1e-10).sum()))
    for key in ["blend_to_hard","hard_to_true","total","help","harm"]:
        diff = table[key].to_numpy()
        stats[key] = [100*diff.mean()/base.mean(),*np.quantile(100*diff[draw].mean(1)/base[draw].mean(1),[.005,.995])]
    np.testing.assert_allclose(stats["total"][0],prior[sample]["movie_vs_eeg"][0],atol=1e-9)
    np.testing.assert_allclose(stats["blend_to_hard"][0]+stats["hard_to_true"][0],stats["total"][0])
    np.testing.assert_allclose(stats["help"][0]+stats["harm"][0],stats["hard_to_true"][0])
    out[sample]=stats
(here/"path-results.json").write_text(json.dumps(out,indent=2)+"\n")
print(out)
