from pathlib import Path
from zipfile import ZipFile
import hashlib
import json

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
docs = here.parents[2]/"docs/eeg-followup"
assert hashlib.sha256((here/"PROTOCOL.md").read_bytes()).hexdigest()==(here/"lock.sha256").read_text().split()[0]
out, tables = {}, []
for panel,archive in [("represented","encoder-comparison.zip"),("omitted","omitted-encoder-comparison.zip")]:
    with ZipFile(docs/archive) as z:
        grades, queries, baseline = [pd.read_csv(z.open(n)) for n in ["grading.csv","queries.csv","baseline.csv"]]
    first = grades[grades["sample"]=="primary"].sort_values(["query","loss","movie"])
    best = first.drop_duplicates("query").set_index("query").movie
    second = grades[grades["sample"]=="second"]
    assert second.groupby("query").size().eq(4).all() and second.groupby("query").unchanged.nunique().eq(1).all()
    costs = second.set_index(["query","movie"]).loss
    frame = queries[["query","category","target_object"]].merge(baseline,on="query",validate="one_to_one")
    frame["chosen_on_primary"] = frame["query"].map(best)
    frame["unchanged"] = frame["query"].map(second.groupby("query").unchanged.first())
    for name,key in [("best","chosen_on_primary"),("true_movie","target_object"),("eeg","picked_movie")]:
        frame[name] = costs.loc[list(zip(frame["query"],frame[key]))].to_numpy()
    frame["panel"] = panel
    tables.append(frame)
    t = frame.groupby("category")[["unchanged","best","true_movie","eeg"]].mean()
    draws = np.random.default_rng(291579).integers(len(t),size=(10000,len(t)))
    win = frame.best<frame.unchanged
    linked_win = frame.true_movie<frame.unchanged
    result = dict(objects=len(frame),best_wins=int(win.sum()),true_movie_wins=int(linked_win.sum()),
                  best_wins_when_true_movie_fails=int((win & ~linked_win).sum()),
                  best_is_true_movie=int((frame.chosen_on_primary==frame.target_object).sum()))
    for method,ref in [("best","unchanged"),("true_movie","unchanged"),("eeg","unchanged"),("best","true_movie")]:
        a,b = t[method].to_numpy(),t[ref].to_numpy()
        result[method+"_vs_"+ref]=[100*(1-a.mean()/b.mean()),*np.quantile(100*(1-a[draws].mean(1)/b[draws].mean(1)),[.005,.995])]
    out[panel] = result
pd.concat(tables).to_csv(here/"objects.csv",index=False)
(here/"results.json").write_text(json.dumps(out,indent=2)+"\n")
print(out)
