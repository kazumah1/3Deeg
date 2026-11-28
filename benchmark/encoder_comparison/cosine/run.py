import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[2]
sys.path.insert(0,str(here.parent))
from score import evaluate, load_rows

assert hashlib.sha256((here/"PROTOCOL.md").read_bytes()).hexdigest()==(here/"lock.sha256").read_text().split()[0]
with np.load(root/"runs/diffusion-replication/query.npz") as f:
    ids = f["ids"].tolist()
    eeg, movies = (f[k].astype(float) for k in ["eeg","movie"])
with np.load(root/"runs/diffusion-replication/fit.npz") as f:
    train = f["video"].astype(float)
    train_cats = np.array([s.rsplit("_",1)[0] for s in f["ids"]])
with TemporaryDirectory(dir=here) as tmp:
    folder = Path(tmp)
    with ZipFile(root/"docs/eeg-followup/encoder-comparison.zip") as z:
        for name in ["queries.csv","baseline.csv","grading.csv"]:
            (folder/name).write_bytes(z.read(name))
    baseline = {r["query"]:r["picked_movie"] for r in load_rows(folder/"baseline.csv")}
    answers = []
    for row in load_rows(folder/"queries.csv"):
        names = [row[f"candidate_{i}"] for i in range(1,5)]
        center = train[train_cats==row["category"]].mean(axis=0)
        query = eeg[ids.index(row["target_object"])]-center
        candidates = movies[[ids.index(n) for n in names]]-center
        norms = np.linalg.norm(candidates,axis=1)*np.linalg.norm(query)
        assert np.all(norms>0)
        dot = candidates@query
        assert names[dot.argmax()]==baseline[row["query"]]
        answers.append((row["query"],names[(dot/norms).argmax()]))
    submission = here/"predictions.csv"
    with submission.open("w",newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["query","picked_movie"])
        writer.writerows(answers)
    result = evaluate(submission,folder)
    result["choices_changed"] = sum(baseline[q]!=pick for q,pick in answers)
    (here/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
