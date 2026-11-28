"""Build the shareable CPU scorer from archived movie losses and original EEG scores."""
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED
import shutil

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
root = here.parents[1]
gallery = root/"benchmark/height_profiles/movies/gallery"
ledger = pd.read_csv(gallery/"joint_four/blend/one_target/assignment_reference/movie/costs.csv")
refs = pd.read_csv(gallery/"single_query/costs.csv").query("size==4")
with np.load(root/"runs/diffusion-replication/query.npz") as z:
    ids, cats = z["ids"], z["categories"]
    movies,eeg = z["movie"].astype(float),z["eeg"].astype(float)
with np.load(root/"runs/diffusion-replication/fit.npz") as z:
    train = z["video"].astype(float)
    train_cats = np.array([n.rsplit("_",1)[0] for n in z["ids"]])
queries, baseline = [], []
for category in sorted(set(cats)):
    ix = np.flatnonzero(cats==category)
    assert len(ix)==4
    center = train[train_cats==category].mean(0)
    scores = (eeg[ix]-center)@(movies[ix]-center).T
    assert ((scores==scores.max(1,keepdims=True)).sum(1)==1).all()
    for i,j in enumerate(ix):
        key = f"q{len(queries)+1:03d}"
        queries.append(dict(query=key,category=category,target_object=ids[j],
                            **{f"candidate_{k+1}":ids[t] for k,t in enumerate(ix)}))
        baseline.append(dict(query=key,picked_movie=ids[ix[scores[i].argmax()]]))
q = pd.DataFrame(queries)
b = pd.DataFrame(baseline)
data = ledger.merge(q[["query","target_object"]],left_on="target",right_on="target_object",validate="many_to_one")
data = data.merge(refs[["object","sample","unchanged","eeg","accuracy"]],left_on=["target","sample"],right_on=["object","sample"],validate="many_to_one")
selected = data.merge(b,left_on=["query","donor"],right_on=["query","picked_movie"],validate="many_to_one")
assert len(selected)==488 and len(data)==1952
np.testing.assert_allclose(selected.loss,selected.eeg,atol=1e-10,rtol=0)
np.testing.assert_array_equal(100*(selected.target==selected.donor),selected.accuracy)
with tempfile.TemporaryDirectory(dir=here) as tmp:
    folder = Path(tmp)
    q.to_csv(folder/"queries.csv",index=False)
    b.to_csv(folder/"baseline.csv",index=False)
    data.rename(columns={"donor":"movie"})[["sample","query","movie","loss","unchanged"]].to_csv(folder/"grading.csv",index=False)
    for name in ["score.py","README.md"]:
        shutil.copy(here/name,folder/name)
    with ZipFile(root/"docs/eeg-followup/encoder-comparison.zip","w",ZIP_DEFLATED) as bundle:
        for file in sorted(folder.iterdir()):
            bundle.write(file,file.name)
