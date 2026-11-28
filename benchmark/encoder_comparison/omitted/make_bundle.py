from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
import shutil
import pandas as pd

here = Path(__file__).resolve().parent
ledger = pd.read_csv(here/"ledger.csv")
assert len(ledger)==320 and not ledger.duplicated(["sample","target","movie"]).any()
queries,baseline=[],[]
for cat,group in ledger.groupby("category"):
    options=sorted(group.movie.unique())
    assert len(options)==4 and set(group.target)==set(options)
    for obj,part in group.groupby("target"):
        query=f"h{len(queries)+1:03d}"
        pick,=part.picked_movie.unique()
        queries.append(dict(query=query,category=cat,target_object=obj,**{f"candidate_{k}":v for k,v in enumerate(options,1)}))
        baseline.append(dict(query=query,picked_movie=pick))
q=pd.DataFrame(queries)
assert len(q)==40 and q.category.nunique()==10
costs=ledger.merge(q[["query","target_object"]],left_on="target",right_on="target_object",validate="many_to_one")
with TemporaryDirectory(dir=here) as tmp:
    folder=Path(tmp)
    q.to_csv(folder/"queries.csv",index=False)
    pd.DataFrame(baseline).to_csv(folder/"baseline.csv",index=False)
    costs[["sample","query","movie","loss","unchanged"]].to_csv(folder/"grading.csv",index=False)
    shutil.copy(here.parent/"score.py",folder)
    shutil.copy(here/"README.md",folder)
    with ZipFile(here.parents[2]/"docs/eeg-followup/omitted-encoder-comparison.zip","w",ZIP_DEFLATED) as z:
        for f in sorted(folder.iterdir()):
            z.write(f,f.name)
