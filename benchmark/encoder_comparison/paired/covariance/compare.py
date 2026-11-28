from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import argparse
import json
import sys
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from score import evaluate

parser=argparse.ArgumentParser()
parser.add_argument("--within-category",action="store_true")
if parser.parse_args().within_category:
    here=here.parent/"within_category"
    baseline=here.parent/"temporal/predictions.csv"
    output="versus-temporal.json"
else:
    baseline=here/"power/predictions.csv"
    output="versus-power.json"

with TemporaryDirectory(dir=here) as temp:
    kit=Path(temp)
    with ZipFile(here.parents[3]/'docs/eeg-followup/paired-encoder-comparison.zip') as z:
        z.extractall(kit)
    q=pd.read_csv(kit/'queries.csv')
    p=q.merge(pd.read_csv(baseline),on='pair',validate='one_to_one')
    g=pd.read_csv(kit/'grading.csv').merge(p,on='pair',validate='many_to_one')
    g['baseline']=np.where(g.picked_movie_a==g.eeg_a,g.linked,g.exchanged)
    g[['pair','sample','linked','exchanged','unchanged','baseline']].to_csv(kit/'grading.csv',index=False)
    reference=evaluate(baseline,kit)
    for panel in reference.values():
        for sample in panel.values():
            np.testing.assert_allclose(sample['baseline'],0,atol=1e-10)
    out=evaluate(here/'predictions.csv',kit)
    summary={p:{s:r['baseline'] for s,r in v.items()} for p,v in out.items()}
    (here/output).write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
