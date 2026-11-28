"""Verify the scorer on previously graded EEG-3D surfaces."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluate import evaluate

here=Path(__file__).resolve().parent
gallery=here.parents[1]/'height_profiles/movies/gallery'
eeg=pd.read_csv(gallery/'costs.csv')
movie=pd.read_csv(gallery.parent/'costs.csv').query("panel=='new'")
keys=['category','object','sample']
df=eeg.merge(movie[keys+['local','swapped']],on=keys,validate='one_to_one')
df=df.rename(columns={'reversed':'exchanged','timing_sign_eeg_size':'matched_schedule','local':'true_movie'})
df['uniform_gallery']=(df.true_movie+df.swapped)/2
roster=df[['category','object']].drop_duplicates().assign(pair=1,role='evaluation')
result=evaluate(roster,df,archive=True)
old=json.loads((gallery/'checked-results.json').read_text())
for sample,rec in result.items():
    for new,previous in [('exchanged','reversed'),('unchanged','unchanged'),('matched_schedule','timing_sign_eeg_size')]:
        arm=rec['controls'][new]
        np.testing.assert_allclose([arm['percent'],*arm['archive_category_99']],old[sample][previous],atol=1e-10,rtol=0)
        assert arm['fixed_category_99'] is None
(here/'archive-results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print({k:round(v['percent'],3) for k,v in result['primary']['controls'].items()})
