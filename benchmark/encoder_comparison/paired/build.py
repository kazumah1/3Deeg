from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
import json
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
root=here.parents[2]
gallery=root/'benchmark/height_profiles/movies/gallery'
dest=root/'docs/eeg-followup/paired-encoder-comparison.zip'
reference=json.loads((gallery/'influence/identity/results.json').read_text())
rng=np.random.default_rng(291607)
queries, grading, baseline=[],[],[]
for panel,src in [('original',gallery/'influence/transfer'),('second',gallery)]:
    pairs=pd.read_csv(src/'assignments.csv')
    costs=pd.read_csv(src/'costs.csv').groupby(['category','sample']).mean(numeric_only=True)
    for index,row in enumerate(pairs.itertuples(),1):
        pair=f'{panel}-{index:02d}'
        movies=rng.permutation([row.first,row.second])
        queries.append(dict(pair=pair,panel=panel,category=row.category,eeg_a=row.first,eeg_b=row.second,
                            movie_1=movies[0],movie_2=movies[1]))
        assert row.eeg != 0
        baseline.append(dict(pair=pair,picked_movie_a=row.first if row.eeg>0 else row.second))
        for sample,r in costs.loc[row.category].iterrows():
            linked,exchanged=(r.eeg,r.reversed) if row.eeg>0 else (r.reversed,r.eeg)
            grading.append(dict(pair=pair,sample=sample,linked=linked,exchanged=exchanged,unchanged=r.unchanged,baseline=r.eeg))
with TemporaryDirectory(dir=here) as temp:
    stage=Path(temp)
    for name,rows in [('queries',queries),('baseline',baseline),('grading',grading)]:
        pd.DataFrame(rows).to_csv(stage/(name+'.csv'),index=False)
    split=pd.read_csv(root/'runs/two-box-resplit/split.csv')[['object','role']]
    assert split.object.is_unique
    for panel,role in [('original','original'),('second','new')]:
        names={r[k] for r in queries if r['panel']==panel for k in ('eeg_a','eeg_b')}
        assert len(names)==122 and names==set(split.loc[split.role==role,'object'])
    split.to_csv(stage/'split.csv',index=False)
    for name in ('README.md','score.py','check_overlap.py','assign_embeddings.py','convert_n3d.py'):
        shutil.copyfile(here/name,stage/name)
    package=stage/'kit.zip'
    with ZipFile(package,'w',ZIP_DEFLATED) as archive:
        for name in ('README.md','score.py','queries.csv','baseline.csv','grading.csv','split.csv','check_overlap.py','assign_embeddings.py','convert_n3d.py'):
            archive.write(stage/name,name)
    extracted=stage/'extracted'
    with ZipFile(package) as archive:
        archive.extractall(extracted)
    pd.DataFrame([dict(pair=r['pair'],picked_movie_a=r['eeg_a']) for r in queries]).to_csv(extracted/'perfect.csv',index=False)
    for filename,key in [('baseline.csv','deployed'),('perfect.csv','linked')]:
        out=json.loads(subprocess.check_output([sys.executable,'score.py',filename],cwd=extracted))
        for panel,count in [('original',42),('second',40)]:
            for sample,v in out[panel].items():
                assert v['correct']==(count if key=='deployed' else 61)
                np.testing.assert_allclose(v['unchanged'][0],reference[f'{sample}_{panel}'][key][0],atol=1e-10)
                if key=='deployed':
                    np.testing.assert_allclose(v['baseline'],0,atol=1e-10)
    for role, expected in [('train',0),('original',1),('new',1),('excluded',1),('unknown',1)]:
        name='unmapped-item' if role=='unknown' else split.loc[split.role==role,'object'].iloc[0]
        pd.DataFrame([dict(stage='fit',object=name)]).to_csv(extracted/'exposure.csv',index=False)
        checked=subprocess.run([sys.executable,'check_overlap.py','exposure.csv'],cwd=extracted,capture_output=True)
        assert checked.returncode==expected
        parsed=json.loads(checked.stdout)['fit']
        if expected:
            assert parsed[role]==[name]
    # Synthetic identity-preserving embeddings at unrelated coordinates exercise
    # the portable CLI, ID joins and its output contract without exposing EEG.
    objects=split.object.to_numpy(dtype=str)
    features=rng.normal(size=(len(objects),8))
    shuffled=rng.permutation(len(objects))
    (stage/'objects.json').write_text(json.dumps({'objects':objects.tolist()}))
    np.save(stage/'clip_video.npy',features)
    np.savez(stage/'synthetic.npz',ids=objects[shuffled],embeddings=np.stack([features[shuffled,::-1],-features[shuffled]]))
    subprocess.run([sys.executable,'assign_embeddings.py',stage/'synthetic.npz',stage,'from_embeddings.csv'],cwd=extracted,check=True)
    replay=json.loads(subprocess.check_output([sys.executable,'score.py','from_embeddings.csv'],cwd=extracted))
    assert all(panel['primary']['correct']==61 for panel in replay.values())
    shutil.copyfile(package,dest)
print('Verified baseline and perfect assignments on both panels and point samples.')
