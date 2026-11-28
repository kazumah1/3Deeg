"""Export the chosen encoder on CPU and evaluate the frozen two-record assignments."""
import hashlib
import json
import os
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

here = Path(__file__).resolve().parent
root = here.parents[3]
sys.path.insert(0,str(root))
from n3d.upstream import build_encoder

def main():
    run = root/'runs/paired-encoder-shared'
    kit = run/'kit'
    with ZipFile(root/'docs/eeg-followup/paired-encoder-comparison.zip') as z:
        z.extractall(kit)
    sys.path.insert(0,str(kit))
    from assign_embeddings import assign
    from score import evaluate
    packed = root/'data/neuro-3d/packed'
    split = pd.read_csv(kit/'split.csv')
    ids = split.loc[split.role.isin(['train','original','new']),'object'].to_numpy(dtype=str)
    exposure = json.loads((run/'object-splits.json').read_text())
    assert set(exposure['train']) == set(split.loc[split.role=='train','object'])
    assert len(exposure['val'])==61 and set(exposure['val']).isdisjoint(ids) and len(set(ids))==549
    records = [json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
    assert [r['epoch'] for r in records]==list(range(200))
    epoch = min(records,key=lambda r:r['val_shape_nll'])['epoch']
    checkpoint=torch.load(run/'best.pt',map_location='cpu',weights_only=False)
    assert epoch==checkpoint['epoch']
    os.environ['N3D_UPSTREAM']=str(root/'data/upstream')
    torch.set_num_threads(4)
    model=build_encoder().eval()
    model.load_state_dict(checkpoint['model'])
    viewers=json.loads((run/'config.json').read_text())['participants']
    pooled=[]
    with torch.inference_mode():
        for viewer in viewers:
            with np.load(packed/f'{viewer}_eeg.npz') as data:
                labels=data['label']
                rows=np.array([np.flatnonzero(labels==name)[:2] for name in ids])
                assert rows.shape==(549,2)
                dyn=data['dyn'][rows.ravel()]
                stat=data['stat'][rows.ravel()]
            features=[]
            for start in range(0,len(dyn),32):
                sl=slice(start,start+32)
                fg=model(torch.from_numpy(dyn[sl]).float(),torch.from_numpy(stat[sl]).float())[0]
                features.append(fg.numpy())
            pooled.append(np.concatenate(features).reshape(len(ids),2,-1).mean(1,dtype=np.float64).astype('float32'))
            print('Exported',viewer,flush=True)
    archive=run/'two-records.npz'
    np.savez_compressed(archive,ids=ids,embeddings=np.stack(pooled),participants=viewers,records_per_object=2)
    picks=run/'choices.csv'
    assign(kit,archive,packed,picks)
    digest=hashlib.sha256(picks.read_bytes()).hexdigest()
    (run/'choices.sha256').write_text(digest+'\n')
    baseline=evaluate(kit/'baseline.csv',kit)
    assert sorted(x['primary']['correct'] for x in baseline.values())==[40,42]
    result=evaluate(picks,kit)
    (run/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    main()
