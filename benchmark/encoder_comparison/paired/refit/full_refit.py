"""Run the approved single shared encoder fit in the credit-limited workspace."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os

def fit():
    import sys, json, os
    from pathlib import Path
    from types import SimpleNamespace
    import numpy as np
    sys.path.insert(0, '/opt/project')
    from n3d.encoder import train, load_bundle
    os.environ['N3D_RUNS'] = '/tmp/refit'
    payload = Path('/opt/pilot')
    viewers = [f'sub{i:02d}' for i in (1,2,3,4,5,6,8,10,11,12)]
    bundle = load_bundle(payload, tuple(viewers))
    roster = json.loads((payload/'pilot-roster.json').read_text())
    train_ids, val_ids = ([bundle.objects.index(i) for i in roster[k]] for k in ('train','validation'))
    assert len(train_ids)==305 and len(val_ids)==61 and len(set(train_ids+val_ids))==len(bundle.objects)==366
    args = SimpleNamespace(run='shared', seed=0, participants=viewers, split='paired', zero_stream='none',
                           restart=False, shuffle_train=False, epochs=200, batch_size=128, lr=.001,
                           select='shape_nll', eval_every=1, snapshot_every=200, keep_snapshots=1)
    train(args, (bundle, dict(train=np.array(train_ids),val=np.array(val_ids),test=[])))
    folder=Path('/tmp/refit/shared')
    return {name:(folder/name).read_bytes() for name in ('best.pt','config.json','metrics.jsonl','object-splits.json')}

if __name__=='__main__':
    import modal
    from launch_pilot import prepare, root, training_image, here
    if os.environ.get('MODAL_PROFILE')!='eeg-pilot-alt':
        raise RuntimeError('Expected the approved alternate workspace profile')
    output=root/'runs/paired-encoder-shared'
    output.mkdir(exist_ok=False)
    with TemporaryDirectory(dir=here) as temp:
        payload=Path(temp)/'pilot'
        prepare(root/'data/neuro-3d/packed',payload)
        app=modal.App('n3d-paired-full-refit',include_source=False)
        worker=app.function(image=training_image(payload),gpu='A10G',cpu=(2,2),memory=(16384,16384),
                            timeout=2700,retries=0,max_containers=1,single_use_containers=True,
                            serialized=True)(fit)
        with modal.enable_output(),app.run():
            call=worker.spawn()
            (output/'call-id.txt').write_text(call.object_id+'\n')
            result=call.get()
            for name,blob in result.items():
                (output/name).write_bytes(blob)
