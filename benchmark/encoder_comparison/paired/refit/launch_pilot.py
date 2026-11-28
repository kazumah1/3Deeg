"""Local preflight by default. The explicit launch option starts one timing call."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import modal
from prepare_pilot import prepare, root

here = Path(__file__).resolve().parent
source_files = ('__init__.py','encoder.py','config.py','data.py','ckpt.py','paired_split.py','upstream.py')

def timed_run():
    import sys
    from pathlib import Path
    sys.path.insert(0,'/opt/project')
    sys.path.insert(0,'/opt/project/benchmark/encoder_comparison/paired/refit')
    from time_encoder import measure
    return measure(Path('/opt/pilot'))

def training_image(payload):
    image = (modal.Image.from_registry('nvidia/cuda:12.4.1-runtime-ubuntu22.04',add_python='3.11')
             .apt_install('git')
             .pip_install('torch==2.6.0','numpy==2.2.6','scipy==1.15.3','einops==0.8.1')
             .env({'N3D_UPSTREAM':'/opt/upstream','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'}))
    from n3d.config import UPSTREAM_COMMIT, UPSTREAM_URL
    repo = '/opt/upstream/neuro-3D-'+UPSTREAM_COMMIT[:10]
    image = image.run_commands(f'git clone -q {UPSTREAM_URL} {repo} && git -C {repo} checkout -q {UPSTREAM_COMMIT}')
    for name in source_files:
        image=image.add_local_file(root/'n3d'/name,'/opt/project/n3d/'+name)
    image=image.add_local_file(here/'time_encoder.py','/opt/project/benchmark/encoder_comparison/paired/refit/time_encoder.py')
    image=image.add_local_dir(payload,'/opt/pilot')
    return image

def definition(payload):
    image=training_image(payload)
    app=modal.App('n3d-paired-encoder-timing',include_source=False)
    function=app.function(image=image,gpu='A10G',cpu=(2,2),memory=(16384,16384),
                          timeout=1200,retries=0,max_containers=1,single_use_containers=True,
                          min_containers=0,buffer_containers=0,serialized=True)(timed_run)
    return app,function

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch-approved-pilot',action='store_true')
    args=parser.parse_args()
    with TemporaryDirectory(dir=here) as temp:
        payload=Path(temp)/'pilot'
        manifest=prepare(root/'data/neuro-3d/packed',payload)
        app,function=definition(payload)
        if not args.launch_approved_pilot:
            print(f"Local definition ready with {manifest['records']} train/validation records.")
            return
        with modal.enable_output(),app.run():
            result=function.remote()
        print(json.dumps(result,indent=2))
        (here/'gpu-timing.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    main()
