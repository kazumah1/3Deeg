"""Measure one clean refit's main epoch costs on the reduced EEG payload."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from n3d.encoder import EEG3D, build_encoder, config, embed, forward, load_bundle, loss_fn, score, set_seed, seed_worker

def measure(payload, smoke=False):
    dev=torch.device('cpu' if smoke else 'cuda')
    def now():
        if dev.type=='cuda':
            torch.cuda.synchronize()
        return time.perf_counter()
    set_seed(0)
    start=now()
    roster=json.loads((payload/'pilot-roster.json').read_text())
    viewers=tuple(f'sub{i:02d}' for i in (1,2,3,4,5,6,8,10,11,12))
    b=load_bundle(payload,viewers)
    tr,va=[np.array([b.objects.index(name) for name in roster[key]]) for key in ('train','validation')]
    assert (len(tr),len(va),len(b.objects))==(305,61,366)
    assert len(set(np.r_[tr,va]))==366
    train=EEG3D(b,tr,train=True)
    assert len(train)==6100
    model=build_encoder().to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=5e-4)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.001,total_steps=205*47,pct_start=.01,final_div_factor=10000)
    color=torch.tensor(config.COLOR_CLASS_WEIGHTS,device=dev)
    loader=DataLoader(train,batch_size=4 if smoke else 128,shuffle=True,drop_last=True,
                      num_workers=0 if smoke else 2,persistent_workers=not smoke,worker_init_fn=seed_worker)
    batches=iter(loader)
    init=now()-start
    if not smoke:
        torch.cuda.reset_peak_memory_stats()
    def step():
        batch=next(batches)
        value,_=loss_fn(model,forward(model,batch,dev),batch,dev,color)
        opt.zero_grad(set_to_none=True)
        value.backward()
        opt.step()
        sched.step()
        if not torch.isfinite(value).item():
            raise RuntimeError('Nonfinite training loss')
    model.train()
    for _ in range(1 if smoke else 3):
        step()
    start=now()
    steps=1 if smoke else 12
    for _ in range(steps):
        step()
    seconds=(now()-start)/steps
    report={'mode':'cpu smoke' if smoke else 'gpu timing','setup_seconds':init,'step_seconds':seconds}
    for label,indices in [('validation',va),('training_readout',tr)]:
        start=now()
        ds=EEG3D(b,indices,train=False)
        if smoke:
            ds=Subset(ds,range(4))
        features=embed(model,ds,dev,batch_size=4 if smoke else 256)
        metrics=score(features,b,indices,model.logit_scale.item())
        assert np.isfinite(metrics['shape_nll'])
        report[label+'_seconds']=now()-start
        report[label+'_examples']=len(ds)
    if not smoke:
        report['estimated_core_training_hours']=200*(47*seconds+report['validation_seconds']+report['training_readout_seconds'])/3600
        report['peak_torch_reserved_bytes']=torch.cuda.max_memory_reserved()
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('payload',type=Path)
    parser.add_argument('--cpu-smoke',action='store_true')
    args=parser.parse_args()
    print(json.dumps(measure(args.payload,args.cpu_smoke),indent=2))
