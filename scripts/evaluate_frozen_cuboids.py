"""Frozen multi-condition cuboid evaluation; never trains or creates optimizers."""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from primitive_decoder.embeddings import load_embedding_cache
from primitive_decoder.evaluation import donor_maps, donor_rows
from primitive_decoder.frozen_inference import FrozenCuboidDecoder
from primitive_decoder.geometry import cuboid_surface_samples
from primitive_decoder.metrics import geometry_metrics, symmetric_squared_chamfer
from primitive_decoder.targets import load_or_fit_targets

def main():
 p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--split',choices=('validation','test'),required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--conditions',default='correct same_category cross_category zero'); a=p.parse_args()
 root=a.root; manifest=json.loads(a.manifest.read_text()); labels=manifest['split'][a.split]; cache=root/'drive/runs/enc_sub01/f_g_labeled_cache.npz'; data=root/'drive/data/neuro-3d'
 model=FrozenCuboidDecoder(a.checkpoint,a.manifest,cache); fg=load_embedding_cache(cache,labels); requested=a.conditions.split(); by_index={x:i for i,x in enumerate(labels)}
 maps={}; statuses={}
 if a.split == 'validation': statuses['same_category']={'status':'not_applicable','reason':'validation has one variant per category; locked rule requires 08<->09'}
 if 'same_category' in requested:
  if a.split != 'validation': maps=donor_maps(labels,manifest['seed'])
 if 'cross_category' in requested:
  if not maps:
   # Synthetic pairing requirement is only for same-category; derive a deterministic category derangement here.
   groups={}; [groups.setdefault(x.split('_',1)[1].rsplit('_',1)[0],[]).append(x) for x in labels]; cats=sorted(groups); cross={x:groups[cats[(cats.index(x.split('_',1)[1].rsplit('_',1)[0])+1)%len(cats)]][0] for x in labels}; maps['cross_category']=cross
 conditions={'correct':{x:x for x in labels},'same_category':maps.get('same_category',{}),'cross_category':maps.get('cross_category',{}),'zero':{x:None for x in labels}}
 target=load_or_fit_targets(root/'drive/runs/primitive_decoder/k3_cuboids_all/fitted_cuboids.npz',data_root=data,labels=sorted(json.loads((data/'packed/objects.json').read_text())['objects'])).by_label(); objects=np.asarray(json.loads((data/'packed/objects.json').read_text())['objects']); clouds=np.load(data/'packed/geometry_point_cloud_simple.npy',mmap_mode='r'); rows={x:i for i,x in enumerate(objects)}
 conditions={'correct':{x:x for x in labels},'same_category':maps.get('same_category',{}),'cross_category':maps.get('cross_category',{}),'zero':{x:None for x in labels}}
 records=[]; predictions={}
 for condition, donors in conditions.items():
  if condition not in requested: continue
  for recipient,donor in donors.items():
   embedding=np.zeros(1024,np.float32) if donor is None else fg[by_index[donor]]; tokens=model.predict(embedding); predictions[f'{condition}:{recipient}']=tokens
   rendered=cuboid_surface_samples(tokens); point=np.asarray(clouds[rows[recipient],:,:3]); metrics=geometry_metrics(rendered,point); metrics['predicted_to_target_chamfer']=symmetric_squared_chamfer(rendered,cuboid_surface_samples(target[recipient]))
   records.append({'architecture':manifest['architecture'],'seed':manifest['seed'],'run_id':a.manifest.parent.name,'checkpoint_sha256':model.before_hash,'condition':condition,'recipient_id':recipient,'donor_id':donor or '',**metrics})
 a.out.mkdir(parents=True,exist_ok=False); predictions['__metadata_json__']=np.asarray(json.dumps({'architecture':manifest['architecture'],'seed':manifest['seed'],'run_id':a.manifest.parent.name,'checkpoint_sha256':model.before_hash})); np.savez_compressed(a.out/'predictions.npz',**predictions)
 with (a.out/'metrics.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 donor_log=donor_rows(maps) if maps else []
 with (a.out/'donors.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['condition','recipient_id','donor_id','recipient_category','donor_category','recipient_variant','donor_variant']);w.writeheader();w.writerows(donor_log)
 (a.out/'provenance.json').write_text(json.dumps({'checkpoint_sha256':model.before_hash,'split':a.split,'rows':len(records),'checkpoint':str(a.checkpoint),'conditions':requested,'statuses':statuses},indent=2))
 if model.before_hash != __import__('primitive_decoder.frozen_inference',fromlist=['sha256']).sha256(a.checkpoint): raise RuntimeError('checkpoint changed')
 print({'rows':len(records),'predictions':len(predictions),'split':a.split})
if __name__=='__main__': main()
