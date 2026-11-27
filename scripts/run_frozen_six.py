"""Run frozen evaluation exactly once per expected architecture/seed checkpoint."""
from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--split',choices=('validation','test'),required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--runs-root',type=Path,required=True);a=p.parse_args()
 for architecture in ('linear','mlp'):
  for seed in range(3):
   run=f'cuboid_full_v2_{architecture}_s{seed}'; src=a.runs_root/run; dst=a.out/run
   if dst.exists(): raise FileExistsError(dst)
   subprocess.run([sys.executable,'scripts/evaluate_frozen_cuboids.py','--root',str(a.root),'--checkpoint',str(src/'best.pt'),'--manifest',str(src/'manifest.json'),'--split',a.split,'--out',str(dst)],check=True,cwd=a.root)
if __name__=='__main__':main()
