"""Modal launcher for the frozen EEG-to-K=3 cuboid benchmark."""
from __future__ import annotations

import json
from pathlib import Path
import modal

app = modal.App("n3d-cuboid-decoder")
data = modal.Volume.from_name("n3d-data")
runs = modal.Volume.from_name("n3d-runs")
image = (modal.Image.from_registry("nvidia/cuda:12.4.1-runtime-ubuntu22.04", add_python="3.11")
         .pip_install("torch==2.6.0", "numpy<2.3", "scipy")
         .add_local_dir("primitive_decoder", remote_path="/workspace/primitive_decoder", copy=True)
         .add_local_file("scripts/run_cuboid_decoder_experiment.py", remote_path="/workspace/scripts/run_cuboid_decoder_experiment.py", copy=True))


@app.function(image=image, gpu="L4", timeout=4 * 3600, volumes={"/data": data, "/runs": runs})
def train(architecture: str, seed: int, run: str, steps: int = 3000):
    """Phase 1 only: training/validation and validation-selected checkpoint; never test evaluation."""
    import os, subprocess, sys
    root = Path("/workspace"); (root / "drive").mkdir(exist_ok=True)
    # The mounted Volume contains /data/neuro-3d; the runner appends that
    # segment itself when resolving <root>/drive/data/neuro-3d.
    os.symlink("/data", root / "drive/data")
    os.symlink("/runs", root / "drive/runs")
    cmd = [sys.executable, "scripts/run_cuboid_decoder_experiment.py", "--architecture", architecture, "--seed", str(seed),
           "--run", run, "--steps", str(steps), "--phase", "train", "--root", str(root), "--device", "cuda"]
    env = os.environ | {"PYTHONPATH": "/workspace"}
    result = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
    if result.returncode:
        failure = Path("/runs") / "primitive_decoder" / run / "launcher_failure.log"
        failure.parent.mkdir(parents=True, exist_ok=True)
        failure.write_text(result.stdout + "\n--- stderr ---\n" + result.stderr)
        runs.commit()
        raise RuntimeError(result.stdout[-3000:] + result.stderr[-3000:])
    runs.commit()
    return {"run": run, "gpu": "L4", "stdout": result.stdout[-1000:]}


@app.local_entrypoint()
def smoke(steps: int = 20):
    import time
    print(train.remote("mlp", 0, f"cuboid_smoke_mlp_s0_{int(time.time())}", steps))


@app.local_entrypoint()
def probe(architecture: str = "linear", steps: int = 20):
    """One short architecture-specific diagnostic run with persisted failure logs."""
    import time
    print(train.remote(architecture, 0, f"cuboid_probe_{architecture}_s0_{int(time.time())}", steps))


@app.local_entrypoint()
def launch(architectures: str = "linear", steps: int = 3000, prefix: str = "cuboid_full_v1"):
    jobs = [(architecture, seed, f"{prefix}_{architecture}_s{seed}") for architecture in architectures.split() for seed in range(3)]
    calls = {run: train.spawn(architecture, seed, run, steps).object_id for architecture, seed, run in jobs}
    Path("runs").mkdir(exist_ok=True); Path("runs/cuboid_modal_calls.json").write_text(json.dumps(calls, indent=2))
    print(json.dumps(calls, indent=2))
