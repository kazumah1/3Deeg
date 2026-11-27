"""Inference-only loader for validation-selected cuboid decoder checkpoints."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np

from .embeddings import EmbeddingStandardizer, load_embedding_cache
from .metrics import symmetric_squared_chamfer
from .models import LinearCuboidDecoder, MLPCuboidDecoder


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FrozenCuboidDecoder:
    def __init__(self, checkpoint: Path, manifest: Path, cache: Path, *, device="cpu"):
        import torch
        self.manifest = json.loads(manifest.read_text())
        architecture = self.manifest["architecture"]
        self.model = (LinearCuboidDecoder() if architecture == "linear" else MLPCuboidDecoder()).to(device)
        self.checkpoint, self.before_hash = Path(checkpoint), sha256(checkpoint)
        payload = torch.load(checkpoint, map_location=device, weights_only=True)
        self.model.load_state_dict(payload["state_dict"]); self.model.eval()
        self.device = device
        train = load_embedding_cache(cache, self.manifest["split"]["train"])
        self.normalizer = EmbeddingStandardizer.fit(train)

    def predict(self, embedding: np.ndarray) -> np.ndarray:
        import torch
        value = np.asarray(embedding, dtype=np.float32).reshape(1, 1024)
        with torch.no_grad():
            tokens = self.model(torch.from_numpy(self.normalizer.transform(value)).to(self.device))
        result = tokens.cpu().numpy()[0]
        if result.shape != (3, 12) or not np.isfinite(result).all(): raise ValueError("Invalid cuboid output")
        if sha256(self.checkpoint) != self.before_hash: raise RuntimeError("Checkpoint changed during inference")
        return result

    def chamfer(self, tokens: np.ndarray, point_cloud: np.ndarray) -> float:
        from .geometry import cuboid_surface_samples
        return symmetric_squared_chamfer(cuboid_surface_samples(tokens), np.asarray(point_cloud)[:, :3])
