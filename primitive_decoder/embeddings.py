"""Frozen geometry-embedding extraction and cache validation."""
from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
import numpy as np


def save_embedding_cache(path: Path, labels: np.ndarray, fg: np.ndarray) -> None:
    labels, fg = np.asarray(labels).astype(str), np.asarray(fg, dtype=np.float32)
    if fg.ndim != 2 or fg.shape[1] != 1024 or len(labels) != len(fg):
        raise ValueError("Expected one 1024-D f_g row per object")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, labels=labels, fg=fg)


def load_embedding_cache(path: Path, labels: list[str] | tuple[str, ...], *, subject: str = "sub01") -> np.ndarray:
    """Load one frozen, repetition-mean f_g vector per requested object.

    Supports the provenance-preserving ``f_g_labeled_cache`` format produced by
    ``scripts/build_labeled_fg_cache.py``.  It deliberately refuses trial rows
    or duplicate object rows: using either would leak repeat-level data into an
    object-level decoder benchmark.
    """
    data = np.load(path, allow_pickle=False)
    required = {"f_g", "object_id", "representation", "subject_id"}
    missing_fields = required - set(data.files)
    if missing_fields:
        raise ValueError(
            f"Expected labeled frozen-f_g cache fields {sorted(required)}, missing {sorted(missing_fields)}"
        )
    mask = ((data["representation"].astype(str) == "mean_over_repetitions") &
            (data["subject_id"].astype(str) == subject))
    cache_labels = data["object_id"].astype(str)[mask]
    cache_features = data["f_g"][mask].astype(np.float32, copy=False)
    if len(cache_labels) != len(set(cache_labels.tolist())):
        raise ValueError("Expected exactly one mean-over-repetitions row per object")
    if cache_features.ndim != 2 or cache_features.shape[1] != 1024 or not np.isfinite(cache_features).all():
        raise ValueError("Expected finite 1024-D frozen f_g values")
    by_label = dict(zip(cache_labels, cache_features))
    missing = [label for label in labels if label not in by_label]
    if missing:
        raise ValueError(f"Frozen embedding cache lacks {len(missing)} requested objects, e.g. {missing[:3]}")
    values = np.stack([by_label[label] for label in labels]).astype(np.float32)
    if values.shape[1] != 1024:
        raise ValueError(f"Expected f_g dimension 1024, got {values.shape[1]}")
    return values


@dataclass(frozen=True)
class EmbeddingStandardizer:
    """Featurewise frozen-embedding normalization fitted on training objects only."""
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, training_embeddings: np.ndarray) -> "EmbeddingStandardizer":
        training_embeddings = np.asarray(training_embeddings, dtype=np.float32)
        if training_embeddings.ndim != 2 or training_embeddings.shape[1] != 1024:
            raise ValueError("Expected training embeddings with shape (objects, 1024)")
        return cls(training_embeddings.mean(0), np.maximum(training_embeddings.std(0), 1e-6))

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[1] != len(self.mean):
            raise ValueError("Embedding dimension does not match fitted standardizer")
        return ((embeddings - self.mean) / self.scale).astype(np.float32)
