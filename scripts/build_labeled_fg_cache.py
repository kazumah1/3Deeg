"""Build a flat, provenance-preserving f_g cache from an encoder export.

The encoder export is deliberately left unchanged.  This script only joins its
frozen geometry embeddings to the canonical object metadata and records how
each vector was formed (mean EEG or an individual EEG repetition).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--embeddings", type=Path, required=True)
    ap.add_argument("--objects", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--subject", default="sub01")
    args = ap.parse_args()

    meta = json.loads(args.objects.read_text())
    objects = np.asarray(meta["objects"], dtype="U64")
    categories = np.asarray(meta["categories"], dtype="U64")
    z = np.load(args.embeddings, allow_pickle=False)

    blocks = []
    for split in ("train", "val", "test"):
        for representation in ("avg", "trial"):
            prefix = f"{split}_{representation}"
            f_g = z[f"{prefix}_f_g"]
            obj = z[f"{prefix}_obj"].astype(np.int64)
            cat = z[f"{prefix}_cat"].astype(np.int64)
            if f_g.ndim != 2 or f_g.shape[1] != 1024 or len(f_g) != len(obj):
                raise ValueError(f"invalid {prefix} export shape: f_g={f_g.shape}, obj={obj.shape}")
            if not np.isfinite(f_g).all() or np.any(obj < 0) or np.any(obj >= len(objects)):
                raise ValueError(f"invalid values in {prefix}")

            # EEG3D creates trial records in sorted (subject, object) groups and
            # preserves source-trial order within each group.  Thus cumcount is
            # the original repetition ordinal for the trial-level export.
            if representation == "trial":
                repeat_index = np.empty(len(obj), dtype=np.int16)
                seen: dict[int, int] = {}
                for i, object_index in enumerate(obj.tolist()):
                    repeat_index[i] = seen.get(object_index, 0)
                    seen[object_index] = int(repeat_index[i]) + 1
                repetitions_used = np.array([seen[int(x)] for x in obj], dtype=np.int16)
                source = np.full(len(obj), "individual_trial", dtype="U24")
            else:
                counts = {int(o): int((obj == o).sum()) for o in np.unique(obj)}
                # For averaged rows, count repetitions from the matching trial
                # block, which is the exact data used before encoder inference.
                trial_obj = z[f"{split}_trial_obj"].astype(np.int64)
                repetitions_used = np.array([(trial_obj == o).sum() for o in obj], dtype=np.int16)
                repeat_index = np.full(len(obj), -1, dtype=np.int16)
                source = np.full(len(obj), "mean_over_repetitions", dtype="U24")
                if any(v != 1 for v in counts.values()):
                    raise ValueError(f"expected one averaged row per object in {split}")

            variants = np.asarray([objects[i].rsplit("_", 1)[1] for i in obj], dtype="U2")
            blocks.append({
                "f_g": f_g.astype(np.float32, copy=False),
                "object_index": obj,
                "object_id": objects[obj],
                "category_index": cat,
                "category_id": categories[cat],
                "variant": variants,
                "split": np.full(len(obj), split, dtype="U5"),
                "representation": source,
                "repeat_index": repeat_index,
                "repetitions_used": repetitions_used,
                "subject_id": np.full(len(obj), args.subject, dtype="U16"),
                "point_cloud_row": obj,
            })

    names = tuple(blocks[0])
    flat = {name: np.concatenate([block[name] for block in blocks]) for name in names}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **flat)
    manifest = {
        "format": "n3d_f_g_labeled_cache_v1",
        "embedding_representation": "f_g: upstream geometry feature returned first by encoder forward()",
        "rows": int(len(flat["f_g"])),
        "embedding_shape": list(flat["f_g"].shape),
        "split_counts": {s: int((flat["split"] == s).sum()) for s in ("train", "val", "test")},
        "representation_counts": {r: int((flat["representation"] == r).sum())
                                  for r in ("mean_over_repetitions", "individual_trial")},
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "encoder_export": str(args.embeddings.resolve()),
        "objects_metadata": str(args.objects.resolve()),
        "point_cloud_target": "geometry_point_cloud_simple.npy; point_cloud_row indexes its first axis",
        "fields": list(names),
        "repeat_index_note": "0-based ordinal within object for individual trials; -1 for averaged rows",
        "repetitions_used_note": "number of raw EEG repetitions averaged or available for the individual-trial row",
    }
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {args.output} with {len(flat['f_g'])} rows")
    print(f"wrote {args.manifest}")


if __name__ == "__main__":
    main()
