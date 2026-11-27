"""Reproducible full frozen-EEG to K=3 cuboid experiment (one architecture/seed)."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from primitive_decoder.embeddings import EmbeddingStandardizer, load_embedding_cache
from primitive_decoder.metrics import geometry_metrics
from primitive_decoder.models import LinearCuboidDecoder, MLPCuboidDecoder
from primitive_decoder.splits import make_object_splits
from primitive_decoder.targets import load_or_fit_targets
from primitive_decoder.training import category_template_baseline, conditioning_controls, fit_decoder, render_cuboids_torch


class DecoderData(Dataset):
    def __init__(self, labels, fg, targets, clouds, rows):
        self.labels, self.fg, self.targets = tuple(labels), torch.from_numpy(fg), torch.from_numpy(targets)
        self.points = torch.from_numpy(np.stack([clouds[rows[label], ::16, :3] for label in labels]).astype(np.float32))

    def __len__(self): return len(self.labels)

    def __getitem__(self, index):
        return {"fg": self.fg[index], "tokens": self.targets[index], "points": self.points[index]}


def category(label): return label.split("_", 1)[1].rsplit("_", 1)[0]


def evaluate(name, tokens, labels, clouds, rows):
    rendered = render_cuboids_torch(tokens).detach().cpu().numpy()
    return [{"method": name, "label": label, **geometry_metrics(prediction, np.asarray(clouds[rows[label], :, :3]))}
            for label, prediction in zip(labels, rendered)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--architecture", choices=("linear", "mlp"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--phase", choices=("train", "evaluate"), default="train")
    ap.add_argument("--patience", type=int, default=8, help="Logged validation checks without improvement before stop.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    root, data = args.root.resolve(), args.root.resolve() / "drive/data/neuro-3d"
    output = root / "drive/runs/primitive_decoder" / args.run
    if output.exists(): raise FileExistsError(f"Refusing to overwrite {output}")
    output.mkdir(parents=True)
    labels = np.asarray(json.loads((data / "packed/objects.json").read_text())["objects"], dtype=str)
    split = make_object_splits(labels.tolist())
    cache = root / "drive/runs/enc_sub01/f_g_labeled_cache.npz"
    archive = root / "drive/runs/primitive_decoder/k3_cuboids_all/fitted_cuboids.npz"
    by_target = load_or_fit_targets(archive, data_root=data, labels=sorted(labels.tolist())).by_label()
    clouds = np.load(data / "packed/geometry_point_cloud_simple.npy", mmap_mode="r")
    rows = {label: i for i, label in enumerate(labels)}
    train_fg = load_embedding_cache(cache, list(split.train)); normalizer = EmbeddingStandardizer.fit(train_fg)
    def dataset(names):
        return DecoderData(names, normalizer.transform(load_embedding_cache(cache, list(names))),
                           np.stack([by_target[label] for label in names]), clouds, rows)
    train, validation, test = (dataset(names) for names in (split.train, split.validation, split.test))
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, batch_size=16, shuffle=True, generator=generator)
    val_loader = DataLoader(validation, batch_size=16)
    model = (LinearCuboidDecoder() if args.architecture == "linear" else MLPCuboidDecoder()).to(args.device)
    result = fit_decoder(model, train_loader, val_loader, steps=args.steps, seed=args.seed, device=args.device)
    model.load_state_dict(result.state_dict); model.eval()
    best = min(result.history, key=lambda row: row["validation_loss"])
    torch.save({"state_dict": result.state_dict, "architecture": args.architecture, "seed": args.seed}, output / "best.pt")
    with (output / "history.json").open("w") as stream: json.dump(result.history, stream, indent=2)
    (output / "manifest.json").write_text(json.dumps({"architecture": args.architecture, "seed": args.seed,
        "phase": args.phase, "steps": args.steps, "device": args.device, "selected_validation": best,
        "split": {k: list(v) for k, v in split.__dict__.items()}, "cache": str(cache), "target_archive": str(archive),
        "loss_weights": {"parameter": 1, "chamfer": 1, "center": 1, "extent": 1, "rotation": .1}}, indent=2))
    if args.phase == "train": return
    with torch.no_grad():
        test_tokens = model(test.fg.to(args.device))
        records = evaluate("correct_eeg", test_tokens, test.labels, clouds, rows)
        if args.architecture == "mlp":
            controls = conditioning_controls(model, test.fg.to(args.device), seed=args.seed)
            for condition, predicted in controls.items():
                if condition != "normal": records += evaluate(condition, predicted, test.labels, clouds, rows)
        template = category_template_baseline(train.targets.to(args.device), np.asarray([category(x) for x in train.labels]),
                                              [category(x) for x in test.labels])
        records += evaluate("category_template", template, test.labels, clouds, rows)
    with (output / "test_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)


if __name__ == "__main__": main()
