"""Train, evaluate and probe the upstream Neuro-3D EEG encoder.

Training is a faithful port of classification/retri_shape_color.py:
  AdamW(lr 1e-3, wd 5e-4), OneCycle(pct_start 2/epochs, final_div 1e4), batch 128, 200 epochs,
  loss = 0.99*10*MSE + 0.01*10*CLIP-contrastive + 0.1*(shape CE + weighted colour CE),
  both heads aligned to the CLIP *video* feature of the viewed object.
Differences, on purpose:
  * checkpoints are selected on a validation split (variant 07), not on test;
  * training resumes from Drive after a Colab disconnect;
  * every metric is written to metrics.jsonl.

    python -m n3d.encoder train --run enc_sub01
    python -m n3d.encoder train --run enc_tiny --tiny          # overfit check, ~1 min on GPU
    python -m n3d.encoder diagnose --run enc_sub01             # failure-point tests
    python -m n3d.encoder embed --run enc_sub01                # cache f_g / f_a for downstream
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import config
from .data import EEG3D, Bundle, load_bundle, make_splits
from .ckpt import atomic_save, load_resume, log_line, save_resume, save_snapshot
from .upstream import build_encoder


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(_):
    """Give each DataLoader worker its own augmentation stream (otherwise every worker
    copies the dataset's generator and draws identical noise)."""
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % 2**32)


def rng_state() -> dict:
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(ck: dict) -> None:
    """Restore RNG streams. torch.load(map_location='cuda') moves the saved CPU byte tensors to
    the GPU, but set_rng_state only accepts CPU ByteTensors, so bring them back first. A
    failure here only affects which random numbers come next, so warn instead of crashing."""
    r = ck.get("rng")
    if not r:
        return
    try:
        torch.set_rng_state(r["torch"].cpu().to(torch.uint8))
        np.random.set_state(r["numpy"])
        random.setstate(r["python"])
        if r.get("cuda") and torch.cuda.is_available() and len(r["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in r["cuda"]])
    except Exception as e:
        print(f"warning: could not restore RNG state ({type(e).__name__}: {e}); continuing with fresh RNG")


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


ZERO_STREAM = {"dyn_scale": 1.0, "stat_scale": 1.0}  # set by --zero-stream for single-stream encoders


def forward(model, batch, dev, dyn_scale=None, stat_scale=None):
    dyn_scale = ZERO_STREAM["dyn_scale"] if dyn_scale is None else dyn_scale
    stat_scale = ZERO_STREAM["stat_scale"] if stat_scale is None else stat_scale
    dyn = batch["dyn"].to(dev).float() * dyn_scale
    stat = batch["stat"].to(dev).float() * stat_scale
    f_g, shape_logits, f_a, color_logits = model(dyn, stat)
    return f_g, shape_logits, f_a, color_logits


def loss_fn(model, out, batch, dev, color_w):
    f_g, shape_logits, f_a, color_logits = out
    clip = batch["clip"].to(dev).float()
    scale = model.logit_scale
    contrastive = model.loss_func(f_g, clip, scale) + model.loss_func(f_a, clip, scale)
    regress = F.mse_loss(f_a, clip) + F.mse_loss(f_g, clip)
    cls = F.cross_entropy(color_logits, batch["color"].to(dev), weight=color_w) + \
        F.cross_entropy(shape_logits, batch["cat"].to(dev))
    loss = 0.99 * regress * 10 + 0.01 * contrastive * 10 + cls * 0.1
    return loss, {"regress": regress.item(), "contrastive": contrastive.item(), "cls": cls.item()}


@torch.no_grad()
def embed(model, ds: EEG3D, dev, batch_size=256, **scales) -> dict:
    model.eval()
    keys = ("f_g", "shape_logits", "f_a", "color_logits")  # order returned by the upstream model
    acc = {k: [] for k in keys} | {"obj": [], "cat": [], "color": [], "sub": []}
    for batch in DataLoader(ds, batch_size=batch_size, shuffle=False):
        for k, v in zip(keys, forward(model, batch, dev, **scales)):
            acc[k].append(v.float().cpu())
        for k in ("obj", "cat", "color", "sub"):
            acc[k].append(torch.as_tensor(batch[k]))
    return {k: torch.cat(v).numpy() for k, v in acc.items()}


def topk(logits: np.ndarray, target: np.ndarray, k: int) -> float:
    return float((np.argsort(-logits, axis=1)[:, :k] == target[:, None]).any(axis=1).mean())


def score(e: dict, b: Bundle, eval_objs: np.ndarray, scale: float = 1.0) -> dict:
    """Classification and retrieval metrics on one split.

    retr_cat_top1 is upstream's 'retrieval accuracy': f_g vs the CLIP video feature of
    the first evaluation object of each category (72-way). retr_inst_* is harder: f_g
    vs the CLIP features of every evaluation object (N-way over held-out instances).
    """
    out = {
        "n": int(len(e["obj"])),
        "shape_top1": topk(e["shape_logits"], e["cat"], 1),
        "shape_top5": topk(e["shape_logits"], e["cat"], 5),
        "color_top1": topk(e["color_logits"], e["color"], 1),
    }
    first = {}
    for o in eval_objs:
        first.setdefault(int(b.obj_cat[o]), int(o))
    cats = np.array(sorted(first))
    cand = b.clip_video[[first[c] for c in cats]]
    logits = scale * e["f_g"] @ cand.T
    out["retr_cat_top1"] = float((cats[logits.argmax(1)] == e["cat"]).mean())
    top5 = cats[np.argsort(-logits, 1)[:, :5]]
    out["retr_cat_top5"] = float((top5 == e["cat"][:, None]).any(axis=1).mean())
    inst_logits = e["f_g"] @ b.clip_video[eval_objs].T
    pos = np.array([np.flatnonzero(eval_objs == o)[0] for o in e["obj"]])
    out["retr_inst_top1"] = topk(inst_logits, pos, 1)
    out["retr_inst_top5"] = topk(inst_logits, pos, 5)
    out["chance_shape_top1"] = 1.0 / len(cats)
    out["chance_inst_top1"] = 1.0 / len(eval_objs)
    lg = e["shape_logits"] - e["shape_logits"].max(1, keepdims=True)
    logp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
    out["shape_nll"] = float(-logp[np.arange(len(e["cat"])), e["cat"]].mean())
    out |= significance(out, n_classes=e["shape_logits"].shape[1])
    return out


def significance(m: dict, n_classes: int) -> dict:
    """One-sided exact binomial p-values against uniform guessing over all head classes.
    With 144 test objects one object is 0.7 points, so small differences are noise."""
    from scipy.stats import binomtest
    n = m["n"]
    return {f"p_{k}": float(binomtest(round(m[k] * n), n, kk / n_classes, alternative="greater").pvalue)
            for k, kk in (("shape_top1", 1), ("shape_top5", 5))}


def run_dir(run: str) -> Path:
    p = config.default_runs_root() / run
    p.mkdir(parents=True, exist_ok=True)
    return p


def common_args(ap: argparse.ArgumentParser):
    ap.add_argument("--run", required=True, help="run name; outputs go to <runs-root>/<run>")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--participants", nargs="+", default=["sub01"])
    ap.add_argument("--geometry", default="point_cloud_simple")
    ap.add_argument("--split", default="ours", choices=list(config.SPLITS))
    ap.add_argument("--tiny", action="store_true", help="4 categories; overfit / smoke test")
    ap.add_argument("--seed", type=int, default=0)


def setup(args):
    b = load_bundle(args.data_root, tuple(args.participants), args.geometry)
    cats = [0, 14, 26, 51] if args.tiny else None  # airplane, chair, guitar, ring
    return b, make_splits(b, args.split, categories=cats)


def train(args):
    if args.zero_stream != "none":
        ZERO_STREAM[f"{args.zero_stream}_scale"] = 0.0
    set_seed(args.seed)
    dev, out_dir = device(), run_dir(args.run)
    b, splits = setup(args)
    if args.shuffle_train:  # permutation null: each train object's EEG trials relabelled as another train object
        tr = np.asarray(splits["train"])
        m = dict(zip(tr.tolist(), tr[np.random.default_rng(args.seed + 999).permutation(len(tr))].tolist()))
        b.trial_obj = np.array([m.get(int(o), int(o)) for o in b.trial_obj])
    (out_dir / "config.json").write_text(json.dumps(vars(args) | {"splits": {k: len(v) for k, v in splits.items()}},
                                                    indent=1, default=str))
    train_ds = EEG3D(b, splits["train"], train=True, seed=args.seed)
    sel_name = "val" if len(splits["val"]) else "test"
    sel_ds = EEG3D(b, splits[sel_name], train=False)
    test_ds = EEG3D(b, splits["test"], train=False)
    bs = min(args.batch_size, len(train_ds))
    loader = DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=True, num_workers=2,
                        persistent_workers=True, worker_init_fn=seed_worker)

    model = build_encoder().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=(args.epochs + 5) * len(loader),
                                                final_div_factor=10000, pct_start=min(0.3, 2 / args.epochs))
    color_w = torch.tensor(config.COLOR_CLASS_WEIGHTS, device=dev)
    lower_better = args.select.endswith("nll")
    start, best = 0, (float("inf") if lower_better else -1.0)
    better = (lambda a, b_: a < b_) if lower_better else (lambda a, b_: a > b_)
    train_eval_ds = EEG3D(b, splits["train"], train=False)  # repeats averaged, no augmentation
    if args.restart and (out_dir / "metrics.jsonl").exists():
        (out_dir / "metrics.jsonl").rename(out_dir / f"metrics.{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    ck = None if args.restart else load_resume(out_dir, dev)
    if ck is None and not args.restart and args.resume_from is not None:
        source = Path(args.resume_from)
        if not source.is_file():
            raise SystemExit(f"resume checkpoint does not exist: {source}")
        ck = torch.load(source, map_location=dev, weights_only=False)
        print(f"resuming from explicit checkpoint {source}")
    if ck is not None:
        if ck.get("epochs", args.epochs) != args.epochs:
            raise SystemExit(f"last.pt was trained with --epochs {ck['epochs']}; resume with the same value "
                             "(the OneCycle schedule depends on it) or pass --restart")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck["best"]
        restore_rng(ck)
        print(f"resumed at epoch {start} (best {sel_name} {args.select} {best:.4f})")

    stop = args.epochs if args.additional_epochs is None else min(args.epochs, start + args.additional_epochs)
    if stop <= start:
        raise SystemExit(f"no epochs to run: resume starts at {start}, stop is {stop}")
    log = out_dir / "metrics.jsonl"
    for epoch in range(start, stop):
        model.train()
        t0, parts, n = time.time(), {}, 0
        for batch in loader:
            loss, p = loss_fn(model, forward(model, batch, dev), batch, dev, color_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            n += 1
            for k, v in (p | {"loss": loss.item()}).items():
                parts[k] = parts.get(k, 0) + v
        rec = {"epoch": epoch, "sec": round(time.time() - t0, 1), "lr": sched.get_last_lr()[0]}
        rec |= {f"train_{k}": v / n for k, v in parts.items()}
        if epoch % args.eval_every == 0 or epoch == args.epochs - 1:
            scale = model.logit_scale.item()  # upstream multiplies by logit_scale directly (no exp)
            sel = score(embed(model, sel_ds, dev), b, splits[sel_name], scale)
            rec |= {f"{sel_name}_{k}": v for k, v in sel.items()}
            if args.eval_test and sel_name != "test":
                rec |= {f"test_{k}": v for k, v in score(embed(model, test_ds, dev), b, splits["test"], scale).items()}
            tr = score(embed(model, train_eval_ds, dev), b, splits["train"], scale)
            rec |= {f"trainset_{k}": tr[k] for k in ("shape_top1", "shape_top5", "retr_cat_top1", "shape_nll")}
            if better(sel[args.select], best):
                best = sel[args.select]
                atomic_save({"model": model.state_dict(), "epoch": epoch, "metrics": rec}, out_dir / args.best_name)
                rec["saved_best"] = True
            print(f"ep {epoch:3d} loss {rec['train_loss']:.3f} | trainset shape@1 {tr['shape_top1']:.3f} | "
                  f"{sel_name} shape@1 {sel['shape_top1']:.3f} @5 {sel['shape_top5']:.3f} nll {sel['shape_nll']:.3f} "
                  f"retr@1 {sel['retr_cat_top1']:.3f} | {rec['sec']}s")
        log_line(log, rec)
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                 "epoch": epoch, "best": best, "epochs": args.epochs, "rng": rng_state()}
        save_resume(state, out_dir)
        if (epoch + 1) % args.snapshot_every == 0 or epoch == stop - 1:
            save_snapshot(state, out_dir, f"epoch{epoch + 1:04d}.pt", keep=args.keep_snapshots)
    print(f"done through epoch {stop - 1}. best {sel_name} {args.select} = {best:.4f}; checkpoints in {out_dir}")


def evaluate(args):
    """Evaluate one frozen checkpoint once on a requested split and write the metrics."""
    dev = device()
    b, splits = setup(args)
    objs = splits[args.eval_split]
    model = load_trained(args.run, dev, args.ckpt)
    metrics = score(embed(model, EEG3D(b, objs, train=False), dev), b, objs, model.logit_scale.item())
    path = run_dir(args.run) / args.output_name
    path.write_text(json.dumps({"checkpoint": args.ckpt, "split": args.eval_split, "metrics": metrics}, indent=1) + "\n")
    print(f"wrote {path}: retr_cat_top1 {metrics['retr_cat_top1']:.4f} over {metrics['n']} objects")


def load_trained(run: str, dev, which="best.pt"):
    cfg = run_dir(run) / "config.json"
    zs = json.loads(cfg.read_text()).get("zero_stream", "none") if cfg.exists() else "none"
    if zs != "none":  # a single-stream encoder sees the same zeroed input at inference
        ZERO_STREAM[f"{zs}_scale"] = 0.0
    model = build_encoder().to(dev)
    ck = torch.load(run_dir(run) / which, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


# ----------------------------------------------------------------------------- diagnostics
def shape_descriptor(xyz: np.ndarray, rng, bins=16, pairs=20000) -> np.ndarray:
    """Rotation-invariant geometry summary: sorted PCA variances + D2 distance histogram."""
    c = xyz - xyz.mean(0)
    ev = np.sort(np.linalg.eigvalsh(np.cov(c.T)))[::-1]
    i, j = rng.integers(0, len(xyz), (2, pairs))
    h, _ = np.histogram(np.linalg.norm(xyz[i] - xyz[j], axis=1), bins=bins, range=(0, 2), density=True)
    return np.concatenate([ev / ev.sum(), h / bins])


def within_category_probe(b: Bundle, e_train: dict, e_test: dict, alpha=10.0) -> dict:
    """Does f_g carry instance geometry beyond category?

    Subtract each category's mean from both embeddings and shape descriptors (category means
    estimated on training objects), fit ridge on training residuals, report R^2 on test
    residuals. R^2 near 0 = no within-category shape information is linearly available.
    """
    from numpy.linalg import solve
    rng = np.random.default_rng(0)
    desc = {o: shape_descriptor(b.points[o], rng) for o in np.unique(np.concatenate([e_train["obj"], e_test["obj"]]))}

    def residual(e, mx, my):
        X = np.stack([e["f_g"][i] - mx[e["cat"][i]] for i in range(len(e["obj"]))])
        Y = np.stack([desc[e["obj"][i]] - my[e["cat"][i]] for i in range(len(e["obj"]))])
        return X, Y

    cats = np.unique(e_train["cat"])
    mx = {c: e_train["f_g"][e_train["cat"] == c].mean(0) for c in cats}
    my = {c: np.mean([desc[o] for o in np.unique(e_train["obj"][e_train["cat"] == c])], 0) for c in cats}
    Xtr, Ytr = residual(e_train, mx, my)
    Xte, Yte = residual(e_test, mx, my)
    W = solve(Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1]), Xtr.T @ Ytr)
    pred = Xte @ W
    r2 = 1 - ((Yte - pred) ** 2).sum() / ((Yte - Yte.mean(0)) ** 2).sum()
    # permutation null: same fit with shuffled training targets
    null = []
    for s in range(20):
        Wp = solve(Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1]), Xtr.T @ Ytr[np.random.default_rng(s).permutation(len(Ytr))])
        p = Xte @ Wp
        null.append(1 - ((Yte - p) ** 2).sum() / ((Yte - Yte.mean(0)) ** 2).sum())
    return {"probe_r2": float(r2), "probe_null_r2_mean": float(np.mean(null)), "probe_null_r2_max": float(np.max(null))}


def sibling_2afc(b: Bundle, e: dict) -> float:
    """Within-category 2-way: is f_g closer to its own object's CLIP feature than to a sibling's?
    Chance 0.5. Uses every same-category pair present in the split."""
    wins = []
    for i, (o, c) in enumerate(zip(e["obj"], e["cat"])):
        sibs = [s for s in np.unique(e["obj"][e["cat"] == c]) if s != o]
        own = e["f_g"][i] @ b.clip_video[o]
        wins += [own > e["f_g"][i] @ b.clip_video[s] for s in sibs]
    return float(np.mean(wins)) if wins else float("nan")


def diagnose(args):
    dev = device()
    b, splits = setup(args)
    model = load_trained(args.run, dev, args.ckpt)
    scale = model.logit_scale.item()
    test_avg = EEG3D(b, splits["test"], train=False)
    test_trial = EEG3D(b, splits["test"], train=False, average=False)
    train_avg = EEG3D(b, splits["train"], train=False)
    res = {}

    def add(name, ds, **kw):
        res[name] = score(embed(model, ds, dev, **kw), b, splits["test"], scale)
        r = res[name]
        print(f"{name:30s} shape@1 {r['shape_top1']:.3f} (p={r['p_shape_top1']:.2g})  "
              f"shape@5 {r['shape_top5']:.3f} (p={r['p_shape_top5']:.2g})  nll {r['shape_nll']:.3f}  "
              f"retr@1 {r['retr_cat_top1']:.3f}  inst@1 {r['retr_inst_top1']:.3f}")

    print(f"chance: shape@1 {1/72:.3f}  shape@5 {5/72:.3f}  inst@1 {1/len(splits['test']):.3f}")
    add("test_repeats_averaged", test_avg)
    add("test_single_trial", test_trial)
    add("dynamic_only (static=0)", test_avg, stat_scale=0.0)
    add("static_only (dynamic=0)", test_avg, dyn_scale=0.0)
    add("no_eeg (both=0)", test_avg, dyn_scale=0.0, stat_scale=0.0)

    # mean ablation: replace one stream with the training-set mean EEG (stays in-distribution,
    # unlike zeros). If a stream matters, replacing it should cost accuracy.
    train_trials = np.flatnonzero(np.isin(b.trial_obj, splits["train"]))
    means = {"dyn": b.dyn[train_trials].mean(0), "stat": b.stat[train_trials].mean(0)}
    for stream in ("dyn", "stat"):
        ds = EEG3D(b, splits["test"], train=False)
        orig = ds._stream

        def ablate(arr, key, trial, stream=stream, orig=orig):
            target = b.dyn if stream == "dyn" else b.stat
            return means[stream].astype(np.float32).copy() if arr is target else orig(arr, key, trial)
        ds._stream = ablate
        add(f"{'dynamic' if stream == 'dyn' else 'static'}_replaced_by_mean", ds)

    # shuffled EEG: pair each object's label with another object's EEG
    e = embed(model, test_avg, dev)
    perm = np.random.default_rng(0).permutation(len(e["obj"]))
    shuf = {k: (v[perm] if k in ("f_g", "f_a", "shape_logits", "color_logits") else v) for k, v in e.items()}
    res["shuffled_eeg"] = score(shuf, b, splits["test"], scale)
    print(f"{'shuffled_eeg':28s} shape@1 {res['shuffled_eeg']['shape_top1']:.3f}  "
          f"retr@1 {res['shuffled_eeg']['retr_cat_top1']:.3f}")

    # noise robustness on the averaged test EEG
    for k in (0.25, 0.5, 1.0, 2.0):
        ds = EEG3D(b, splits["test"], train=False)
        ds.aug, ds.rng = False, np.random.default_rng(1)
        orig = ds._stream

        def noisy(arr, key, trial, k=k, orig=orig, ds=ds):
            x = orig(arr, key, trial)
            return x + ds.rng.standard_normal(x.shape).astype(np.float32) * x.std(axis=1, keepdims=True) * k
        ds._stream = noisy
        add(f"noise_{k}xstd", ds)

    res["sibling_2afc_test"] = sibling_2afc(b, e)
    print(f"within-category 2AFC (chance 0.5): {res['sibling_2afc_test']:.3f}")
    res |= within_category_probe(b, embed(model, train_avg, dev), e)
    print(f"within-category shape probe R^2 {res['probe_r2']:.3f} "
          f"(null mean {res['probe_null_r2_mean']:.3f}, max {res['probe_null_r2_max']:.3f})")
    path = run_dir(args.run) / "diagnostics.json"
    path.write_text(json.dumps(res, indent=1))
    print(f"wrote {path}")


def export(args):
    dev = device()
    b, splits = setup(args)
    model = load_trained(args.run, dev, args.ckpt)
    out = {}
    for name, objs in splits.items():
        if len(objs) == 0:
            continue
        for mode, avg in (("avg", True), ("trial", False)):
            e = embed(model, EEG3D(b, objs, train=False, average=avg), dev)
            out |= {f"{name}_{mode}_{k}": v for k, v in e.items()}
    path = run_dir(args.run) / "embeddings.npz"
    np.savez_compressed(path, **out)
    print(f"wrote {path}: {sorted(out)}")


def catprobs(args):
    """Softmax over the 72 shape logits per test object (repeats averaged), for diffusion sample --cat-probs."""
    dev = device()
    b, splits = setup(args)
    e = embed(load_trained(args.run, dev, args.ckpt), EEG3D(b, splits[args.eval_split], train=False), dev)
    lg = e["shape_logits"] - e["shape_logits"].max(1, keepdims=True)
    p = np.exp(lg); p /= p.sum(1, keepdims=True)
    path = run_dir(args.run) / f"cat_probs_{args.eval_split}.npz"
    np.savez_compressed(path, obj=e["obj"], probs=p, cat=e["cat"])
    print(f"wrote {path}: top1 {float((p.argmax(1) == e['cat']).mean()):.4f} over {len(p)} objects")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); common_args(t)
    t.add_argument("--epochs", type=int, default=200)
    t.add_argument("--batch-size", type=int, default=128)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--eval-every", type=int, default=1)
    t.add_argument("--eval-test", action="store_true",
                   help="also calculate test metrics every evaluation epoch (off by default to protect the test split)")
    t.add_argument("--restart", action="store_true", help="ignore existing checkpoints")
    t.add_argument("--shuffle-train", action="store_true",
                   help="permutation null: train on EEG paired with the wrong (train) objects")
    t.add_argument("--zero-stream", default="none", choices=["none", "dyn", "stat"],
                   help="train a single-stream encoder: 'stat' zeroes the static input (dynamic-only model)")
    t.add_argument("--select", default="shape_nll", choices=["shape_nll", "shape_top5", "shape_top1", "retr_cat_top1"],
                   help="validation metric for checkpoint selection")
    t.add_argument("--resume-from", type=Path, default=None,
                   help="full checkpoint to use when this run directory has no resumable state")
    t.add_argument("--additional-epochs", type=int, default=None,
                   help="run this many epochs after the resumed epoch, while preserving the original total schedule")
    t.add_argument("--best-name", default="best.pt",
                   help="selected-checkpoint filename within this run directory")
    t.add_argument("--snapshot-every", type=int, default=20, help="epochs between frozen full snapshots")
    t.add_argument("--keep-snapshots", type=int, default=0, help="keep only the newest N snapshots (0 = all)")
    for name in ("diagnose", "embed"):
        p = sub.add_parser(name); common_args(p)
        p.add_argument("--ckpt", default="best.pt")
    e = sub.add_parser("evaluate"); common_args(e)
    e.add_argument("--ckpt", default="best.pt")
    e.add_argument("--eval-split", default="test", choices=["val", "test"])
    e.add_argument("--output-name", default="evaluation.json")
    c = sub.add_parser("catprobs"); common_args(c)
    c.add_argument("--ckpt", default="best.pt")
    c.add_argument("--eval-split", default="test", choices=["val", "test"])
    args = ap.parse_args(argv)
    {"train": train, "evaluate": evaluate, "diagnose": diagnose, "embed": export, "catprobs": catprobs}[args.cmd](args)


if __name__ == "__main__":
    main()
