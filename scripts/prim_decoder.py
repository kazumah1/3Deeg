"""CLIP -> K oriented cuboids: does a 12K-number structured output keep the object identity that point diffusion keeps?

Step A of the primitive-decoder study: true CLIP input, so this is the output representation's ceiling, not an EEG
result. Builds on the teammate scaffold `primitive_decoder/` (branch claude/goofy-mcclintock-058762): same cuboid token
[center(3), log half-extent(3), rotation-6D(6)] and rendered-Chamfer training, but conditioned on the 1024-D CLIP-video
vector our diffusion decoders use, trained on all 504 training objects, and scored with the project harness.

Trained with rendered Chamfer only (the union of K boxes is permutation-invariant, so no Hungarian matching is needed).
Output bias initialised at the mean oracle fit of the training objects (components sorted by volume).

Compared on the same 144 test objects, same 2048-point subsamples, same `n3d.identify` scores:
  oracle_fit      K cuboids fitted to the true shape (k-means + PCA box): the representation's ceiling
  prim_mlp        CLIP -> K cuboids, MLP, per seed
  prim_shuffled   the same model fed test CLIP shuffled across objects (conditioning control)
  clip_retrieval  the training shape whose CLIP is nearest (retrieval baseline)
  cat_medoid      true category's training medoid (category-only floor; uses the label)
  diffusion       existing true-CLIP diffusion predictions (pred_test_k5_s100.npz of the bench runs)

python scripts/prim_decoder.py --K 1 3 8 --out ~/3deeg-runs/prim_clip
python scripts/prim_decoder.py --input ~/3deeg-runs/lf3t/lf.npz ...   (step B: EEG readout instead of true CLIP)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from n3d import config
from n3d.data import pc_norm
from n3d.identify import cd_matrix, identify

NPT = 2048


# ------------------------------------------------------------------ geometry
def kmeans(xyz, k, iters=100):
    C = [xyz[np.argmax(((xyz - xyz.mean(0)) ** 2).sum(1))]]
    near = ((xyz - C[0]) ** 2).sum(1)
    for _ in range(1, k):
        C.append(xyz[np.argmax(near)]); near = np.minimum(near, ((xyz - C[-1]) ** 2).sum(1))
    C = np.stack(C)
    for _ in range(iters):
        a = ((xyz[:, None] - C[None]) ** 2).sum(2).argmin(1)
        new = np.stack([xyz[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
        if np.abs(new - C).max() < 1e-8:
            break
        C = new
    return a


def obb(xyz):
    """PCA-oriented bounding box -> center (3,), axes (3,3) columns, half extents (3,)."""
    c = xyz.mean(0)
    if len(xyz) < 4:
        return c, np.eye(3), np.full(3, 1e-3)
    _, R = np.linalg.eigh(np.cov((xyz - c).T))
    R = R[:, ::-1].copy()
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    loc = (xyz - c) @ R
    lo, hi = loc.min(0), loc.max(0)
    return c + R @ ((lo + hi) / 2), R, np.maximum((hi - lo) / 2, 1e-3)


def fit_tokens(xyz, k):
    a = kmeans(xyz, k)
    rows = []
    for j in range(k):
        c, R, h = obb(xyz[a == j])
        rows.append(np.concatenate([c, np.log(h), R[:, 0], R[:, 1]]))
    rows.sort(key=lambda r: -np.exp(r[3:6]).prod())
    return np.array(rows, np.float32)


def rot6d(x):  # (..., 6) -> (..., 3, 3), columns
    a1, a2 = x[..., :3], x[..., 3:6]
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    b2 = torch.nn.functional.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack([b1, b2, torch.cross(b1, b2, dim=-1)], -1)


def unit_surface(n, seed=0):
    """n points on the [-1,1]^3 cube surface, equal per face (deterministic)."""
    g = np.random.default_rng(seed)
    f = np.arange(n) % 6
    p = g.uniform(-1, 1, (n, 3))
    p[np.arange(n), f // 2] = np.where(f % 2, 1.0, -1.0)
    return torch.tensor(p, dtype=torch.float32)


def render(tok, base):
    """tok (B,K,12), base (m,3) -> (B, K*m, 3)."""
    loc = base[None, None] * tok[..., 3:6].exp()[:, :, None]
    world = tok[..., None, :3] + loc @ rot6d(tok[..., 6:]).transpose(-1, -2)
    return world.reshape(len(tok), -1, 3)


def render_eval(tok, n=NPT, seed=0):
    """Area-proportional surface samples of the union, numpy (B,n,3)."""
    g = np.random.default_rng(seed)
    out = []
    for t in tok:
        h = np.exp(t[:, 3:6])
        area = 8 * (h[:, 0] * h[:, 1] + h[:, 1] * h[:, 2] + h[:, 0] * h[:, 2])
        comp = g.choice(len(t), n, p=area / area.sum())
        hh = h[comp]
        fa = np.array([h[:, 1] * h[:, 2], h[:, 1] * h[:, 2], h[:, 0] * h[:, 2], h[:, 0] * h[:, 2], h[:, 0] * h[:, 1], h[:, 0] * h[:, 1]]).T[comp]
        cf = np.cumsum(fa / fa.sum(1, keepdims=True), 1)
        face = np.minimum((g.random(n)[:, None] > cf).sum(1), 5)
        p = g.uniform(-1, 1, (n, 3))
        p[np.arange(n), face // 2] = np.where(face % 2, 1.0, -1.0)
        R = rot6d(torch.tensor(t[:, 6:])).numpy()[comp]
        out.append(t[comp, :3] + np.einsum("nij,nj->ni", R, p * hh))
    return np.stack(out).astype(np.float32)


# ------------------------------------------------------------------ data + scoring
def load_objects(root):
    packed = Path(root) / "packed"
    meta = json.loads((packed / "objects.json").read_text())
    objs, cats = meta["objects"], meta["categories"]
    obj_cat = np.array([cats.index(n.rsplit("_", 1)[0]) for n in objs])
    var = np.array([n.rsplit("_", 1)[1] for n in objs])
    geo = np.load(packed / "geometry_point_cloud_simple.npy", mmap_mode="r")
    pts = np.stack([pc_norm(np.asarray(g[:, :3], np.float64)) for g in geo]).astype(np.float32)
    clip = np.load(packed / "clip_video.npy").astype(np.float32)
    sp = {k: np.flatnonzero(np.isin(var, v)) for k, v in config.SPLITS["ours"].items()}
    return pts, clip, obj_cat, sp


def score(pred, G, cats, dev):
    """pred (N,S,n,3) or (N,n,3); G (N,NPT,3). Mean over samples of identify + CD to own GT."""
    pred = pred if pred.ndim == 4 else pred[:, None]
    rng = np.random.default_rng(0)
    hits, cds = {k: [] for k in ("rank", "top5", "cat", "within", "across")}, []
    Gt = torch.from_numpy(G).to(dev)
    for s in range(pred.shape[1]):
        P = pred[:, s]
        if P.shape[1] != NPT:
            P = P[:, np.random.default_rng(1).choice(P.shape[1], NPT, replace=False)]
        D = cd_matrix(torch.from_numpy(np.ascontiguousarray(P)).float().to(dev), Gt).cpu().numpy()
        cds.append(np.diag(D))
        h = identify(D, cats, np.random.default_rng(0))
        for k in hits:
            hits[k].append(h[k])
    out = {"cd": float(np.mean(cds)), "mean_rank": float(np.mean(hits["rank"]))}
    for k in ("top5", "cat", "within", "across"):
        out[k] = float(np.mean(np.concatenate(hits[k])))
    return out


def train(Xtr, Ptr, Xva, Pva, K, init, seed, steps, dev, lr=1e-3, width=512):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(Xtr.shape[1], width), torch.nn.GELU(), torch.nn.LayerNorm(width),
                              torch.nn.Linear(width, width), torch.nn.GELU(), torch.nn.Linear(width, K * 12)).to(dev)
    with torch.no_grad():
        net[-1].weight.mul_(0.1); net[-1].bias.copy_(torch.tensor(init.reshape(-1)))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    base = unit_surface(max(64, 1024 // K)).to(dev)
    Xtr, Xva = torch.tensor(Xtr, device=dev), torch.tensor(Xva, device=dev)
    Ptr, Pva = torch.tensor(Ptr, device=dev), torch.tensor(Pva[:, np.random.default_rng(4).choice(Pva.shape[1], 1024, replace=False)], device=dev)
    g = torch.Generator().manual_seed(seed)
    cham = lambda a, b: (lambda d: d.amin(2).mean(1) + d.amin(1).mean(1))(torch.cdist(a, b) ** 2)
    best, state, hist = 1e9, None, []
    for step in range(1, steps + 1):
        net.train()
        i = torch.randint(len(Xtr), (64,), generator=g)
        j = torch.randint(Ptr.shape[1], (1024,), generator=g)
        loss = cham(render(net(Xtr[i]).view(-1, K, 12), base), Ptr[i][:, j]).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 100 == 0 or step == steps:
            net.eval()
            with torch.no_grad():
                v = float(cham(render(net(Xva).view(-1, K, 12), base), Pva).mean())
            hist.append((step, float(loss.detach()), v))
            if v < best:
                best, state = v, {k: t.detach().clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state); net.eval()
    return net, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, nargs="+", default=[1, 3, 8])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--input", default="true", help="'true' CLIP, or an npz with clip (144,D) for the test objects (obj)")
    ap.add_argument("--cond", default="clip", help="conditioning space: 'clip' or a (720, D) .npy code (scripts/geo_code.py); "
                    "the nets are trained on its true values, retrieval runs in it")
    ap.add_argument("--nulls", nargs="*", default=[], help="null readout npz files (same format as --input), scored through the same nets")
    ap.add_argument("--train-table", default=None, help="(n_objects, D) .npy of noisy inputs (late_fusion.py --crossfit) "
                    "used as the nets' training/val inputs instead of true values (noise-aware); targets unchanged")
    ap.add_argument("--diffusion", nargs="*", default=[], help="pred_test_k5_s100.npz files to score alongside")
    ap.add_argument("--data-root", default=str(config.default_data_root()))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pts, clip, obj_cat, sp = load_objects(a.data_root)
    if a.cond != "clip":
        clip = np.load(a.cond).astype(np.float32); assert len(clip) == len(pts)
    tr, va, te = sp["train"], sp["val"], sp["test"]
    G = pts[te][:, np.random.default_rng(2).choice(pts.shape[1], NPT, replace=False)]
    cats = obj_cat[te]
    mu, sd = clip[tr].mean(0), clip[tr].std(0) + 1e-6
    Xte = clip[te]
    Xin = clip if a.train_table is None else np.load(a.train_table).astype(np.float32)
    assert Xin.shape == clip.shape
    if a.input != "true":
        z = np.load(a.input); assert (z["obj"] == te).all(); Xte = z["clip"]
    z = lambda X: ((X - mu) / sd).astype(np.float32)
    Xnull = []
    for f in a.nulls:
        q = np.load(f); assert (q["obj"] == te).all(); Xnull.append(q["clip"])
    LOWER = {"cd", "mean_rank"}

    def null_summary(real, nulls):  # nulls: list of score dicts
        o = {}
        for m in real:
            v = np.array([n[m] for n in nulls]); worse = (v <= real[m]) if m in LOWER else (v >= real[m])
            o[m] = {"real": real[m], "null_mean": float(v.mean()), "null_sd": float(v.std()),
                    "best_null": float(v.min() if m in LOWER else v.max()), "p": float((1 + worse.sum()) / (1 + len(v)))}
        return o
    res = {"input": a.input, "n_test": int(len(te)), "rows": {}}
    rows = res["rows"]
    log = lambda k, r: (rows.__setitem__(k, r), print(k, json.dumps({m: round(v, 4) for m, v in r.items()}), flush=True),
                        json.dump(res, open(out / "prim_decoder.json", "w"), indent=1))

    # baselines that do not depend on K
    nn = tr[np.argmax((clip[te] / np.linalg.norm(clip[te], axis=1, keepdims=True)) @ (clip[tr] / np.linalg.norm(clip[tr], axis=1, keepdims=True)).T, 1)] \
        if a.input == "true" else tr[np.argmax((Xte - Xte.mean(0)) @ (clip[tr] - clip[tr].mean(0)).T / np.outer(np.linalg.norm(Xte - Xte.mean(0), axis=1), np.linalg.norm(clip[tr] - clip[tr].mean(0), axis=1)), 1)]
    sub = lambda P: P[:, np.random.default_rng(3).choice(P.shape[1], NPT, replace=False)]
    log("clip_retrieval", score(sub(pts[nn]), G, cats, dev))
    retr = lambda X: tr[np.argmax((X - X.mean(0)) @ (clip[tr] - clip[tr].mean(0)).T / np.outer(np.linalg.norm(X - X.mean(0), axis=1), np.linalg.norm(clip[tr] - clip[tr].mean(0), axis=1)), 1)]
    if Xnull:
        res["nulls_retrieval"] = null_summary(rows["clip_retrieval"], [score(sub(pts[retr(X)]), G, cats, dev) for X in Xnull])
    med = {}
    for c in np.unique(cats):
        m = tr[obj_cat[tr] == c]
        Pm = torch.from_numpy(sub(pts[m])).to(dev)
        med[c] = m[int(cd_matrix(Pm, Pm).cpu().numpy().sum(1).argmin())]
    log("cat_medoid", score(sub(pts[np.array([med[c] for c in cats])]), G, cats, dev))
    for f in a.diffusion:
        d = np.load(f)
        assert (d["obj"] == te).all()
        log(f"diffusion:{Path(f).parent.name}", score(d["pred"], G, cats, dev))

    for K in a.K:
        cache = out / f"fit_k{K}.npy"
        if cache.exists():
            T = np.load(cache)
        else:
            T = np.stack([fit_tokens(p[::2].astype(np.float64), K) for p in pts]); np.save(cache, T)
        log(f"oracle_fit_k{K}", score(render_eval(T[te]), G, cats, dev))
        per, shuf, nper = [], [], [[] for _ in Xnull]
        for s in a.seeds:
            net, hist = train(z(Xin[tr]), pts[tr], z(Xin[va]), pts[va], K, T[tr].mean(0), s, a.steps, dev)
            with torch.no_grad():
                tok = net(torch.tensor(z(Xte), device=dev)).view(-1, K, 12).cpu().numpy()
                tsh = net(torch.tensor(z(Xte[np.random.default_rng(s).permutation(len(te))]), device=dev)).view(-1, K, 12).cpu().numpy()
                tnull = [net(torch.tensor(z(X), device=dev)).view(-1, K, 12).cpu().numpy() for X in Xnull]
            np.savez(out / f"prim_k{K}_s{s}.npz", tokens=tok, obj=te, hist=np.array(hist))
            torch.save(net.state_dict(), out / f"prim_k{K}_s{s}.pt")
            for i, t in enumerate(tnull):
                nper[i].append(score(render_eval(t), G, cats, dev))
            per.append(score(render_eval(tok), G, cats, dev)); shuf.append(score(render_eval(tsh), G, cats, dev))
            print(f"  K{K} seed{s} best val {min(h[2] for h in hist):.4f}", json.dumps(per[-1]), flush=True)
        mean = lambda L: {m: float(np.mean([r[m] for r in L])) for m in L[0]} | {m + "_sd": float(np.std([r[m] for r in L])) for m in L[0]}
        log(f"prim_mlp_k{K}", mean(per)); log(f"prim_shuffled_k{K}", mean(shuf))
        if Xnull:  # seed-averaged score per null readout vs seed-averaged real
            mreal = {m: v for m, v in rows[f"prim_mlp_k{K}"].items() if not m.endswith("_sd")}
            res.setdefault("nulls", {})[f"prim_mlp_k{K}"] = ns = null_summary(mreal, [{m: float(np.mean([r[m] for r in L])) for m in L[0]} for L in nper])
            print(f"  K{K} vs {len(Xnull)} nulls", json.dumps({m: [round(v["null_mean"], 4), round(v["p"], 4)] for m, v in ns.items()}), flush=True)
            json.dump(res, open(out / "prim_decoder.json", "w"), indent=1)


if __name__ == "__main__":
    main()
