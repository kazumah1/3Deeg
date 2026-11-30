"""Build poster/3Deeg_symposium_poster.{pptx,pdf}. Every number is mapped in poster/PROVENANCE.md.

Run from the worktree root:  python poster/scripts/build_poster.py
"""
import sys
from pathlib import Path

from PIL import Image as PILImage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout import Arrow, Image, P, Rect, Text, measure, render_pdf, render_pptx  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figs"
W, H = 38.0, 48.0
M, G = 0.6, 0.5
NAVY, SLATE, RED, CALL, INK, MUTED = "#25344F", "#485F88", "#85200C", "#E6EBF2", "#1A1A1A", "#4A5568"
BODY, SMALL = 24, 21
E = []  # elements in paint order
POS = {}

# ---------------------------------------------------------------- authors and acknowledgements
EMAIL = "Corresponding author: [email placeholder]"  # Kazuma to fill in
AUTHORS = "Kazuma Hakushi, Andy Alexander Bass, Diana Petrenko, Maanika Rangi, Amanda Zhang"
ACK = ("We thank the Neuro-3D authors for releasing the EEG-3D dataset, and Neurotech@Berkeley for "
       "supporting this project.")


def add(e):
    E.append(e)
    return e


def text(x, y, w, paras):
    t = add(Text(x, y, w, paras))
    return y + measure(t)


def img(x, y, w, path, h=None):
    iw, ih = PILImage.open(path).size
    hh = w * ih / iw
    if h is not None and hh > h:  # fit by height, centre horizontally
        ww = h * iw / ih
        add(Image(x + (w - ww) / 2, y, ww, h, str(path)))
        return y + h
    add(Image(x, y, w, hh, str(path)))
    return y + hh


def header(x, y, w, title, h=0.95, size=42):
    add(Rect(x, y, w, h, fill=SLATE))
    add(Text(x, y, w, [P(title, size=size, color="#FFFFFF", align="center", font="Times New Roman")],
             valign="middle", box_h=h))
    return y + h + 0.3


def band(y, title, h=1.1):
    add(Rect(M, y, W - 2 * M, h, fill=RED))
    add(Text(M, y, W - 2 * M, [P(title, size=54, bold=True, color="#FFFFFF", align="center",
                                 font="Times New Roman")], valign="middle", box_h=h))
    return y + h + 0.3


def callout(x, y, w, title, paras, pad=0.3, fill=CALL, extra=None):
    bg = add(Rect(x, y, w, 1, fill=fill))
    yy = text(x + pad, y + pad, w - 2 * pad, [P(title, size=28, bold=True, color=INK, after=6)] + paras)
    if extra:
        yy = extra(x + pad, yy + 0.15, w - 2 * pad)
    bg.h = yy - y + pad
    return y + bg.h


def B(t, lvl=1, size=BODY, after=7, **k):
    return P(t, size=size, bullet=lvl, after=after, **k)


def node(x, y, w, h, lines, fill="#FFFFFF", line=SLATE, size=23):
    add(Rect(x, y, w, h, fill=fill, line=line, lw=3, radius=0.22))
    add(Text(x + 0.12, y, w - 0.24, [P(t, size=size, align="center", color=INK, after=1) for t in lines],
             valign="middle", box_h=h))


# ================================================================ banner
BAN_H = 5.0
add(Rect(0, 0, W, BAN_H, fill=NAVY))
add(Text(1.0, 0.25, W - 2.0, [
    P("3Deeg: Generating 3D Object Shapes from EEG with", size=76, bold=True, color="#FFFFFF", align="center",
      font="Times New Roman", after=0),
    P("Per-Person Decoders and Permutation-Null Rigor", size=76, bold=True, color="#FFFFFF", align="center",
      font="Times New Roman", after=10),
]))
add(Text(8.0, 2.75, W - 16.0, [
    P(AUTHORS, size=36, bold=True, color="#FFFFFF", align="center", after=4),
    P("Software Division, Neurotech@Berkeley  ·  Ongoing project, preliminary results", size=34, color="#FFFFFF", align="center", after=2),
    P(EMAIL, size=32, color="#FFFFFF", align="center"),
]))
img(0.45, 2.7, 7.0, FIG / "berk.png", h=2.1)
add(Image(W - 0.6 - 2.1, 2.7, 2.1, 2.1 * 387 / 388, str(FIG / "ntb.png")))

# ================================================================ row 1: abstract + literature
y0 = BAN_H + 0.45
AX, AW = M, 11.0
LX = AX + AW + G
LW = W - M - LX

y = header(AX, y0, AW, "Abstract")
ya = text(AX + 0.1, y, AW - 0.2, [
    B("**Goal:** turn the EEG of a person viewing an object into that object's 3D shape."),
    B("**Process first:** we audited the published benchmark before building on it (~85–90% of its gain over "
      "chance came from picking the epoch on test data), then fixed every choice on validation and tested every "
      "result against shuffled-label nulls run through the identical pipeline."),
    B("**Method:** one linear EEG→CLIP decoder per person, reliability-weighted late fusion, then a "
      "point-cloud diffusion model or a 3-box decoder."),
    B("**Results so far (ongoing):** the generated shape ranks the true object 39.2 / 144 for unseen objects "
      "(chance 72.5), beating all 100 nulls; the signal is category-level."),
])

y = header(LX, y0, LW, "Literature Review & Landscape")
yl = text(LX + 0.1, y, LW - 0.2, [
    B("**Decoding vision from EEG.** EEG is cheap, portable and millisecond-resolved but noisy. Recent work maps "
      "it into pretrained image-embedding spaces such as CLIP [2], e.g. NICE [7] on THINGS-EEG2 [8]."),
    B("**From images to 3D.** Neuro-3D [1] released EEG-3D (12 people, 72 categories × 10 objects, static "
      "images + rotating videos) with an EEG-conditioned 3D generator. With ~500 training objects per person, "
      "results are fragile: choose the epoch or model on test data and noise looks like signal."),
]) + 0.2
CW_TXT = 12.4


def audit_chart(x, y, w):
    return y


yy = add(Rect(LX, yl, LW, 1, fill=CALL))
yt = text(LX + 0.3, yl + 0.3, CW_TXT, [
    P("AUDIT: THE PUBLISHED NUMBER IS MOSTLY PROTOCOL", size=28, bold=True, after=6),
    P("We retrained the Neuro-3D EEG encoder (12 people × 2 seeds, 200 epochs, 72-way category). Picking "
      "the **best test epoch** gives 5.24–5.58% (paper: 5.91%); with **shuffled training labels** the same "
      "protocol still scores 3.62%. Picking the epoch on a **validation split** gives 1.97% (chance 1.39%). "
      "Pooling all 12 people into one deep encoder: 2.6%, no better than a linear readout.",
      size=BODY, after=0)])
yc = img(LX + 0.3 + CW_TXT + 0.3, yl + 0.2, LW - CW_TXT - 0.9, FIG / "chart_audit.png")
yy.h = max(yt, yc) - yl + 0.25
y1 = max(ya, yl + yy.h) + 0.4
POS["row1"] = y1
# "at a glance" tiles in the abstract column's free space (bottom-aligned with the literature box)
TILE_H = 2.0
ty0 = yl + yy.h - TILE_H
if ty0 > ya + 0.2:
    tw = (AW - 2 * 0.2) / 3
    for i, (big, small) in enumerate([("39.2/144", "3D rank of true object (chance 72.5)"),
                                      ("0.959", "CLIP 2AFC (chance 0.5)"),
                                      ("100/100", "shuffled-EEG nulls beaten")]):
        tx = AX + i * (tw + 0.2)
        add(Rect(tx, ty0, tw, TILE_H, fill=NAVY, radius=0.15))
        add(Text(tx + 0.12, ty0, tw - 0.24, [P(big, size=40, bold=True, color="#FFFFFF", align="center", after=4),
                                             P(small, size=20, color="#DCE3EE", align="center", after=0)],
                 valign="middle", box_h=TILE_H))
else:
    print("no room for glance tiles", ty0, ya)

# ================================================================ methods
y = y_meth = band(y1, "Methods")
MX, MW = M, 13.4
PX = MX + MW + G
PW = W - M - PX
y = header(MX, y_meth, MW, "Our Research Process")
ym = text(MX + 0.1, y, MW - 0.2, [
    B("**Audit before building:** retrain the published EEG-3D [1] encoder (12 people, 64 channels, "
      "72 categories × 10 objects) and ask what drives its number."),
    B("**Lock the protocol:** train 504 / validate 72 / test 144 objects; window, ridge α, fusion and epoch "
      "are chosen on validation; test is scored once."),
    B("**Predict, then test:** a scaling prediction locked before we downloaded participants 6–12 said "
      "CLIP 2AFC 0.851; we observed 0.842."),
    B("**Calibrated nulls:** shuffled targets through the identical pipeline, 10–100 refits [12], p floor "
      "1/(N+1); on pure noise, 5.0% false positives at p < .05."),
    B("**Replicate and stress-test:** second seeds and architectures, held-out participants and categories, "
      "bootstrap CIs, Bonferroni across comparisons."),
    B("**Correct ourselves:** when the data showed our channel-order guess was wrong, we re-ran the "
      "channel-based controls and withdrew two earlier conclusions.", after=0),
])

y = header(PX, y_meth, PW, "Pipeline: EEG → CLIP → 3D")
AG = 0.75
NW, NH = (PW - 3 * AG) / 4, 2.2
xs = [PX + i * (NW + AG) for i in range(4)]
labels = [["**EEG**", "12 people × 3 streams", "(image, video onset, full)"],
          ["**Per-person ridge [9]**", "36 linear maps to CLIP,", "fit on single trials"],
          ["**Late fusion**", "average z-scored predictions,", "weighted by reliability"],
          ["**EEG-decoded CLIP**", "one CLIP vector", "per test object"]]
for i in range(4):
    node(xs[i], y, NW, NH, labels[i], fill="#DCE3EE" if i == 3 else "#FFFFFF")
    if i < 3:
        add(Arrow(xs[i] + NW + 0.07, y + NH / 2, xs[i + 1] - 0.07, y + NH / 2))
y2 = y + NH + 0.75
OW = NW * 1.55
ox = [xs[3] + NW / 2 - 0.4 - OW - 0.0, xs[3] + NW - OW]
ox = [PX + PW - 2 * OW - 0.6, PX + PW - OW]
outs = [["**FiLM point-cloud diffusion**", "PointNet denoiser [3–5]", "→ 8192 points"],
        ["**Box decoder (MLP)**", "3 oriented boxes = 36 numbers", "(centre, size, 6D rotation [13])"]]
for i in range(2):
    node(ox[i], y2, OW, NH, outs[i], fill="#FDF1E6", line="#C05621")
cx = xs[3] + NW / 2
for i in range(2):
    add(Arrow(cx, y + NH + 0.07, ox[i] + OW / 2, y2 - 0.07))
# note in the free space left of the output boxes
text(PX + 0.1, y2 - 0.05, ox[0] - PX - 0.5, [
    P("**Decoders never see EEG in training:** they learn CLIP→shape from the true CLIP of the 504 "
      "training objects and receive the EEG-decoded vector at test.", size=BODY, after=0)])
yp = y2 + NH
y3 = max(ym, yp) + 0.4
POS["methods"] = y3

# ================================================================ results: 3 columns
y = y_res = band(y3, "Preliminary Results & Discussion")
CA, CAW = M, 11.4
CB = CA + CAW + G
CBW = 13.6
CC = CB + CBW + G
CCW = W - M - CC

# --- A: readout + negative results
ya = header(CA, y_res, CAW, "1 · One Decoder per Brain")
ya = img(CA, ya, CAW, FIG / "chart_fusion.png")
ya = text(CA + 0.1, ya + 0.05, CAW - 0.2, [
    P("Procrustes alignment [10,11] barely helps: each brain needs its own supervised map. "
      "Bars 1–4: image window. Selection-free bank (no validation choices): 0.948, category top-1 20.1%.", size=SMALL - 1, color=MUTED, italic=True, after=0)]) + 0.3
ya = header(CA, ya, CAW, "5 · Negative Results Are Findings")
ya = text(CA + 0.1, ya, CAW - 0.2, [
    P("No added capacity beat linear per-person ridge:", size=BODY, bold=True, after=6),
    B("deep encoder pooled over people (2.6%)"),
    B("contrastive encoder: 0.830 vs 0.842"),
    B("RBF kernel: won on validation, lost on test and in 3D (rank 46.2 vs 39.2)"),
    B("bigger ensembles; noise-aware decoders; guidance [6] for a new person", after=10),
    P("**Data is the lever** (72-way category top-1):", size=BODY, after=0),
])
ya = img(CA, ya + 0.05, CAW, FIG / "chart_scaling.png")

# --- B: 3D generation
yb = header(CB, y_res, CBW, "2 · EEG → 3D Shape")
yb = img(CB, yb, CBW, FIG / "examples_diffusion_boxes.png")
yb = text(CB + 0.1, yb + 0.05, CBW - 0.2, [P(
    "Test objects at the 5th–90th percentile of EEG→diffusion rank (fixed rule; left = best). "
    "Diffusion: concat decoder; boxes: one seed.", size=SMALL - 1, color=MUTED, italic=True, after=0)]) + 0.2
yb = text(CB + 0.1, yb, CBW - 0.2, [
    B("**Strict test:** beats all 100 shuffled-EEG nulls on every metric (p = .0099, rank z = −9.9); rank 95% CI 33.2–45.6. "
      "Four decoders (FiLM/concat × 2 seeds) land at rank 39–41."),
    B("**EEG is the bottleneck, not the output:** 36 box numbers match 8192 points; with true CLIP the "
      "decoders reach rank ≈21."),
    B("**Mostly category-level:** the true category alone reaches rank ≈24; within-category 3D detail "
      "is not recovered."),
]) + 0.1


def steps(x, y, w):
    return text(x, y, w, [
        B("Confirm channel order with the dataset authors."),
        B("Report per-object chance: null ranks track shape typicality (ρ = 0.85–0.89)."),
        B("Control image appearance using the stimulus videos.", after=0),
    ])


yb = callout(CB, yb + 0.15, CBW, "IN PROGRESS: NEXT STEPS", [], extra=steps)

# --- C: table + stress tests + controls
yc = header(CC, y_res, CCW, "3D Results (144 unseen)")
cols = [CCW * 0.49, CCW * 0.18, CCW * 0.17, CCW * 0.16]
rows = [("EEG readout →", "rank↓", "top-5", "CD↓"),
        ("FiLM diffusion", "39.2", "18.2%", ".064"),
        ("concat diffusion", "40.2", "16.5%", ".065"),
        ("3 boxes (36 nos.)", "41.3", "18.8%", ".068"),
        ("nearest train shape", "52.0", "17.4%", ".126"),
        ("grand-avg. ensemble", "55.5", "12.6%", ".079"),
        ("100 shuffled nulls", "71.9", "3.4%", ".110"),
        ("chance", "72.5", "3.5%", "—"),
        ("true CLIP (ceiling)", "20.9", "55.6%", ".046")]
RH = 0.6
ty = yc
for r, row in enumerate(rows):
    fill = NAVY if r == 0 else ("#DCE3EE" if r in (1, 3) else ("#F7F8FA" if r % 2 else "#FFFFFF"))
    if r == len(rows) - 1:
        fill = "#FDF1E6"
    add(Rect(CC, ty, CCW, RH, fill=fill, line="#B8C2D1", lw=1))
    cxp = CC
    for c, (cw, val) in enumerate(zip(cols, row)):
        add(Text(cxp + 0.1, ty, cw - 0.18, [P(val, size=22, bold=(r == 0 or (r in (1, 3) and c > 0)),
                                             color="#FFFFFF" if r == 0 else INK,
                                             align="left" if c == 0 else "right", after=0)],
                 valign="middle", box_h=RH))
        cxp += cw
    ty += RH
yc = text(CC + 0.05, ty + 0.1, CCW - 0.1, [P(
    "Rank of the true object among 144 by Chamfer distance. Ceiling: true CLIP in (2048-point CD).",
    size=SMALL - 2, color=MUTED, italic=True, after=0)]) + 0.25
yc = header(CC, yc, CCW, "3 · Stress Tests")
yc = text(CC + 0.1, yc, CCW - 0.2, [
    B("**Unseen categories:** CLIP 2AFC 0.939 → 0.833. Fully zero-shot 3D: rank 52.5 vs null 73.3."),
    B("**New person, no calibration:** others' decoders give 0.605, worth ~200 of their own labelled objects."),
    B("**Seeds:** reruns move rank by 1–2."),
]) + 0.25
yc = header(CC, yc, CCW, "4 · Controls")
yc = text(CC + 0.1, yc, CCW - 0.2, [
    B("**Channel order from the data:** Neuroscan fits scalp geometry (ρ = −0.56, 12/12 people); "
      "the earlier actiCAP guess does not (ρ = −0.07)."),
    B("**Visual cortex:** 8 occipital channels 0.968 vs all 64 0.937. Removing eye-movement proxies costs "
      "nothing (0.971)."),
    B("**A story we falsified:** animals transfer best to unseen categories (0.911 vs 0.825), but with all 9 "
      "animals held out together they score 0.728 vs 0.752 ± 0.045 for inanimate sets: no free "
      "“animacy” axis.", after=0),
])
y4 = max(ya, yb, yc) + 0.35
POS["results"] = y4
POS["colA"], POS["colB"], POS["colC"] = ya, yb, yc

# ================================================================ future directions, scope, next steps
y = header(M, y4, W - 2 * M, "Ongoing Work & Scope")
TW2 = (W - 2 * M - G) / 2
yf1 = text(M + 0.1, y, TW2 - 0.2, [
    P("**Supported so far:** EEG carries category-level and coarse-geometry information that steers 3D "
      "generation above strict nulls, transfers to new categories and people, and comes from visual cortex.",
      size=BODY, after=6),
    P("**We do not claim:** within-category 3D shape or object identity from EEG. An fMRI side-line likewise "
      "found category and coarse 2D outline only.", size=BODY, after=0),
])
yf2 = text(M + TW2 + G + 0.1, y, TW2 - 0.2, [
    B("**Shared multi-person encoder** with per-person adapters: a learned late fusion."),
    B("**Larger per-person datasets:** neither scaling curve has saturated."),
    B("**Boxes as a compact, interpretable output** for brain–computer interfaces.", after=0),
])
yf3 = yf2
y5 = max(yf1, yf2, yf3) + 0.25
add(Rect(M, y5, W - 2 * M, 0.06, fill=NAVY))
y5 += 0.2
POS["future"] = y5

# ================================================================ acknowledgements + references
yk = text(M, y5, W - 2 * M, [P("**Acknowledgements.** " + ACK, size=SMALL - 1, after=0)]) + 0.15
REFS = [
    "[1] Guo, Z., Wu, J., Song, Y., et al. (2025). Neuro-3D: Towards 3D visual decoding from EEG signals. CVPR, 23870–23880.",
    "[2] Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning transferable visual models from natural language supervision. ICML, PMLR 139, 8748–8763.",
    "[3] Ho, J., Jain, A., & Abbeel, P. (2020). Denoising diffusion probabilistic models. NeurIPS 33, 6840–6851.",
    "[4] Qi, C. R., Su, H., Mo, K., & Guibas, L. J. (2017). PointNet: Deep learning on point sets for 3D classification and segmentation. CVPR, 652–660.",
    "[5] Perez, E., Strub, F., de Vries, H., Dumoulin, V., & Courville, A. (2018). FiLM: Visual reasoning with a general conditioning layer. AAAI 32(1), 3942–3951.",
    "[6] Ho, J., & Salimans, T. (2021). Classifier-free diffusion guidance. NeurIPS Workshop on Deep Generative Models. arXiv:2207.12598.",
    "[7] Song, Y., Liu, B., Li, X., et al. (2024). Decoding natural images from EEG for object recognition. ICLR.",
    "[8] Gifford, A. T., Dwivedi, K., Roig, G., & Cichy, R. M. (2022). A large and rich EEG dataset for modeling human visual object recognition. NeuroImage 264, 119754.",
    "[9] Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. Technometrics 12(1), 55–67.",
    "[10] Schönemann, P. H. (1966). A generalized solution of the orthogonal Procrustes problem. Psychometrika 31(1), 1–10.",
    "[11] Gower, J. C. (1975). Generalized Procrustes analysis. Psychometrika 40(1), 33–51.",
    "[12] Nichols, T. E., & Holmes, A. P. (2002). Nonparametric permutation tests for functional neuroimaging: A primer with examples. Human Brain Mapping 15(1), 1–25.",
    "[13] Zhou, Y., Barnes, C., Lu, J., Yang, J., & Li, H. (2019). On the continuity of rotation representations in neural networks. CVPR, 5745–5753.",
]

yr1 = text(M, yk, W - 2 * M, [P("References", size=28, bold=True, after=0)]) + 0.08
RW3 = (W - 2 * M - 2 * 0.4) / 3
per = [5, 4, 4]
i0, ends = 0, []
for c, n in enumerate(per):
    ends.append(text(M + c * (RW3 + 0.4), yr1, RW3, [P(r, size=16, after=3) for r in REFS[i0:i0 + n]]))
    i0 += n
bottom = max(ends)
POS["bottom"] = bottom
print({k: round(v, 2) for k, v in POS.items()}, f"page {H}")
if bottom > H - 0.3:
    print(f"WARNING: content overflows page by {bottom - (H - 0.3):.2f} in")

out = ROOT / "3Deeg_symposium_poster"
render_pptx(E, W, H, str(out) + ".pptx")
render_pdf(E, W, H, str(out) + ".pdf")
print("wrote", out.with_suffix(".pptx"), out.with_suffix(".pdf"))
