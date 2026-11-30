"""Poster charts. Every value is transcribed from SYMPOSIUM_RESULTS.md (worktree nice-transfer-tests-cd9a64);
the line number is next to each value. No computation beyond plotting.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "poster/figs")
OUT.mkdir(parents=True, exist_ok=True)
NAVY, SLATE, RED, GREY, TEAL = "#25344F", "#485F88", "#85200C", "#9AA5B1", "#2C7A7B"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 22, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 1.6, "xtick.major.width": 1.6,
                     "ytick.major.width": 1.6, "axes.edgecolor": "#333333"})


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, facecolor="white")
    plt.close(fig)


# 1. Audit of Neuro-3D (72-way category top-1, %), SYMPOSIUM_RESULTS.md L64-70
rows = [
    ("Reported by Neuro-3D", 5.91, SLATE),                          # L69
    ("Best test epoch, paper split", 5.58, SLATE),                  # L68
    ("Best test epoch, our split", 5.24, SLATE),                    # L67
    ("Best test epoch, SHUFFLED labels", 3.62, RED),                # L67
    ("Validation-picked epoch (clean)", 1.97, TEAL),                # L66
    ("Validation-picked, shuffled labels", 1.24, "#6B7785"),             # L66
]
fig, ax = plt.subplots(figsize=(10.6, 4.5))
y = range(len(rows))[::-1]
ax.barh(list(y), [r[1] for r in rows], color=[r[2] for r in rows], height=0.68)
ax.set_yticks(list(y)); ax.set_yticklabels([r[0] for r in rows])
for yi, r in zip(y, rows):
    ax.text(r[1] + 0.08, yi, f"{r[1]:.2f}", va="center", fontsize=21, fontweight="bold", color=r[2])
ax.axvline(1.39, color="black", ls="--", lw=2)                      # chance L70
ax.text(1.45, len(rows) - 0.45, "chance 1.39%", fontsize=19)
ax.set_xlim(0, 7.0); ax.set_xlabel("72-way category top-1 (%)")
fig.tight_layout(); save(fig, "chart_audit.png")

# 2. Fusion: test CLIP 2AFC, static window unless noted
rows = [
    ("One ridge on grand-average EEG", 0.842, GREY),                # L299 / L356
    ("+ Procrustes alignment of people", 0.848, GREY),              # L357 (equal weights)
    ("Per-person ridges, late fusion", 0.875, SLATE),               # L359 (equal weights)
    ("+ reliability weights", 0.918, SLATE),                        # L303 / L359
    ("+ single trials, 3 EEG streams", 0.959, NAVY),                # L380
]
fig, ax = plt.subplots(figsize=(11.0, 4.4))
y = range(len(rows))[::-1]
ax.barh(list(y), [r[1] for r in rows], color=[r[2] for r in rows], height=0.66)
ax.set_yticks(list(y)); ax.set_yticklabels([r[0] for r in rows])
for yi, r in zip(y, rows):
    ax.text(r[1] + 0.006, yi, f"{r[1]:.3f}", va="center", fontsize=21, fontweight="bold", color=r[2])
ax.axvline(0.5, color="black", ls="--", lw=2)
ax.set_xlim(0.45, 1.07); ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_xlabel("test CLIP 2AFC (dashed: chance 0.5)")
fig.tight_layout(); save(fig, "chart_fusion.png")

# 3. Data is the lever: category top-1 vs participants (L497-500) and vs labelled objects per person (L452-456)
people = [1, 2, 3, 4, 6, 8, 10, 12]
top1_people = [3.6, 5.1, 7.3, 8.8, 11.7, 14.6, 16.5, 18.8]           # L500 (x100)
objs = [72, 144, 216, 288, 360, 432, 504]                            # L452
top1_objs = [2.3, 4.6, 8.1, 11.6, 16.4, 18.1, 22.2]                  # L456 (x100)
fig, axs = plt.subplots(1, 2, figsize=(11.0, 3.9), sharey=True)
for ax, x, v, xl in [(axs[0], people, top1_people, "participants fused"),
                     (axs[1], objs, top1_objs, "labelled objects per person")]:
    ax.plot(x, v, "o-", color=NAVY, lw=3, ms=11)
    ax.axhline(1.4, color="black", ls="--", lw=2)                    # chance L277
    ax.set_xlabel(xl); ax.set_ylim(0, 25)
axs[0].set_ylabel("category top-1 (%)")
axs[0].set_xticks([1, 4, 8, 12])
axs[1].set_xticks([72, 288, 504])
axs[0].text(12, 1.9, "chance", ha="right", fontsize=18)
axs[0].set_title("+1.4 points per person", fontsize=21, color=SLATE)          # L502
axs[1].set_title("still rising at 7 per category", fontsize=21, color=SLATE)  # L458-459
fig.tight_layout(w_pad=1.0); save(fig, "chart_scaling.png")
print("charts saved to", OUT)
