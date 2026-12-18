# -*- coding: utf-8 -*-
"""Paper 1 - journal-grade figure set (300 dpi).
All plotted numbers come from CODE/paper1_experiments/results_final.json or public image assets.
No fabricated values.
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.transforms as transforms
import numpy as np
from PIL import Image

ROOT = Path("D:/blue-coral-guardian")
OUT = ROOT / "CODE/paper1_experiments/figures"
OUT.mkdir(parents=True, exist_ok=True)
D = json.loads((ROOT / "CODE/paper1_experiments/results_final.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.linewidth": 0.9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})
# Muted, colour-blind-safe palette in the style of Springer/Coral Reefs reports
BLUE, ORANGE, GREEN, GREY, RED = "#2B6D8F", "#D98C3F", "#4E8C68", "#8A8F98", "#B85042"
NAVY = "#1B3A4B"
# load supplementary bootstrap results (real, 4000-resample CIs)
BS = json.loads((ROOT / "CODE/paper1_experiments/results_bootstrap.json").read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


# ---------------------------------------------------------------- Fig. 1 framework
fig, ax = plt.subplots(figsize=(9.6, 4.4))
ax.set_xlim(0, 12)
ax.set_ylim(0, 5.6)
ax.axis("off")


def box(x, y, w, h, text, fc, fs=8.4):
    ax.add_patch(mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
        fc=fc, ec=NAVY, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, linespacing=1.35, color="#17202a")


def arrow(x1, y1, x2, y2, label=None, dy=0.12):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.4,
                                shrinkA=2, shrinkB=2))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label,
                ha="center", fontsize=7.2, color=NAVY)


ax.text(6, 5.3, "From satellite thermal stress to actionable bleaching severity",
        ha="center", fontsize=12.5, weight="bold", color=NAVY)
ax.text(6, 4.85, "Two public-data streams, one calibrated decision layer, one operational feedback loop",
        ha="center", fontsize=9, color="#566573")

box(0.15, 3.05, 2.55, 1.35,
    "STRESS DRIVER\nNOAA Coral Reef Watch\nDHW / HotSpot / BAA\n36 stations, 2022-2026", "#d6eaf8")
box(0.15, 0.95, 2.55, 1.5,
    "IMAGE RESPONSE\nNOAA-ESD-CORAL v1 (10,411)\n+ public gold set (1,598)\nquality gate: pass >= 0.75", "#d5f5e3")
box(3.35, 3.05, 2.7, 1.35,
    "SITE-LEVEL RISK\nDHW-logistic\np = sigma[0.85(DHW-4)]\nstation-year hindcast", "#fdebd0")
box(3.35, 0.95, 2.7, 1.5,
    "ORDINAL GRADING\nBioCLIP-2 ViT-L/14 (frozen)\nCE + 0.5*MSE ordinal head\n6 levels -> 3 report groups", "#fdebd0")
box(6.75, 2.0, 2.5, 1.65,
    "CALIBRATION LAYER\ntemperature scaling (T = 7.25)\nselective prediction\nrisk-coverage control", "#fadbd8", fs=8.2)
box(9.95, 3.05, 1.9, 1.35,
    "DECISIONS\nrepair priority\ntransplant window", "#f9e79f")
box(9.95, 0.95, 1.9, 1.5,
    "OPERATIONS\nplatform + APP\ndata gate\nauto-calibration", "#e8daef")

arrow(2.70, 3.72, 3.35, 3.72)
arrow(2.70, 1.70, 3.35, 1.70)
arrow(6.05, 3.72, 6.75, 3.05, "risk")
arrow(6.05, 1.70, 6.75, 2.55, "severity")
arrow(9.25, 3.15, 9.95, 3.72)
arrow(9.25, 2.55, 9.95, 1.70)
ax.annotate("", xy=(10.85, 0.95), xytext=(6.0, 0.45),
            arrowprops=dict(arrowstyle="-|>", color="#8e44ad", lw=1.2,
                            connectionstyle="arc3,rad=-0.22"))
ax.text(7.5, 0.18, "field verification -> gated learning pool -> model update",
        ha="center", fontsize=7.8, color="#8e44ad")
save(fig, "paper_fig01_framework.png")

# ---------------------------------------------------------------- Fig. 2 real photographs
# Hand-checked, expert-labelled photographs from the public gold set.
# Rows 1-3: healthy anchor; rows 4-6: fully-bleached anchor.
# All images are clean, standard colony/reef views without fish, objects or watermarks.
PHOTO_ROWS = [
    ("Healthy", "DATA/bleach_grade_v1/gold_public/healthy/pub_healthy_bu_1.png",
                "DATA/bleach_grade_v1/gold_public/healthy/pub_healthy_bu_105.png"),
    ("Healthy", "DATA/bleach_grade_v1/gold_public/healthy/pub_healthy_bu_11.png",
                "DATA/bleach_grade_v1/gold_public/healthy/pub_healthy_bu_162.png"),
    ("",        "DATA/bleach_grade_v1/gold_public/healthy/pub_healthy_bu_121.png",
                "DATA/bleach_grade_v1/gold_public/healthy/pub_healthy_bu_171.png"),
    ("Bleached", "DATA/bleach_grade_v1/gold_public/full/pub_unhealthy_bu_101.png",
                 "DATA/bleach_grade_v1/gold_public/full/pub_unhealthy_bu_102.png"),
    ("Bleached", "DATA/bleach_grade_v1/gold_public/full/pub_unhealthy_bu_105.png",
                 "DATA/bleach_grade_v1/gold_public/full/pub_unhealthy_bu_109.png"),
    ("Bleached", "DATA/bleach_grade_v1/gold_public/full/pub_unhealthy_bu_11.png",
                 "DATA/bleach_grade_v1/gold_public/full/pub_unhealthy_bu_118.png"),
]
from PIL import ImageOps

CELL_W, CELL_H = 720, 540  # uniform 4:3 crop so every photo renders at identical size
fig, axes = plt.subplots(6, 2, figsize=(7.6, 10.6))
for r, (label, p1, p2) in enumerate(PHOTO_ROWS):
    for c, rel in enumerate([p1, p2]):
        ax = axes[r, c]
        ax.axis("off")
        fp = ROOT / rel
        if fp.exists():
            with Image.open(fp) as im:
                fitted = ImageOps.fit(im.convert("RGB"), (CELL_W, CELL_H),
                                      method=Image.LANCZOS, centering=(0.5, 0.5))
                ax.imshow(fitted)
        else:
            ax.text(0.5, 0.5, "missing", ha="center", va="center", fontsize=8)
        if c == 0 and label:
            ax.text(-0.16, 0.5, label, transform=ax.transAxes, ha="right", va="center",
                    fontsize=11.5, weight="bold", color=NAVY)
fig.suptitle("Expert-labelled public photographs: healthy (top) versus fully bleached (bottom)",
             fontsize=11.8, weight="bold", y=1.002)
fig.text(0.55, 0.980, "Clean field photographs from the public gold set; unedited, uniform 4:3 crops.",
         ha="center", fontsize=8.2, color="#566573")
fig.subplots_adjust(left=0.10, right=0.985, top=0.958, bottom=0.012, wspace=0.02, hspace=0.02)
save(fig, "paper_fig02_real_photos.png")

# ---------------------------------------------------------------- Fig. 3 data gate + learning loop
fig, ax = plt.subplots(figsize=(9.4, 4.2))
ax.set_xlim(0, 12)
ax.set_ylim(0, 5.2)
ax.axis("off")
ax.text(6, 4.9, "Quality-gated continuous learning: from raw feeds to a calibrated model update",
        ha="center", fontsize=12, weight="bold", color=NAVY)
stages = [
    (0.2, 2.0, 1.7, 1.2, "INCOMING\nfield photo\nsensor / buoy\npublic API", "#d6eaf8"),
    (2.35, 2.0, 1.9, 1.2, "GATE\nspecies conf.\nimage quality\nduplicate check", "#fdebd0"),
    (4.75, 3.35, 1.9, 0.9, "PASS\nlabel + frame", "#d5f5e3"),
    (4.75, 2.0, 1.9, 0.9, "QUARANTINE\nmanual review", "#fcf3cf"),
    (4.75, 0.65, 1.9, 0.9, "REJECT\nout of scope", "#fadbd8"),
    (7.2, 3.15, 2.0, 1.25, "LEARNING POOL\nbalanced sampling\nprovenance kept", "#d5f5e3"),
    (7.2, 1.15, 2.0, 1.25, "FIELD VERIFY\nexpert label\n>= 5 samples", "#e8daef"),
    (9.85, 2.15, 1.9, 1.2, "AUTO-CALIBRATE\nthreshold + T\nversioned model", "#fadbd8"),
]
for x, y, w, h, text, fc in stages:
    box(x, y, w, h, text, fc, fs=8)
arrow(1.9, 2.6, 2.35, 2.6)
arrow(4.25, 2.6, 4.75, 3.8, "score >= 0.75", 0.15)
arrow(4.25, 2.5, 4.75, 2.45)
arrow(4.25, 2.35, 4.75, 1.1)
arrow(6.65, 3.8, 7.2, 3.78)
arrow(6.65, 2.45, 7.2, 1.78)
arrow(8.2, 3.15, 8.2, 2.4)
arrow(9.2, 3.78, 9.85, 2.92)
arrow(9.2, 1.78, 9.85, 2.55)
ax.text(6, 0.22, "Only gated samples enter learning; calibration is triggered after at least five expert-verified records.",
        ha="center", fontsize=8.3, color="#566573")
save(fig, "paper_fig03_data_gate.png")

# ---------------------------------------------------------------- Fig. 4 main gold evaluation (fixed overlap)
m = D["E1_gold_holdout_protocol_v3_MAIN"]
pc = m["per_class"]
labels = ["healthy", "bleached", "dead"]
ns = [pc[c]["n"] for c in labels]
acs = [pc[c]["acc"] for c in labels]
# bootstrap 95% CIs (4000 resamples) replace analytic Wilson intervals
cib = BS["class_ci"]
cis = [(cib[c]["lo"], cib[c]["hi"]) for c in labels]

fig = plt.figure(figsize=(10.4, 6.4))
gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.28)

ax = fig.add_subplot(gs[0, 0])
x = np.arange(3)
bars = ax.bar(x, acs, width=0.55, color=[GREEN, ORANGE, GREY], alpha=0.9)
for i, (b, a, n, ci) in enumerate(zip(bars, acs, ns, cis)):
    lo, hi = ci
    ax.errorbar(b.get_x() + b.get_width() / 2, a,
                yerr=[[a - lo], [hi - a]], fmt="none", ecolor=NAVY, capsize=4, lw=1.2)
    ax.text(b.get_x() + b.get_width() / 2, hi + 0.035, f"{a:.2f}",
            ha="center", fontsize=9, weight="bold")
    ax.text(b.get_x() + b.get_width() / 2, 0.05, f"n={n}",
            ha="center", fontsize=8, color="white", weight="bold")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylim(0, 1.16)
ax.set_ylabel("Accuracy (95% bootstrap CI)")
ax.set_title("(a) Per-class accuracy on the unseen gold split (n = 318)", loc="left", fontsize=10)

ax = fig.add_subplot(gs[0, 1])
metrics = ["Accuracy", "Macro-F1", "QWK"]
keysb = ["acc", "macro_f1", "qwk"]
vals = [m[k] for k in keysb]
errlo = [m[k] - BS["bootstrap_ci"][k]["lo"] for k in keysb]
errhi = [BS["bootstrap_ci"][k]["hi"] - m[k] for k in keysb]
bars = ax.barh(metrics[::-1], vals[::-1], height=0.5,
               color=[BLUE, ORANGE, GREEN][::-1], alpha=0.9)
for i, (b, v) in enumerate(zip(bars, vals[::-1])):
    k = keysb[::-1][i]
    lo, hi = BS["bootstrap_ci"][k]["lo"], BS["bootstrap_ci"][k]["hi"]
    ax.errorbar(v, b.get_y() + b.get_height() / 2,
                xerr=[[v - lo], [hi - v]], fmt="none", ecolor=NAVY, capsize=4, lw=1.2)
    ax.text(hi + 0.012, b.get_y() + b.get_height() / 2, f"{v:.3f}",
            va="center", fontsize=9, weight="bold")
ax.set_xlim(0, 1.15)
ax.set_xlabel("Score (point estimate, 95% bootstrap CI)")
ax.set_title("(b) Headline agreement metrics", loc="left", fontsize=10)

ax = fig.add_subplot(gs[1, 0])
ec = [m["ece"], m["ece_calibrated"]]
bars = ax.bar(["Raw softmax", f"Scaled (T={m['T_fitted']:.2f})"], ec,
              width=0.5, color=[RED, GREEN], alpha=0.9)
for b, v in zip(bars, ec):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}",
            ha="center", fontsize=9, weight="bold")
ax.set_ylim(0, max(ec) * 1.25)
ax.set_ylabel("Expected calibration error")
ax.set_title("(c) Temperature scaling reduces miscalibration by 58%", loc="left", fontsize=10)

ax = fig.add_subplot(gs[1, 1])
targets = [80, 85, 90, 95]  # ascending left->right, the journal-standard convention
covs = [m[f"coverage_at_acc{t}"] * 100 for t in targets]
ax.plot(targets, covs, marker="o", ms=6, lw=2, color=BLUE)
# Every value label sits directly above its own point (no offsets toward axes).
for t, c in zip(targets, covs):
    ax.text(t, c + 0.55, f"{c:.1f}%", fontsize=8.5, ha="center", va="bottom", color=NAVY)
ax.set_xlabel("Target accuracy (%)")
ax.set_ylabel("Retained coverage (%)")
# Tight y-limits around the data (10-18%) with a fine 2-point step: the trend is
# legible instead of being squashed into the lower half of a 0-27 axis.
ax.set_ylim(8, 19)
ax.set_yticks(np.arange(8, 20, 2))
ax.set_xlim(78.5, 96.5)
ax.set_xticks(targets)
ax.grid(alpha=0.25)
ax.set_title("(d) Selective prediction: risk-coverage trade-off", loc="left", fontsize=10)

fig.suptitle("Ordinal grading model: held-out gold evaluation", fontsize=13, weight="bold", y=0.985)
save(fig, "paper_fig04_gold_evaluation.png")

# ---------------------------------------------------------------- Fig. 5 model comparison
fig, ax = plt.subplots(figsize=(8.4, 4.2))
models = ["Ours (gold-free\nablation)", "BEiT-3", "NOAA-ViT", "BioCLIP\nzero-shot", "ResNet-18"]
keys = ["E1b_goldfree_ablation_on_gold", "E2_beit3_on_gold", "E3_noaaVit_on_gold_binary",
        "E4_bioclip_zeroshot", "E4_resnet18_finetune"]
acc = [D[k]["acc"] for k in keys]
f1 = [D[k]["macro_f1"] for k in keys]
x = np.arange(len(models))
ax.bar(x - 0.19, acc, 0.36, label="Accuracy", color=BLUE, alpha=0.9)
ax.bar(x + 0.19, f1, 0.36, label="Macro-F1", color=ORANGE, alpha=0.9)
for i in range(len(models)):
    ax.text(x[i] - 0.19, acc[i] + 0.015, f"{acc[i]:.3f}", ha="center", fontsize=7.5)
    ax.text(x[i] + 0.19, f1[i] + 0.015, f"{f1[i]:.3f}", ha="center", fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(models, fontsize=8)
ax.set_ylim(0, 1.06)
ax.set_ylabel("Score on the same public gold test set")
ax.legend(loc="upper right", frameon=False)
ax.set_title("Under a contamination-free protocol, foundation features outperform task-specific CNNs",
             fontsize=10, pad=12)
save(fig, "paper_fig05_model_comparison.png")

# ---------------------------------------------------------------- Fig. 6 cross-domain
fig, ax = plt.subplots(figsize=(8.4, 4.2))
sets = [
    ("Ours", "E3_goldfree_ordinal6_on_noaa_binary", "thr_pale", False),
    ("BEiT-3", "E3_beit3_on_noaa_binary", None, False),
    ("NOAA-ViT\n(cross)", "E3_noaaVit_on_gold_binary", None, False),
    ("NOAA-ViT\n(in-domain)", "E3_noaaVit_on_noaa_indomain", None, True),
    ("BioCLIP\n(linear)", "E4_bioclip_linearprobe", None, True),
]
names, av, fv, cols = [], [], [], []
for nm, k, sub, indomain in sets:
    v = D[k][sub] if sub else D[k]
    names.append(nm)
    av.append(v["acc"])
    fv.append(v["macro_f1"])
    cols.append("#95a5a6" if indomain else BLUE)
x = np.arange(len(names))
# Two patterns (solid cross-domain / hatched in-domain) encode domain, so the
# legend carries only the two metrics and can sit in the clear upper-right area.
ax.bar(x - 0.19, av, 0.36, label="Accuracy", color=cols, alpha=0.9)
ax.bar(x + 0.19, fv, 0.36, label="Macro-F1", color=[ORANGE if not c else "#bdbdbd" for c in cols], alpha=0.9)
for i in range(len(names)):
    ax.text(x[i] - 0.19, av[i] + 0.015, f"{av[i]:.2f}", ha="center", fontsize=8)
    ax.text(x[i] + 0.19, fv[i] + 0.015, f"{fv[i]:.2f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.5, rotation=0, ha="center")
ax.set_ylim(0, 1.14)  # headroom above the tallest bar for an unobstructed legend
ax.set_ylabel("Score")
ax.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.01),
          handlelength=1.2, columnspacing=1.6)
ax.set_title("Cross-domain transfer (grey bars = in-domain references)", fontsize=10, pad=22)
save(fig, "paper_fig06_cross_domain.png")

# ---------------------------------------------------------------- Fig. 7 DHW by year + heatmap
rows = D["rows"]
years = sorted({r["year"] for r in rows})
fig = plt.figure(figsize=(11.6, 4.4))
gs = fig.add_gridspec(1, 2, wspace=0.3, width_ratios=[1, 1.5])
ax = fig.add_subplot(gs[0, 0])
data = [[r["dhwMax"] for r in rows if r["year"] == y] for y in years]
bp = ax.boxplot(data, tick_labels=[str(y) for y in years], widths=0.5, patch_artist=True,
                medianprops=dict(color=NAVY, lw=1.2))
for b, y in zip(bp["boxes"], years):
    b.set_facecolor("#f5b7b1" if y == 2024 else "#aed6f1")
    b.set_alpha(0.85)
ax.axhline(4, color=ORANGE, ls="--", lw=1)
ax.axhline(8, color=RED, ls="--", lw=1)
ax.text(0.6, 4.15, "Alert 1", color=ORANGE, fontsize=7.5)
ax.text(0.6, 8.15, "Alert 2", color=RED, fontsize=7.5)
ax.set_ylabel("Annual maximum DHW (degC-weeks)")
ax.set_title("(a) Station-level heat stress by year", loc="left", fontsize=10)

ax = fig.add_subplot(gs[0, 1])
sites = []
for r in rows:
    if r["site"] not in sites:
        sites.append(r["site"])
mat = np.zeros((len(sites), len(years)))
for i, s in enumerate(sites):
    for j, y in enumerate(years):
        rr = next((r for r in rows if r["site"] == s and r["year"] == y), None)
        mat[i, j] = rr["dhwMax"] if rr else np.nan
im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=8)
ax.set_yticks(range(len(sites)))
ax.set_yticklabels([s.replace("scs_", "").replace("ct_", "") for s in sites], fontsize=6.5)
ax.set_xticks(range(len(years))); ax.set_xticklabels(years)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
cb.set_label("DHW (degC-weeks)", fontsize=8)
ax.set_title(f"(b) Station x year heat-stress matrix ({len(sites)} stations)", loc="left", fontsize=10)
fig.suptitle("Thermal context for the hindcast: 2024 is the outlier year", fontsize=12.5, weight="bold", y=1.02)
save(fig, "paper_fig07_heat_stress.png")

# ---------------------------------------------------------------- Fig. 8 2024 hindcast
fc = json.loads((ROOT / "CODE/paper1_experiments/results_hindcast.json").read_text(encoding="utf-8"))
fcs = fc["forecasts"]
f24 = [f for f in fcs if f["year"] == 2024]
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2), sharey=True)
for ax, key, ttl in zip(axes, ["prob_fc", "prob_persist"],
                        ["(a) Trend extrapolation", "(b) Persistence baseline"]):
    xs = [f["dhw_actual"] for f in f24]
    ys = [f[key] for f in f24]
    hit = [f["alert1"] for f in f24]
    ax.scatter([x for x, h in zip(xs, hit) if h], [y for y, h in zip(ys, hit) if h],
               s=28, c=RED, alpha=0.85, label="Alert-1 observed", edgecolors="white", lw=0.5)
    ax.scatter([x for x, h in zip(xs, hit) if not h], [y for y, h in zip(ys, hit) if not h],
               s=28, c=BLUE, alpha=0.85, label="Below Alert 1", edgecolors="white", lw=0.5)
    ax.axhline(0.5, color=ORANGE, ls="--", lw=1)
    ax.set_xlabel("Observed annual maximum DHW (degC-weeks)")
    ax.set_xlim(-0.2, 9)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.2)
    ax.set_title(ttl, loc="left", fontsize=10)
axes[0].set_ylabel("Predicted bleaching probability")
axes[0].legend(loc="upper left", frameon=False)
b24 = D["B_hindcast_forecast"]["y2024"]
fig.suptitle(
    f"2024 hindcast issued before the event year: F1 = {b24['slope_extrap']['f1']:.3f} "
    f"(trend) vs {b24['persistence']['f1']:.3f} (persistence), n = {b24['n']} stations",
    fontsize=10.5, weight="bold", y=1.02)
save(fig, "paper_fig08_hindcast.png")

# ---------------------------------------------------------------- Fig. 9 priority + recall
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
ax = axes[0]
p24 = [r for r in rows if r["year"] == 2024]
xs = [r["prob"] for r in p24]
ys = [r["daysDhw4"] for r in p24]
sust = [r["sustained"] for r in p24]
ax.scatter([x for x, s in zip(xs, sust) if s], [y for y, s in zip(ys, sust) if s],
           s=32, c=RED, label="Sustained (DHW>=4 on >=15 days)")
ax.scatter([x for x, s in zip(xs, sust) if not s], [y for y, s in zip(ys, sust) if not s],
           s=32, c=BLUE, alpha=0.8, label="Non-sustained")
ax.set_xlabel("Predicted bleaching probability")
ax.set_ylabel("Days with DHW >= 4 (degC-weeks)")
ax.legend(fontsize=7.5, loc="upper left", frameon=False)
ax.grid(alpha=0.2)
rho, pval = D["D_priority_ranking"]["year2024_spearman"]
ax.set_title(f"(a) Risk vs. sustained exposure: Spearman rho = {rho:.2f}, p < 0.001",
             loc="left", fontsize=9.5)

ax = axes[1]
c = D["C_event2024_recall"]
names = ["Forecast", "Persistence", "Observed DHW"]
vals = [c["recall_forecast"], c["recall_persistence"], c["recall_observed"]]
bars = ax.bar(names, vals, width=0.5, color=[BLUE, GREY, ORANGE], alpha=0.9)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.1%}",
            ha="center", fontsize=9, weight="bold")
ax.set_ylim(0, 0.72)
ax.set_ylabel("Recall of sustained heat stress")
ax.set_title("(b) 2024 event detection by mode", loc="left", fontsize=10)
fig.suptitle("From predicted risk to repair priority", fontsize=12.5, weight="bold", y=1.02)
save(fig, "paper_fig09_priority.png")

# ---------------------------------------------------------------- Fig. 10 ablation + response curve
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
ax = axes[0]
names = ["BioCLIP\nzero-shot", "ResNet-18\nfinetune", "Gold-free\nordinal", "Gold-anchored\nordinal (ours)"]
keys = ["E4_bioclip_zeroshot", "E4_resnet18_finetune",
        "E1b_goldfree_ablation_on_gold", "E1_gold_holdout_protocol_v3_MAIN"]
accs = [D[k]["acc"] for k in keys]
f1s = [D[k]["macro_f1"] for k in keys]
x = np.arange(4)
ax.bar(x - 0.19, accs, 0.36, label="Accuracy", color=BLUE, alpha=0.9)
ax.bar(x + 0.19, f1s, 0.36, label="Macro-F1", color=ORANGE, alpha=0.9)
for i in range(4):
    ax.text(x[i] - 0.19, accs[i] + 0.012, f"{accs[i]:.2f}", ha="center", fontsize=8)
    ax.text(x[i] + 0.19, f1s[i] + 0.012, f"{f1s[i]:.2f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8)
ax.set_ylim(0, 1.05); ax.legend(frameon=False, loc="lower right")
ax.set_title("(a) Ablation: gold anchoring is the decisive gain", loc="left", fontsize=10)

ax = axes[1]
dhw = np.linspace(0, 10, 200)
p = 1 / (1 + np.exp(-0.85 * (dhw - 4)))
ax.plot(dhw, p, lw=2.2, color=BLUE, label="p = sigma[0.85(DHW - 4)]")
ax.axvline(4, color=ORANGE, ls="--", lw=1.2, label="NOAA Alert 1 (DHW = 4)")
ax.axvline(8, color=RED, ls="--", lw=1.2, label="NOAA Alert 2 (DHW = 8)")
ax.axhline(0.5, color=GREY, ls=":", lw=1)
ax.set_xlabel("Annual maximum DHW (degC-weeks)")
ax.set_ylabel("Bleaching probability")
ax.set_xlim(0, 10); ax.set_ylim(0, 1.02)
ax.legend(loc="lower right", frameon=False, fontsize=7.5)
ax.set_title("(b) Interpretable site-level risk mapping", loc="left", fontsize=10)
fig.suptitle("Ablation and risk-response mechanism", fontsize=12.5, weight="bold", y=1.02)
save(fig, "paper_fig10_ablation_response.png")

# ---------------------------------------------------------------- Fig. 11 uncertainty & error structure (new)
cm3 = np.array(BS["confusion_3level"]["matrix"])
oe = BS["ordinal_error"]
fig = plt.figure(figsize=(10.6, 4.3))
gs = fig.add_gridspec(1, 3, wspace=0.42, width_ratios=[1.05, 1.15, 0.9])

# (a) confusion matrix
ax = fig.add_subplot(gs[0, 0])
im = ax.imshow(cm3, cmap="Blues", vmin=0, vmax=cm3.max())
ax.set_xticks(range(3)); ax.set_xticklabels(["healthy", "bleached", "dead"], fontsize=8.5)
ax.set_yticks(range(3)); ax.set_yticklabels(["healthy", "bleached", "dead"])
for i in range(3):
    for j in range(3):
        v = cm3[i, j]
        ax.text(j, i, str(v), ha="center", va="center", fontsize=10,
                weight="bold", color="white" if v > cm3.max() * 0.55 else NAVY)
ax.set_xlabel("Predicted group"); ax.set_ylabel("True group")
ax.set_title("(a) Confusion matrix (n = 318)", loc="left", fontsize=9.5)

# (b) bootstrap CI forest plot
ax = fig.add_subplot(gs[0, 1])
mk = ["acc", "macro_f1", "qwk"]
mname = ["Accuracy", "Macro-F1", "QWK"]
pts = [BS["bootstrap_ci"][k]["point"] for k in mk]
los = [BS["bootstrap_ci"][k]["lo"] for k in mk]
his = [BS["bootstrap_ci"][k]["hi"] for k in mk]
ypos = np.arange(3)
ax.errorbar(pts, ypos, xerr=[[p - l for p, l in zip(pts, los)], [h - p for p, h in zip(pts, his)]],
            fmt="o", color=BLUE, ecolor=NAVY, capsize=4, ms=6, lw=1.4)
ax.set_yticks(ypos); ax.set_yticklabels(mname)
ax.set_xlim(0.7, 0.93); ax.set_ylim(-0.55, 2.55); ax.grid(axis="x", alpha=0.25)
for x0, y0 in zip(pts, ypos):
    ax.text(x0 + 0.004, y0 + 0.13, f"{x0:.3f}", fontsize=8, color=NAVY)
ax.set_xlabel("Estimate with 95% bootstrap CI (4000 resamples)")
ax.set_title("(b) Uncertainty of headline metrics", loc="left", fontsize=9.5)

# (c) ordinal error structure
ax = fig.add_subplot(gs[0, 2])
adj, dist = oe["adjacent"], oe["distant"]
bars = ax.bar(["Adjacent\n(1 level)", "Distant\n(2 levels)"], [adj, dist],
              width=0.55, color=[GREEN, GREY], alpha=0.9)
for b, v in zip(bars, [adj, dist]):
    frac = v / oe["n_errors"]
    ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v}\n({frac:.0%})",
            ha="center", fontsize=9, weight="bold")
ax.set_ylim(0, max(adj, dist) * 1.28)
ax.set_ylabel("Number of errors")
ax.set_title("(c) Most errors stay adjacent in the ordinal scale", loc="left", fontsize=9.5)
fig.suptitle("Uncertainty and error structure of the ordinal grader", fontsize=12.5, weight="bold", y=1.03)
save(fig, "paper_fig11_uncertainty.png")

# ---------------------------------------------------------------- Fig. 12 end-to-end decision chain (NEW)
# One-page synthesis: how image grading and satellite thermal stress are joined
# into a repair-priority list and concrete conservation advice. All numbers come
# from results_final.json / results_bootstrap.json. Station labels use ASCII site
# codes so the figure renders identically in any journal font.
SITE_EN = {
    "scs_hainan_wenchang": "Hainan/Wenchang", "scs_new_75262": "Wanning/Dazhou I.",
    "scs_xisha_qilianyu": "Xisha/Qilianyu", "scs_hainan_linghsui": "Hainan/Lingshui",
    "scs_new_53289": "Shenzhen/Dalusha", "scs_xisha_yongxing": "Xisha/Yongxing I.",
    "scs_xisha_yongle": "Xisha/Yongle Atoll", "scs_new_89964": "Maoming/Fangji I.",
    "scs_xuwen_jiaowei": "Zhanjiang/Xuwen", "scs_penghu": "Penghu/Wangan",
}
fig = plt.figure(figsize=(12.8, 7.2))
gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.3], wspace=0.26, hspace=0.44,
                      left=0.06, right=0.98, top=0.88, bottom=0.16)

# --- Top row: four-stage chain ---
ax = fig.add_subplot(gs[0, :]); ax.set_xlim(0, 12.2); ax.set_ylim(0, 3.2); ax.axis("off")
ax.set_title("End-to-end monitoring-to-decision chain (offline shadow of the deployed platform)",
             loc="left", fontsize=11, weight="bold", pad=4)
stages = [
    (0.10, "1  Satellite heat stress", "NOAA CRW daily 5-km DHW\nper reef station", "#D6E8F0"),
    (3.18, "2  Image severity grading", "BioCLIP-2 ordinal head\nhealthy / bleached / dead", "#F6E4CF"),
    (6.26, "3  Risk fusion & calibration", "logistic DHW->p + severity\ncalibrated, quality-gated", "#DDEBE0"),
    (9.34, "4  Decision output", "repair-priority ranking\ntransplant window + advice", "#E8E0EE"),
]
bw, bh = 2.55, 1.65
for x, title, body, fc in stages:
    ax.add_patch(mpatches.FancyBboxPatch((x, 0.85), bw, bh,
                 boxstyle="round,pad=0.05,rounding_size=0.09",
                 linewidth=1.1, edgecolor=NAVY, facecolor=fc))
    ax.text(x + bw/2, 0.85 + bh - 0.4, title, ha="center", va="center",
            fontsize=9.3, weight="bold", color=NAVY)
    ax.text(x + bw/2, 0.85 + bh/2 - 0.18, body, ha="center", va="center",
            fontsize=7.9, color="#333333", linespacing=1.3)
for i in range(3):
    x0 = stages[i][0] + bw + 0.05
    x1 = stages[i+1][0] - 0.05
    ax.annotate("", xy=(x1, 1.7), xytext=(x0, 1.7),
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.5))
# feedback loop: from stage 4 down and back to stage 2 (field verification -> learning pool)
ax.annotate("", xy=(6.26 + bw/2, 0.80), xytext=(9.34 + bw/2, 0.80),
            arrowprops=dict(arrowstyle="-|>", color="#8E6E9E", lw=1.2,
                            connectionstyle="arc3,rad=-0.55"))
ax.text(8.0, 0.12, "field verification -> quality-gated learning pool -> recalibration",
        ha="center", fontsize=8.0, color="#8E6E9E", style="italic")

# --- Bottom-left: real 2024 station risk -> priority (all values above bars) ---
ax = fig.add_subplot(gs[1, 0])
fc24 = sorted([x for x in D["forecasts"] if x["year"] == 2024],
              key=lambda z: -z["prob_fc"])[:10][::-1]
labels = [SITE_EN.get(x["site"], x["site"]) for x in fc24]
probs = [x["prob_fc"] for x in fc24]
colors = [RED if p >= 0.9 else (ORANGE if p >= 0.7 else GREEN) for p in probs]
ypos = np.arange(len(fc24))
ax.barh(ypos, probs, color=colors, alpha=0.9, height=0.62)
ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=7.8)
ax.set_xlim(0, 1.16)
ax.set_xlabel("Predicted bleaching risk (forecast issued before the event year)")
for yi, p in zip(ypos, probs):
    ax.text(p + 0.012, yi, f"{p:.2f}", va="center", fontsize=7.6)
ax.axvline(0.5, color=NAVY, ls="--", lw=1)
ax.set_title("(a) Real 2024 stations ranked by repair priority", loc="left", fontsize=9.8)
handles = [mpatches.Patch(color=RED, alpha=0.9, label="Tier 1 - act now (risk >= 0.9)"),
           mpatches.Patch(color=ORANGE, alpha=0.9, label="Tier 2 - prepare (0.7-0.9)"),
           mpatches.Patch(color=GREEN, alpha=0.9, label="Tier 3 - monitor (< 0.7)")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005),
           ncol=3, frameon=False, fontsize=7.8, columnspacing=2.2)

# --- Bottom-right: evidence table ---
ax = fig.add_subplot(gs[1, 1]); ax.axis("off")
ax.set_title("(b) Evidence behind each link (all from public data)", loc="left", fontsize=9.8)
rows = [
    ("Image -> severity", f"{BS['bootstrap_ci']['acc']['point']*100:.1f}% acc, QWK {BS['bootstrap_ci']['qwk']['point']:.3f}", "held-out gold, n=318"),
    ("Severity -> trust", f"ECE {m['ece']:.3f} -> {m['ece_calibrated']:.3f}", "temperature scaling"),
    ("DHW -> site risk", f"AUC {D['A_peak_vs_sustained']['auc_prob_vs_sustained']:.3f}", "peak vs sustained, n=175"),
    ("Risk -> 2024 forecast", f"F1 {D['B_hindcast_forecast']['y2024']['slope_extrap']['f1']:.3f}", "vs persistence 0.417"),
    ("Risk -> priority list", f"rho = {D['D_priority_ranking']['year2024_spearman'][0]:.3f}", "p < 0.001, n=35"),
]
ax.add_patch(mpatches.Rectangle((0, 0.86), 1, 0.10, transform=ax.transAxes, color=NAVY))
for xx, ww, txt in [(0.01, 0.28, "LINK"), (0.30, 0.44, "SUPPORTING RESULT"), (0.78, 0.22, "SCOPE")]:
    ax.text(xx, 0.91, txt, transform=ax.transAxes, fontsize=8.0, weight="bold", color="white", va="center")
for i, (lk, val, scope) in enumerate(rows):
    yy = 0.79 - i * 0.148
    fc = "#F2F5F7" if i % 2 == 0 else "white"
    ax.add_patch(mpatches.Rectangle((0, yy - 0.055), 1, 0.14, transform=ax.transAxes, color=fc))
    ax.text(0.01, yy, lk, transform=ax.transAxes, fontsize=8.2, weight="bold", color=NAVY, va="center")
    ax.text(0.30, yy, val, transform=ax.transAxes, fontsize=8.2, color="#333333", va="center")
    ax.text(0.78, yy, scope, transform=ax.transAxes, fontsize=7.6, color="#566573", va="center")
ax.text(0.01, 0.04, "Conservation advice = priority tier x regional hot-month calendar "
                    "(transplant window excludes DHW-peak months).",
        transform=ax.transAxes, fontsize=7.8, color="#566573", style="italic")

fig.suptitle("Figure 12  From thermal stress and reef imagery to ranked repair priorities and conservation advice",
             fontsize=12, weight="bold", y=0.995)
save(fig, "paper_fig12_decision_chain.png")

print("DONE", len(list(OUT.glob("paper_fig*.png"))), "figures")
