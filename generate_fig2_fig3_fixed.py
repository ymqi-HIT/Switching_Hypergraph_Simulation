#!/usr/bin/env python3
"""Publication-grade PNAS Fig. 2 and Fig. 3 generator (self-contained with CSV override).

Supports exact Fraction aggregation from primary.csv/replication.csv when --data-dir is
provided, and falls back to the verified SI Table S1 & Table S2 values when run standalone.
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle, Ellipse
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

PAL = {
    "navy": "#1B4965",
    "blue": "#3B7EA1",
    "blue_light": "#D7E8F2",
    "blue_bg": "#EAF3F8",
    "teal": "#1E6B63",
    "teal_bg": "#E3F2F0",
    "red": "#B23A48",
    "red_dark": "#7F2330",
    "red_bg": "#F9EAEC",
    "amber": "#D18228",
    "amber_mid": "#D8A45B",
    "amber_dark": "#8C510A",
    "amber_bg": "#FDF4E8",
    "ink": "#1F2937",
    "slate": "#5B6B73",
    "muted": "#94A3B8",
    "cool_gray": "#D5DEE5",
    "cool_bg": "#F1F5F8",
    "rule": "#CBD5E1",
    "grid": "#E8EEF2",
    "card_bg": "#FAFBFD",
}

# Verified SI Table S1 & Table S2 fallback summaries (exact match to CSV aggregation)
TABLE_S1_PRIMARY_POOL = {
    ("0", "0"):   (-4.75,  1.78),
    ("0", "1"):   ( 3.67,  8.08),
    ("1/2", "0"): (-30.51, -6.23),
    ("1/2", "1"): (-24.80, -1.63),
    ("1", "0"):   (-30.67, -8.41),
    ("1", "1"):   (-27.05, -2.80),
}
TABLE_S1_REPL_POOL = {
    ("0", "0"):   (-5.64,  1.17),
    ("0", "1"):   ( 3.22,  8.04),
    ("1/2", "0"): (-31.42, -6.09),
    ("1/2", "1"): (-25.35, -0.70),
    ("1", "0"):   (-31.34, -8.90),
    ("1", "1"):   (-28.06, -2.97),
}
TABLE_S1_PRIMARY_CNT = {
    ("0", "0"):   [27,  46,  2,  85],
    ("0", "1"):   [96,   3, 22,  39],
    ("1/2", "0"): [ 0, 139,  0,  21],
    ("1/2", "1"): [ 0,  71,  0,  89],
    ("1", "0"):   [ 0, 156,  0,   4],
    ("1", "1"):   [ 0,  89,  0,  71],
}
TABLE_S1_REPL_CNT = {
    ("0", "0"):   [22,  59,  1, 110],
    ("0", "1"):   [99,   0, 27,  66],
    ("1/2", "0"): [ 0, 176,  0,  16],
    ("1/2", "1"): [ 0,  75,  0, 117],
    ("1", "0"):   [ 0, 188,  0,   4],
    ("1", "1"):   [ 0, 108,  0,  84],
}
TABLE_S2_PRIMARY_N = {
    (("0", "0"), 20): (-2.04, 3.91),   (("0", "0"), 30): (-6.25, 0.42),
    (("0", "0"), 50): (-4.32, 1.69),   (("0", "0"), 75): (-4.84, 1.96),
    (("0", "0"), 100): (-6.32, 0.91),
    (("0", "1"), 20): (3.43, 7.35),    (("0", "1"), 30): (3.33, 7.40),
    (("0", "1"), 50): (4.93, 9.00),    (("0", "1"), 75): (3.50, 8.21),
    (("0", "1"), 100): (3.15, 8.44),
    (("1/2", "0"), 20): (-27.97, -5.62), (("1/2", "0"), 30): (-29.48, -6.35),
    (("1/2", "0"), 50): (-32.94, -6.50), (("1/2", "0"), 75): (-29.88, -7.08),
    (("1/2", "0"), 100): (-32.25, -5.62),
    (("1/2", "1"), 20): (-24.54, -2.03), (("1/2", "1"), 30): (-23.75, -1.14),
    (("1/2", "1"), 50): (-25.19, -2.50), (("1/2", "1"), 75): (-25.09, -1.29),
    (("1/2", "1"), 100): (-25.41, -1.18),
    (("1", "0"), 20): (-29.07, -8.12),   (("1", "0"), 30): (-28.03, -7.08),
    (("1", "0"), 50): (-32.25, -9.68),   (("1", "0"), 75): (-31.25, -8.66),
    (("1", "0"), 100): (-32.72, -8.50),
    (("1", "1"), 20): (-25.00, -2.00),   (("1", "1"), 30): (-26.00, -2.00),
    (("1", "1"), 50): (-27.00, -2.00),   (("1", "1"), 75): (-27.00, -2.00),
    (("1", "1"), 100): (-28.00, -2.00),
}
TABLE_S2_REPL_N = {
    (("0", "0"), 20): (-7.35, -0.31),  (("0", "0"), 30): (-6.05, 0.21),
    (("0", "0"), 50): (-3.69, 2.88),   (("0", "0"), 75): (-5.42, 1.42),
    (("0", "0"), 100): (-5.25, 1.79),  (("0", "0"), 120): (-6.07, 1.05),
    (("0", "1"), 20): (2.50, 6.41),    (("0", "1"), 30): (2.29, 6.67),
    (("0", "1"), 50): (4.31, 9.19),    (("0", "1"), 75): (3.08, 8.05),
    (("0", "1"), 100): (4.03, 8.94),   (("0", "1"), 120): (3.12, 8.96),
    (("1/2", "0"), 20): (-30.16, -5.62), (("1/2", "0"), 30): (-30.63, -5.62),
    (("1/2", "0"), 50): (-30.57, -6.81), (("1/2", "0"), 75): (-32.46, -6.54),
    (("1/2", "0"), 100): (-32.07, -5.75), (("1/2", "0"), 120): (-32.61, -6.22),
    (("1/2", "1"), 20): (-24.22, -1.71), (("1/2", "1"), 30): (-25.32, -1.14),
    (("1/2", "1"), 50): (-25.07, -0.75), (("1/2", "1"), 75): (-25.09, -1.66),
    (("1/2", "1"), 100): (-26.00, -0.25), (("1/2", "1"), 120): (-26.39, 1.28),
    (("1", "0"), 20): (-27.97, -7.50),   (("1", "0"), 30): (-29.69, -8.75),
    (("1", "0"), 50): (-30.13, -8.87),   (("1", "0"), 75): (-32.67, -9.16),
    (("1", "0"), 100): (-34.13, -9.43),  (("1", "0"), 120): (-33.47, -9.71),
    (("1", "1"), 20): (-25.00, -2.00),   (("1", "1"), 30): (-26.00, -2.00),
    (("1", "1"), 50): (-27.00, -2.00),   (("1", "1"), 75): (-28.00, -2.00),
    (("1", "1"), 100): (-28.00, -2.00),  (("1", "1"), 120): (-29.00, -2.00),
}


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "axes.labelcolor": PAL["ink"],
        "axes.edgecolor": "#B0BEC5",
        "axes.linewidth": 0.72,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "xtick.color": PAL["ink"],
        "ytick.color": PAL["ink"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
    })


def draw_node(ax, x, y, label, kind="act", r=0.105):
    if kind == "drv":
        ax.add_patch(Circle((x, y), r * 1.18, facecolor="white", edgecolor=PAL["navy"], lw=1.05, zorder=6))
        ax.add_patch(Circle((x, y), r * 0.88, facecolor=PAL["blue_bg"], edgecolor=PAL["navy"], lw=0.85, zorder=7))
        ax.text(x, y, label, ha="center", va="center", fontsize=7.4, fontweight="bold", color=PAL["navy"], zorder=8)
    elif kind == "act":
        ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=PAL["ink"], lw=0.95, zorder=6))
        ax.text(x, y, label, ha="center", va="center", fontsize=7.4, fontweight="bold", color=PAL["ink"], zorder=7)
    elif kind == "zero":
        ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=PAL["muted"], lw=0.85, ls="--", zorder=6))
        ax.text(x, y, label, ha="center", va="center", fontsize=7.4, color=PAL["muted"], zorder=7)


def draw_motif_icon(ax, x0, y0, n_tail, n_head, color, dx=2.0, dy=0.22):
    if n_tail == 1:
        t_pts = [(x0 - dx * 0.55, y0, "-")]
    elif n_tail == "mix":
        t_pts = [(x0 - dx * 0.55, y0 + dy * 0.55, "-"), (x0 - dx * 0.55, y0 - dy * 0.55, ":")]
    else:
        t_pts = [(x0 - dx * 0.55, y0 + dy * 0.55, "-"), (x0 - dx * 0.55, y0 - dy * 0.55, "-")]
    if n_head == 1:
        h_pts = [(x0 + dx * 0.55, y0)]
    else:
        h_pts = [(x0 + dx * 0.55, y0 + dy * 0.55), (x0 + dx * 0.55, y0 - dy * 0.55)]
    mid = (x0, y0)
    for tx, ty, ls in t_pts:
        ax.plot([tx, mid[0]], [ty, mid[1]], color=color, lw=0.95, ls=ls, zorder=5, clip_on=False)
    for hx, hy in h_pts:
        ax.annotate(
            "", xy=(hx, hy), xytext=mid,
            arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.22", color=color, lw=0.95, shrinkA=0, shrinkB=2.2),
            zorder=5, clip_on=False,
        )
    for tx, ty, ls in t_pts:
        ax.scatter([tx], [ty], s=10, facecolor="white", edgecolor=color, lw=0.9,
                   alpha=0.65 if ls == ":" else 1.0, zorder=6, clip_on=False)
    for hx, hy in h_pts:
        ax.scatter([hx], [hy], s=10, facecolor=color, edgecolor=color, lw=0.6, zorder=6, clip_on=False)


def build_fig2(data_dir: Path | None, out_pdf: Path, out_png: Path | None = None) -> None:
    """5-panel Fig. 2 with self-contained legends, Eq. (9) axis alignment, and 0-100% scale."""
    configure_style()
    fig = plt.figure(figsize=(7.35, 7.35), facecolor="white")
    outer = GridSpec(3, 1, figure=fig, height_ratios=[0.86, 1.38, 0.98], hspace=0.48,
                     left=0.03, right=0.985, top=0.965, bottom=0.05)
    top_gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.09)
    mid_gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.42, 1.0], wspace=0.05)

    ax_a = fig.add_subplot(top_gs[0, 0])
    ax_b = fig.add_subplot(top_gs[0, 1])
    ax_c = fig.add_subplot(mid_gs[0, 0])
    ax_d = fig.add_subplot(mid_gs[0, 1])
    ax_e = fig.add_subplot(outer[2, 0])

    # =========================================================================
    # PANEL A: Four-node temporal separation (Delta = +1)
    # =========================================================================
    ax_a.set_xlim(0, 3.45)
    ax_a.set_ylim(0, 1.88)
    ax_a.set_aspect("equal")
    ax_a.axis("off")

    ax_a.text(0.0, 1.80, "A", fontsize=11.0, fontweight="bold", color=PAL["ink"], va="bottom")
    ax_a.text(0.22, 1.80, "Temporal separation (averaging overestimates)", fontsize=8.2,
              fontweight="bold", color=PAL["navy"], va="bottom")
    ax_a.text(0.22, 1.61, "Splitting shared-source outputs across windows decouples nodes 3 and 4",
              fontsize=6.6, color=PAL["slate"], va="bottom")

    ax_a.text(0.75, 1.43, "Window 1", ha="center", va="center", fontsize=7.3, fontweight="bold", color=PAL["navy"])
    ax_a.add_patch(mpatches.Polygon([[0.10, 0.78], [0.10, 1.08], [1.26, 1.32], [1.26, 0.76]],
                                    closed=True, facecolor=PAL["blue_bg"], edgecolor=PAL["blue"], lw=0.85, alpha=0.92, zorder=2))
    p1, p2, p3, p4 = (0.30, 0.93), (1.10, 1.18), (1.10, 0.89), (1.10, 0.58)
    draw_node(ax_a, *p1, "1", kind="drv")
    draw_node(ax_a, *p2, "2", kind="drv")
    draw_node(ax_a, *p3, "3", kind="act")
    draw_node(ax_a, *p4, "4", kind="zero")
    mx, my = 0.70, 0.98
    ax_a.plot([p1[0] + 0.13, mx], [p1[1], my], color=PAL["blue"], lw=1.1, zorder=4)
    ax_a.scatter([mx], [my], s=13, color=PAL["blue"], zorder=5)
    ax_a.annotate("", xy=(p2[0] - 0.13, p2[1] - 0.02), xytext=(mx, my),
                  arrowprops=dict(arrowstyle="-|>,head_width=0.17,head_length=0.25", color=PAL["blue"], lw=1.05), zorder=4)
    ax_a.annotate("", xy=(p3[0] - 0.12, p3[1] + 0.01), xytext=(mx, my),
                  arrowprops=dict(arrowstyle="-|>,head_width=0.17,head_length=0.25", color=PAL["blue"], lw=1.05), zorder=4)

    ax_a.annotate("", xy=(1.86, 0.92), xytext=(1.54, 0.92),
                  arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.26", color=PAL["slate"], lw=1.0), zorder=4)

    dx_w = 1.88
    ax_a.text(0.75 + dx_w, 1.43, "Window 2", ha="center", va="center", fontsize=7.3, fontweight="bold", color=PAL["navy"])
    ax_a.add_patch(mpatches.Polygon([[0.10 + dx_w, 0.78], [0.10 + dx_w, 1.08], [1.26 + dx_w, 1.32], [1.26 + dx_w, 0.45]],
                                    closed=True, facecolor=PAL["blue_bg"], edgecolor=PAL["blue"], lw=0.85, alpha=0.82, zorder=2))
    q1, q2, q3, q4 = (p1[0] + dx_w, p1[1]), (p2[0] + dx_w, p2[1]), (p3[0] + dx_w, p3[1]), (p4[0] + dx_w, p4[1])
    draw_node(ax_a, *q1, "1", kind="drv")
    draw_node(ax_a, *q2, "2", kind="drv")
    draw_node(ax_a, *q3, "3", kind="act")
    draw_node(ax_a, *q4, "4", kind="act")
    mx2, my2 = 0.70 + dx_w, 0.90
    ax_a.plot([q1[0] + 0.13, mx2], [q1[1], my2], color=PAL["blue"], lw=1.1, zorder=4)
    ax_a.scatter([mx2], [my2], s=13, color=PAL["blue"], zorder=5)
    ax_a.annotate("", xy=(q2[0] - 0.13, q2[1] - 0.03), xytext=(mx2, my2),
                  arrowprops=dict(arrowstyle="-|>,head_width=0.17,head_length=0.25", color=PAL["blue"], lw=1.05, connectionstyle="arc3,rad=-0.12"), zorder=4)
    ax_a.annotate("", xy=(q4[0] - 0.12, q4[1] + 0.03), xytext=(mx2, my2),
                  arrowprops=dict(arrowstyle="-|>,head_width=0.17,head_length=0.25", color=PAL["blue"], lw=1.05, connectionstyle="arc3,rad=0.12"), zorder=4)

    ax_a.add_patch(FancyBboxPatch((0.08, 0.07), 3.28, 0.30, boxstyle="round,pad=0.02,rounding_size=0.08",
                                  facecolor=PAL["blue_bg"], edgecolor=PAL["blue"], lw=0.85, zorder=2))
    ax_a.text(1.72, 0.22, r"Ordered $m^\star_{\mathrm{sw}} = 2$  |  Averaged $m^\star_{\mathrm{avg}} = 3$  |  $\Delta = +1$ (saving)",
              ha="center", va="center", fontsize=6.7, fontweight="bold", color=PAL["navy"], zorder=5)

    # =========================================================================
    # PANEL B: Four-node sequential blockage (Delta = -1)
    # =========================================================================
    ax_b.set_xlim(0, 3.45)
    ax_b.set_ylim(0, 1.88)
    ax_b.set_aspect("equal")
    ax_b.axis("off")

    ax_b.text(0.0, 1.80, "B", fontsize=11.0, fontweight="bold", color=PAL["ink"], va="bottom")
    ax_b.text(0.22, 1.80, "Sequential blockage (averaging underestimates)", fontsize=8.2,
              fontweight="bold", color=PAL["red"], va="bottom")
    ax_b.text(0.22, 1.61, r"For $D=\{1,2\}$, node 3 stays at zero in Window 1, silencing $\{2,3\}\rightarrow 4$",
              fontsize=6.6, color=PAL["slate"], va="bottom")

    b1, b2, b3, b4 = (0.24, 1.15), (0.24, 0.67), (0.82, 0.91), (1.36, 0.91)
    ax_b.text(0.78, 1.43, "Window 1 (zero flux)", ha="center", va="center", fontsize=7.3, fontweight="bold", color=PAL["slate"])
    ax_b.add_patch(mpatches.Polygon([[0.10, 0.53], [0.10, 0.80], [0.82, 1.07], [1.49, 1.05], [1.49, 0.77]],
                                    closed=True, facecolor="#F3F5F7", edgecolor=PAL["muted"], lw=0.85, ls="--", alpha=0.92, zorder=2))
    draw_node(ax_b, *b1, "1", kind="drv")
    draw_node(ax_b, *b2, "2", kind="drv")
    draw_node(ax_b, *b3, "3", kind="zero")
    draw_node(ax_b, *b4, "4", kind="zero")
    mb1x, mb1y = 1.06, 0.85
    ax_b.plot([b2[0] + 0.13, mb1x], [b2[1] + 0.02, mb1y], color=PAL["muted"], lw=1.0, ls="--", zorder=4)
    ax_b.plot([b3[0] + 0.11, mb1x], [b3[1] - 0.02, mb1y], color=PAL["muted"], lw=1.0, ls="--", zorder=4)
    ax_b.scatter([mb1x], [mb1y], s=12, color=PAL["muted"], zorder=5)
    ax_b.annotate("", xy=(b4[0] - 0.11, b4[1] - 0.01), xytext=(mb1x, mb1y),
                  arrowprops=dict(arrowstyle="-|>,head_width=0.17,head_length=0.25", color=PAL["muted"], lw=1.0, ls="--"), zorder=4)

    ax_b.annotate("", xy=(1.88, 0.91), xytext=(1.58, 0.91),
                  arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.26", color=PAL["slate"], lw=1.0), zorder=4)

    dx_b = 1.88
    ax_b.text(0.78 + dx_b, 1.43, "Window 2 (too late for 4)", ha="center", va="center", fontsize=7.3, fontweight="bold", color=PAL["red"])
    ax_b.add_patch(mpatches.Polygon([[0.10 + dx_b, 0.53], [0.10 + dx_b, 1.29], [0.96 + dx_b, 1.06], [0.96 + dx_b, 0.76]],
                                    closed=True, facecolor=PAL["red_bg"], edgecolor=PAL["red"], lw=0.85, alpha=0.92, zorder=2))
    c1, c2, c3, c4 = (b1[0] + dx_b, b1[1]), (b2[0] + dx_b, b2[1]), (b3[0] + dx_b, b3[1]), (b4[0] + dx_b, b4[1])
    draw_node(ax_b, *c1, "1", kind="drv")
    draw_node(ax_b, *c2, "2", kind="drv")
    draw_node(ax_b, *c3, "3", kind="act")
    draw_node(ax_b, *c4, "4", kind="zero")
    mb2x, mb2y = 0.52 + dx_b, 0.91
    ax_b.plot([c1[0] + 0.12, mb2x], [c1[1] - 0.04, mb2y], color=PAL["red"], lw=1.1, zorder=4)
    ax_b.plot([c2[0] + 0.12, mb2x], [c2[1] + 0.04, mb2y], color=PAL["red"], lw=1.1, zorder=4)
    ax_b.scatter([mb2x], [mb2y], s=13, color=PAL["red"], zorder=5)
    ax_b.annotate("", xy=(c3[0] - 0.11, c3[1]), xytext=(mb2x, mb2y),
                  arrowprops=dict(arrowstyle="-|>,head_width=0.17,head_length=0.25", color=PAL["red"], lw=1.1), zorder=4)

    ax_b.add_patch(FancyBboxPatch((0.08, 0.07), 3.28, 0.30, boxstyle="round,pad=0.02,rounding_size=0.08",
                                  facecolor=PAL["red_bg"], edgecolor=PAL["red"], lw=0.85, zorder=2))
    ax_b.text(1.72, 0.22, r"$D=\{1,2\}$ fails: $m^\star_{\mathrm{sw}} = 3$  |  $m^\star_{\mathrm{avg}} = 2$  |  $\Delta = -1$ (cost)",
              ha="center", va="center", fontsize=6.5, fontweight="bold", color=PAL["red_dark"], zorder=5)

    # =========================================================================
    # Data loading (CSV when available, verified SI Table S1/S2 fallback otherwise)
    # =========================================================================
    def load_synthetic(csv_path: Path):
        by_g = defaultdict(list)
        by_gn = defaultdict(list)
        counts = defaultdict(lambda: [0, 0, 0, 0])
        with csv_path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (r["tail"], r["head"])
                n = int(r["n"])
                dmin = int(r["dmin"])
                dmax = int(r["dmax"])
                by_g[key].append((Fraction(100 * dmin, n), Fraction(100 * dmax, n)))
                by_gn[(key, n)].append((Fraction(100 * dmin, n), Fraction(100 * dmax, n)))
                if dmin > 0:
                    counts[key][0] += 1
                elif dmax < 0:
                    counts[key][1] += 1
                elif dmin == 0 and dmax == 0:
                    counts[key][2] += 1
                else:
                    counts[key][3] += 1

        def agg(vals):
            k = len(vals)
            lo = sum((v[0] for v in vals), Fraction(0)) / k
            hi = sum((v[1] for v in vals), Fraction(0)) / k
            return math.floor(lo * 100) / 100.0, math.ceil(hi * 100) / 100.0

        return {k: agg(v) for k, v in by_g.items()}, {k: agg(v) for k, v in by_gn.items()}, counts

    def try_resolve_csv(candidates: list[Path]) -> Path | None:
        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    prim_csv = try_resolve_csv([data_dir / "reproduction" / "pairs.csv", data_dir / "primary.csv"]) if data_dir else None
    repl_csv = try_resolve_csv([data_dir / "validation" / "pairs.csv", data_dir / "replication.csv"]) if data_dir else None
    if prim_csv and repl_csv:
        prim_pool, prim_n, prim_cnt = load_synthetic(prim_csv)
        repl_pool, repl_n, repl_cnt = load_synthetic(repl_csv)
    else:
        prim_pool, prim_n, prim_cnt = TABLE_S1_PRIMARY_POOL, TABLE_S2_PRIMARY_N, TABLE_S1_PRIMARY_CNT
        repl_pool, repl_n, repl_cnt = TABLE_S1_REPL_POOL, TABLE_S2_REPL_N, TABLE_S1_REPL_CNT

    rows = [
        (("0", "1"),   "Single-tail, two-head",    1,     2),
        (("0", "0"),   "Single-tail, single-head", 1,     1),
        (("1/2", "1"), "Mixed-tail, two-head",     "mix", 2),
        (("1", "1"),   "Two-tail, two-head",       2,     2),
        (("1/2", "0"), "Mixed-tail, single-head",  "mix", 1),
        (("1", "0"),   "Two-tail, single-head",    2,     1),
    ]
    y_positions = [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]

    # =========================================================================
    # PANEL C: Pooled mean driver-count gap intervals
    # =========================================================================
    ax_c.set_xlim(-58.0, 12.5)
    ax_c.set_ylim(-0.62, 6.25)
    ax_c.axvline(0.0, color=PAL["ink"], lw=0.95, zorder=2)
    for gx in (-30, -20, -10, 10):
        ax_c.axvline(gx, color=PAL["grid"], lw=0.65, zorder=0)

    ax_c.text(-58.0, 6.55, "C", fontsize=11.0, fontweight="bold", color=PAL["ink"], va="bottom")
    ax_c.text(-54.2, 6.55, "Pooled mean driver-count gap (pp)", fontsize=8.3, fontweight="bold", color=PAL["navy"], va="bottom")

    handles_c = [
        Line2D([0], [0], color=PAL["ink"], lw=2.2, marker="o", markersize=3.4, label=r"Primary ($n\leq 100$; 960)"),
        Line2D([0], [0], color=PAL["ink"], lw=1.3, ls="--", marker="s", markerfacecolor="white", markersize=3.4, label=r"Replication ($n\leq 120$; 1,152)"),
    ]
    ax_c.legend(handles=handles_c, loc="upper left", bbox_to_anchor=(0.03, 1.03), ncol=2,
                frameon=False, fontsize=6.4, handlelength=1.5, columnspacing=0.9)

    ax_c.text(-57.0, 5.62, "Structural group", fontsize=7.1, fontweight="bold", color=PAL["ink"], va="center", ha="left")
    ax_c.annotate("", xy=(-14.5, 5.62), xytext=(-1.2, 5.62),
                  arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.22", color=PAL["red"], lw=0.9))
    ax_c.text(-15.3, 5.62, "Costs", fontsize=6.7, fontweight="bold", color=PAL["red"], ha="right", va="center")
    ax_c.annotate("", xy=(9.8, 5.62), xytext=(1.2, 5.62),
                  arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.22", color=PAL["teal"], lw=0.9))
    ax_c.text(5.5, 5.88, "Saves", fontsize=6.7, fontweight="bold", color=PAL["teal"], ha="center", va="center")

    for idx, (key, label, mt, mh) in enumerate(rows):
        y = y_positions[idx]
        p_lo, p_hi = prim_pool[key]
        r_lo, r_hi = repl_pool[key]
        if idx % 2 == 0:
            ax_c.axhspan(y - 0.45, y + 0.45, facecolor="#F7F9FB", zorder=0)

        col = PAL["teal"] if p_lo > 0 else (PAL["red"] if p_hi < 0 else PAL["slate"])
        ax_c.text(-57.0, y, label, fontsize=7.1, fontweight="bold" if (p_lo > 0 or p_hi < 0) else "normal",
                  color=PAL["ink"], va="center", ha="left")
        draw_motif_icon(ax_c, -35.8, y, mt, mh, col, dx=2.4, dy=0.23)

        yp = y + 0.13
        ax_c.plot([p_lo, p_hi], [yp, yp], color=col, lw=2.2, solid_capstyle="butt", zorder=4)
        ax_c.scatter([p_lo, p_hi], [yp, yp], color=col, s=14, zorder=5, linewidths=0)

        yr = y - 0.14
        ax_c.plot([r_lo, r_hi], [yr, yr], color=col, lw=1.3, ls="--", alpha=0.88, zorder=4)
        ax_c.scatter([r_lo, r_hi], [yr, yr], facecolor="white", edgecolor=col, s=13, marker="s", lw=0.9, zorder=5)

    ax_c.set_xticks([-30, -20, -10, 0, 10])
    ax_c.set_xticklabels(["−30", "−20", "−10", "0", "+10"])
    ax_c.set_yticks([])
    for sp in ("top", "right", "left"):
        ax_c.spines[sp].set_visible(False)
    ax_c.spines["bottom"].set_bounds(-32, 11.5)
    ax_c.set_xlabel(r"Mean gap $\langle\Delta\rangle_{\mathcal{G}}$ (pp)", labelpad=3)
    ax_c.xaxis.set_label_coords(0.65, -0.14)

    # =========================================================================
    # PANEL D: 6x6 Size-by-Group Sign Matrix
    # =========================================================================
    sizes = [20, 30, 50, 75, 100, 120]
    ax_d.set_xlim(-0.55, 5.55)
    ax_d.set_ylim(-0.62, 6.25)
    ax_d.axis("off")

    ax_d.text(-0.55, 6.55, "D", fontsize=11.0, fontweight="bold", color=PAL["ink"], va="bottom")
    ax_d.text(-0.18, 6.55, "Verified sign at every size $n$", fontsize=8.3, fontweight="bold", color=PAL["navy"], va="bottom")
    ax_d.text(-0.18, 6.08, "32 pairs/run/cell · primary then replication", fontsize=6.6, color=PAL["slate"], va="bottom")

    for j, n in enumerate(sizes):
        ax_d.text(j, 5.62, str(n), ha="center", va="center", fontsize=7.2, fontweight="bold", color=PAL["ink"])

    def sign_char(bounds):
        lo, hi = bounds
        if lo > 0:
            return "+"
        if hi < 0:
            return "−"
        return "?"

    for idx, (key, _, _, _) in enumerate(rows):
        y = y_positions[idx]
        for j, n in enumerate(sizes):
            sr = sign_char(repl_n[(key, n)])
            if n <= 100:
                sp = sign_char(prim_n[(key, n)])
                cell_txt = f"{sp} {sr}"
                if sp == "+" and sr == "+":
                    fc, ec, tc = PAL["teal_bg"], PAL["teal"], PAL["teal"]
                elif sp == "−" and sr == "−":
                    fc, ec, tc = PAL["red_bg"], PAL["red"], PAL["red_dark"]
                else:
                    fc, ec, tc = PAL["cool_bg"], PAL["rule"], PAL["slate"]
            else:
                if key == ("1/2", "1") and sr == "?":
                    cell_txt = "?→−*"
                    fc, ec, tc = PAL["cool_bg"], PAL["red"], PAL["red_dark"]
                else:
                    cell_txt = sr
                    if sr == "+":
                        fc, ec, tc = PAL["teal_bg"], PAL["teal"], PAL["teal"]
                    elif sr == "−":
                        fc, ec, tc = PAL["red_bg"], PAL["red"], PAL["red_dark"]
                    else:
                        fc, ec, tc = PAL["cool_bg"], PAL["rule"], PAL["slate"]
            ax_d.add_patch(FancyBboxPatch((j - 0.44, y - 0.38), 0.88, 0.76,
                                          boxstyle="round,pad=0.01,rounding_size=0.10",
                                          facecolor=fc, edgecolor=ec, lw=0.68, zorder=2))
            fs_cell = 6.5 if "→" in cell_txt else 7.5
            ax_d.text(j, y, cell_txt, ha="center", va="center", fontsize=fs_cell, fontweight="bold", color=tc, zorder=4)

    ax_d.text(2.5, -0.95, r"+ switching saves  ·  − switching costs  ·  ? standard unresolved",
              ha="center", va="center", fontsize=6.3, color=PAL["slate"])
    ax_d.text(2.5, -1.30, r"$n=120$ replication only (* extended avg. search: $-1.64$ pp)",
              ha="center", va="center", fontsize=6.2, style="italic", color=PAL["slate"])

    # =========================================================================
    # PANEL E: Individual pair outcomes across both runs (with legend + 0-100% axis)
    # =========================================================================
    ax_e.set_xlim(-35.0, 100.0)
    ax_e.set_ylim(-1.15, 6.45)
    ax_e.axis("off")

    ax_e.text(-35.0, 6.55, "E", fontsize=11.0, fontweight="bold", color=PAL["ink"], va="bottom")
    ax_e.text(-31.8, 6.55, "Individual pair outcomes across primary and replication runs",
              fontsize=8.3, fontweight="bold", color=PAL["navy"], va="bottom")
    ax_e.text(99.5, 6.55, "352 pairs / group (2,112 total)", fontsize=6.7, color=PAL["slate"], ha="right", va="bottom")

    # Color-swatch legend aligned over the stacked bar area [0, 58]
    bar_x0, bar_w = 0.0, 58.0
    leg_items = [
        (0.5,  PAL["teal"],      "Saves"),
        (14.5, PAL["red"],       "Costs"),
        (28.0, PAL["amber_mid"], "Tie"),
        (39.5, PAL["cool_gray"], "Unresolved"),
    ]
    for lx, lcol, llbl in leg_items:
        ax_e.add_patch(mpatches.Rectangle((lx, 5.62), 2.5, 0.34, facecolor=lcol, edgecolor="none", zorder=4))
        ax_e.text(lx + 3.4, 5.79, llbl, ha="left", va="center", fontsize=6.6, color=PAL["ink"])

    col_xs = [65.5, 75.5, 84.5, 95.0]
    col_hdrs = [("Saves", PAL["teal"]), ("Costs", PAL["red_dark"]), ("Tie", PAL["amber_dark"]), ("Unresolved", PAL["slate"])]
    for cx, (ch, cc) in zip(col_xs, col_hdrs):
        ax_e.text(cx, 5.79, ch, ha="center", va="center", fontsize=7.0, fontweight="bold", color=cc)

    for idx, (key, label, _, _) in enumerate(rows):
        y = y_positions[idx]
        c_save = prim_cnt[key][0] + repl_cnt[key][0]
        c_cost = prim_cnt[key][1] + repl_cnt[key][1]
        c_tie = prim_cnt[key][2] + repl_cnt[key][2]
        c_unr = prim_cnt[key][3] + repl_cnt[key][3]
        tot = c_save + c_cost + c_tie + c_unr

        if idx % 2 == 0:
            ax_e.axhspan(y - 0.44, y + 0.44, facecolor="#F7F9FB", zorder=0)

        ax_e.text(-34.2, y, label, fontsize=7.1, fontweight="bold" if key != ("0", "0") else "normal",
                  color=PAL["ink"], va="center", ha="left")

        segs = [(c_save, PAL["teal"]), (c_cost, PAL["red"]), (c_tie, PAL["amber_mid"]), (c_unr, PAL["cool_gray"])]
        cur = bar_x0
        for val, scol in segs:
            if val > 0:
                w = bar_w * (val / tot)
                ax_e.add_patch(mpatches.Rectangle((cur, y - 0.27), w, 0.54, facecolor=scol, edgecolor="white", lw=0.45, zorder=3))
                cur += w

        ax_e.text(col_xs[0], y, str(c_save), ha="center", va="center", fontsize=7.1,
                  fontweight="bold" if c_save > 0 else "normal", color=PAL["teal"] if c_save > 0 else PAL["muted"])
        ax_e.text(col_xs[1], y, str(c_cost), ha="center", va="center", fontsize=7.1,
                  fontweight="bold" if c_cost > 0 else "normal", color=PAL["red_dark"] if c_cost > 0 else PAL["muted"])
        ax_e.text(col_xs[2], y, str(c_tie), ha="center", va="center", fontsize=7.0,
                  color=PAL["amber_dark"] if c_tie > 0 else PAL["muted"])
        ax_e.text(col_xs[3], y, str(c_unr), ha="center", va="center", fontsize=7.0, color=PAL["slate"])

    # Bottom 0%-100% scale under the stacked bars
    y_axis = -0.60
    ax_e.plot([bar_x0, bar_x0 + bar_w], [y_axis, y_axis], color="#B0BEC5", lw=0.72, zorder=3)
    for pct in (0, 25, 50, 75, 100):
        tx = bar_x0 + bar_w * (pct / 100.0)
        ax_e.plot([tx, tx], [y_axis, y_axis - 0.13], color="#B0BEC5", lw=0.72, zorder=3)
        ax_e.text(tx, y_axis - 0.22, f"{pct}%", ha="center", va="top", fontsize=6.5, color=PAL["slate"])

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=240, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def build_fig3(out_pdf: Path, out_png: Path | None = None) -> None:
    """PNAS Fig. 3: unified metabolic pathway title, distinct mandatory/paired driver markers, complete 4-style reaction key."""
    configure_style()
    fig = plt.figure(figsize=(7.55, 4.05), facecolor="white")
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def txt(x, y, s, **kw):
        return ax.text(x, y, s, va="center", **kw)

    geom: dict[str, tuple[str, float, float, float, float]] = {}

    def metabolite(name, xy, w, h, lbl, kind="norm"):
        x, y = xy
        is_drv = kind in ("drv_req", "drv_pair")
        mult_w = 1.14 if is_drv else 1.0
        mult_h = 1.24 if is_drv else 1.0
        geom[name] = ("ellipse", x, y, w * mult_w / 2.0, h * mult_h / 2.0)
        if kind == "drv_req":
            # Solid double teal ring = mandatory driver (NADP+)
            ax.add_patch(Ellipse((x, y), w * 1.14, h * 1.24, facecolor="white", edgecolor=PAL["teal"], lw=1.10, zorder=5))
            ax.add_patch(Ellipse((x, y), w * 0.96, h * 1.02, facecolor=PAL["teal_bg"], edgecolor=PAL["teal"], lw=0.85, zorder=6))
            txt(x, y, lbl, ha="center", color=PAL["teal"], fontsize=6.6, fontweight="bold", zorder=7)
        elif kind == "drv_pair":
            # Dashed outer + solid inner teal ring = choose one of {6PGL, G6P}
            ax.add_patch(Ellipse((x, y), w * 1.16, h * 1.26, facecolor="white", edgecolor=PAL["teal"], lw=1.05, ls="--", zorder=5))
            ax.add_patch(Ellipse((x, y), w * 0.96, h * 1.02, facecolor=PAL["teal_bg"], edgecolor=PAL["teal"], lw=0.80, zorder=6))
            txt(x, y, lbl, ha="center", color=PAL["teal"], fontsize=6.5, fontweight="bold", zorder=7)
        elif kind == "xu5p":
            ax.add_patch(Ellipse((x, y), w, h, facecolor=PAL["red_bg"], edgecolor=PAL["red"], lw=1.35, zorder=6))
            txt(x, y, lbl, ha="center", color=PAL["red_dark"], fontsize=6.7, fontweight="bold", zorder=7)
        elif kind == "e4p":
            ax.add_patch(Ellipse((x, y), w, h, facecolor=PAL["blue_bg"], edgecolor=PAL["navy"], lw=1.35, zorder=6))
            txt(x, y, lbl, ha="center", color=PAL["navy"], fontsize=6.7, fontweight="bold", zorder=7)
        else:
            ax.add_patch(Ellipse((x, y), w, h, facecolor="white", edgecolor=PAL["slate"], lw=0.85, zorder=6))
            txt(x, y, lbl, ha="center", color=PAL["ink"], fontsize=6.4, zorder=7)

    def rxn(name, xy, w, h, lbl, mode="rev2"):
        x, y = xy
        geom[name] = ("box", x, y, w / 2.0 + 0.002, h / 2.0 + 0.002)
        if mode == "rev2":
            fc, ec, tc, ls = "#E6F1F7", PAL["blue"], PAL["navy"], "-"
        elif mode == "rev23":
            fc, ec, tc, ls = PAL["amber_bg"], PAL["amber"], PAL["amber_dark"], "-"
        elif mode == "abs2":
            fc, ec, tc, ls = "#F1F5F9", PAL["slate"], PAL["slate"], "--"
        else:
            fc, ec, tc, ls = "#DCEAF2", PAL["navy"], PAL["navy"], "-"
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.002,rounding_size=0.008",
                                    facecolor=fc, edgecolor=ec, lw=0.95, ls=ls, zorder=6))
        txt(x, y, lbl, ha="center", color=tc, fontsize=6.2, fontweight="bold", zorder=7)

    def _boundary_pt(name: str, tx: float, ty: float, pad: float = 0.003) -> tuple[float, float]:
        kind, cx, cy, rx, ry = geom[name]
        dx, dy = tx - cx, ty - cy
        if dx == 0 and dy == 0:
            return cx, cy
        if kind == "ellipse":
            t = 1.0 / math.hypot(dx / (rx + pad), dy / (ry + pad))
        else:
            tx_s = (rx + pad) / abs(dx) if abs(dx) > 1e-9 else 1e9
            ty_s = (ry + pad) / abs(dy) if abs(dy) > 1e-9 else 1e9
            t = min(tx_s, ty_s)
        return cx + dx * t, cy + dy * t

    def connect(src: str, dst: str, color=PAL["blue"], rad=0.0, lw=1.0, ls="-"):
        _, sx, sy, _, _ = geom[src]
        _, dx, dy, _, _ = geom[dst]
        p0 = _boundary_pt(src, dx, dy, pad=0.002)
        p1 = _boundary_pt(dst, sx, sy, pad=0.003)
        ax.add_patch(FancyArrowPatch(
            p0, p1, connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=4.2,head_width=2.6",
            color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=8
        ))

    # =========================================================================
    # PANEL A: Switching metabolic pathway model across three windows
    # =========================================================================
    txt(0.005, 0.962, "A", fontsize=11.0, fontweight="bold", color=PAL["ink"])
    txt(0.032, 0.962, "Switching metabolic pathway model across three windows", fontsize=8.3, fontweight="bold", color=PAL["navy"])

    # Row 1 legend: Metabolite roles
    lx, ly1 = 0.012, 0.905
    ax.add_patch(Ellipse((lx + 0.012, ly1), 0.023, 0.031, facecolor="white", edgecolor=PAL["teal"], lw=0.90, zorder=5))
    ax.add_patch(Ellipse((lx + 0.012, ly1), 0.017, 0.023, facecolor=PAL["teal_bg"], edgecolor=PAL["teal"], lw=0.70, zorder=6))
    txt(lx + 0.028, ly1, r"NADP$^+$ (req.)", fontsize=6.1, color=PAL["teal"], fontweight="bold")

    ax.add_patch(Ellipse((lx + 0.140, ly1), 0.023, 0.031, facecolor="white", edgecolor=PAL["teal"], lw=0.85, ls="--", zorder=5))
    ax.add_patch(Ellipse((lx + 0.140, ly1), 0.017, 0.023, facecolor=PAL["teal_bg"], edgecolor=PAL["teal"], lw=0.65, zorder=6))
    txt(lx + 0.156, ly1, "6PGL or G6P (pick 1)", fontsize=6.1, color=PAL["teal"], fontweight="bold")

    ax.add_patch(Ellipse((lx + 0.324, ly1), 0.019, 0.026, facecolor=PAL["red_bg"], edgecolor=PAL["red"], lw=1.1, zorder=6))
    txt(lx + 0.339, ly1, "+Xu5P (12→11)", fontsize=6.1, color=PAL["red_dark"])

    ax.add_patch(Ellipse((lx + 0.456, ly1), 0.019, 0.026, facecolor=PAL["blue_bg"], edgecolor=PAL["navy"], lw=1.1, zorder=6))
    txt(lx + 0.471, ly1, "+E4P (12→12)", fontsize=6.1, color=PAL["navy"])

    # Row 2 legend: Reaction window-behavior key (all 4 box styles)
    ly2 = 0.858
    rxn_key = [
        (0.012, "#E6F1F7", PAL["blue"],  "-",  "* Rev. W2"),
        (0.132, "#DCEAF2", PAL["navy"],  "-",  "Fixed (GND)"),
        (0.278, PAL["amber_bg"], PAL["amber"], "-", "‡ Rev. W2–3"),
        (0.422, "#F1F5F9", PAL["slate"], "--", "† Abs. W2"),
    ]
    for rx_x, rfc, rec, rls, rlbl in rxn_key:
        ax.add_patch(FancyBboxPatch((rx_x, ly2 - 0.011), 0.020, 0.022, boxstyle="round,pad=0.001,rounding_size=0.004",
                                    facecolor=rfc, edgecolor=rec, lw=0.85, ls=rls, zorder=6))
        txt(rx_x + 0.026, ly2, rlbl, fontsize=6.0, color=PAL["slate"])

    ax.add_patch(FancyBboxPatch((0.008, 0.528), 0.556, 0.292, boxstyle="round,pad=0.004,rounding_size=0.014",
                                facecolor=PAL["card_bg"], edgecolor=PAL["grid"], lw=0.9, zorder=1))
    txt(0.018, 0.798, "Upstream oxidative & isomerase branch", fontsize=6.5, fontweight="bold", color=PAL["slate"], zorder=3)

    ax.add_patch(FancyBboxPatch((0.008, 0.155), 0.556, 0.348, boxstyle="round,pad=0.004,rounding_size=0.014",
                                facecolor=PAL["card_bg"], edgecolor=PAL["grid"], lw=0.9, zorder=1))
    txt(0.018, 0.482, "Coupled carbon-transfer module (all 3 reverse in Window 2)", fontsize=6.5, fontweight="bold", color=PAL["slate"], zorder=3)

    metabolite("G6P",   (0.530, 0.734), 0.048, 0.062, "G6P", kind="drv_pair")
    rxn("G6PDH",        (0.438, 0.734), 0.078, 0.056, "G6PDH2r*", mode="rev2")
    metabolite("6PGL",  (0.342, 0.734), 0.052, 0.062, "6PGL", kind="drv_pair")
    rxn("PGL",          (0.264, 0.734), 0.046, 0.056, "PGL†", mode="abs2")
    metabolite("6PGC",  (0.194, 0.734), 0.048, 0.062, "6PGC")
    rxn("GND",          (0.118, 0.734), 0.046, 0.056, "GND", mode="same")
    metabolite("Ru5P",  (0.044, 0.734), 0.048, 0.062, "Ru5P")

    metabolite("NADP",  (0.342, 0.580), 0.064, 0.062, r"NADP$^+$", kind="drv_req")
    metabolite("NADPH", (0.214, 0.580), 0.064, 0.062, "NADPH")
    rxn("RPI",          (0.044, 0.580), 0.046, 0.054, "RPI‡", mode="rev23")
    rxn("RPE",          (0.114, 0.580), 0.048, 0.054, "RPE*", mode="rev2")

    metabolite("R5P",   (0.044, 0.412), 0.048, 0.062, "R5P")
    rxn("TKT1",         (0.164, 0.412), 0.062, 0.056, "TKT1*", mode="rev2")
    metabolite("S7P",   (0.286, 0.412), 0.048, 0.062, "S7P")
    rxn("TALA",         (0.402, 0.412), 0.062, 0.056, "TALA*", mode="rev2")
    metabolite("F6P",   (0.524, 0.412), 0.048, 0.062, "F6P")
    metabolite("G3P",   (0.286, 0.308), 0.048, 0.062, "G3P")
    metabolite("Xu5P",  (0.114, 0.212), 0.056, 0.064, "Xu5P", kind="xu5p")
    rxn("TKT2",         (0.286, 0.212), 0.062, 0.056, "TKT2*", mode="rev2")
    metabolite("E4P",   (0.456, 0.212), 0.056, 0.064, "E4P", kind="e4p")

    connect("G6P", "G6PDH")
    connect("NADP", "G6PDH", rad=0.18)
    connect("G6PDH", "6PGL")
    connect("G6PDH", "NADPH", rad=0.10)
    connect("6PGL", "PGL", color=PAL["slate"], ls="--")
    connect("PGL", "6PGC", color=PAL["slate"], ls="--")
    connect("6PGC", "GND", color=PAL["navy"])
    connect("NADP", "GND", color=PAL["navy"], rad=-0.06)
    connect("GND", "Ru5P", color=PAL["navy"])
    connect("GND", "NADPH", color=PAL["navy"], rad=-0.16)
    connect("R5P", "RPI", color=PAL["amber"])
    connect("RPI", "Ru5P", color=PAL["amber"])
    connect("Ru5P", "RPE", rad=-0.12)
    connect("RPE", "Xu5P")
    connect("R5P", "TKT1")
    connect("Xu5P", "TKT1", rad=-0.12)
    connect("TKT1", "S7P")
    connect("TKT1", "G3P", rad=-0.14)
    connect("S7P", "TALA")
    connect("G3P", "TALA", rad=-0.14)
    connect("TALA", "F6P")
    connect("TALA", "E4P", rad=-0.14)
    connect("Xu5P", "TKT2")
    connect("E4P", "TKT2")
    connect("TKT2", "G3P")
    connect("TKT2", "F6P", rad=0.22)

    win_specs = [
        (0.008, 0.172, "Window 1  [0, 0.5)", "Shown directions", PAL["blue_bg"], PAL["navy"], PAL["navy"]),
        (0.200, 0.174, "Window 2  [0.5, 1)", "*, ‡ reversed; † absent", PAL["red_bg"], PAL["red"], PAL["red_dark"]),
        (0.394, 0.170, "Window 3  [1, 2)", "‡ reversed; others same", PAL["blue_bg"], PAL["navy"], PAL["navy"]),
    ]
    for wx, ww, wt, ws, fc, ec, tc in win_specs:
        ax.add_patch(FancyBboxPatch((wx, 0.022), ww, 0.105, boxstyle="round,pad=0.002,rounding_size=0.010",
                                    facecolor=fc, edgecolor=ec, lw=0.85, zorder=3))
        txt(wx + ww / 2, 0.092, wt, ha="center", fontsize=6.4, fontweight="bold", color=tc, zorder=4)
        txt(wx + ww / 2, 0.049, ws, ha="center", fontsize=6.0, color=PAL["slate"], zorder=4)
    txt(0.190, 0.075, "›", ha="center", fontsize=11, fontweight="bold", color=PAL["slate"])
    txt(0.384, 0.075, "›", ha="center", fontsize=11, fontweight="bold", color=PAL["slate"])

    ax.plot([0.578, 0.578], [0.02, 0.96], color=PAL["rule"], lw=0.75, ls=":")

    # =========================================================================
    # PANEL B: Transfer of the 12 average-optimal triples (out of 220)
    # =========================================================================
    txt(0.590, 0.962, "B", fontsize=11.0, fontweight="bold", color=PAL["ink"])
    txt(0.616, 0.962, "Transfer of the 12 average-optimal triples", fontsize=8.2, fontweight="bold", color=PAL["navy"])
    txt(0.616, 0.896, "Of 220 triples, 208 fail in both models; 12 reach dim. 12 in average",
        fontsize=6.3, color=PAL["slate"])

    third_cols = ["E4P", "F6P", "G3P", "R5P", "S7P", "Xu5P"]
    fixed_rows = [r"6PGL + NADP$^+$", r"G6P + NADP$^+$"]

    x_lbl = 0.592
    grid_x0 = 0.696
    col_w = 0.0475
    col_gap = 0.003
    row_ys = [0.650, 0.500]
    row_h = 0.125

    txt(x_lbl, 0.808, "Fixed pair", ha="left", fontsize=6.7, fontweight="bold", color=PAL["slate"])
    for j, cname in enumerate(third_cols):
        cx = grid_x0 + j * (col_w + col_gap) + col_w / 2
        txt(cx, 0.808, cname, ha="center", fontsize=6.9, fontweight="bold",
            color=PAL["red_dark"] if cname == "Xu5P" else PAL["ink"])

    for i, rlbl in enumerate(fixed_rows):
        ry = row_ys[i]
        txt(x_lbl, ry + row_h / 2, rlbl, ha="left", fontsize=6.7, fontweight="bold", color=PAL["ink"])
        for j, cname in enumerate(third_cols):
            cx = grid_x0 + j * (col_w + col_gap)
            is_fail = (cname == "Xu5P")
            fc = PAL["red_bg"] if is_fail else PAL["teal_bg"]
            ec = PAL["red"] if is_fail else PAL["teal"]
            tc = PAL["red_dark"] if is_fail else PAL["teal"]
            ax.add_patch(FancyBboxPatch((cx, ry), col_w, row_h, boxstyle="round,pad=0.001,rounding_size=0.009",
                                        facecolor=fc, edgecolor=ec, lw=1.15 if is_fail else 0.8, zorder=3))
            txt(cx + col_w / 2, ry + row_h * 0.52, "12→11" if is_fail else "12→12",
                ha="center", fontsize=6.6, fontweight="bold", color=tc, zorder=4)

    ax.add_patch(FancyBboxPatch((0.590, 0.365), 0.402, 0.095, boxstyle="round,pad=0.002,rounding_size=0.010",
                                facecolor=PAL["card_bg"], edgecolor=PAL["rule"], lw=0.8, zorder=2))
    txt(0.791, 0.413, "10 / 12 retain full dim.     ·     2 / 12 drop (−1, Xu5P)",
        ha="center", fontsize=6.8, fontweight="bold", color=PAL["teal"], zorder=4)

    ax.add_patch(FancyBboxPatch((0.590, 0.160), 0.402, 0.175, boxstyle="round,pad=0.002,rounding_size=0.012",
                                facecolor=PAL["red_bg"], edgecolor=PAL["red"], lw=1.0, zorder=2))
    txt(0.791, 0.287, "Pure-production invariant in Window 3 (both +Xu5P triples):",
        ha="center", fontsize=6.4, fontweight="bold", color=PAL["red_dark"], zorder=4)
    txt(0.791, 0.210, r"$x_{\mathrm{F6P}} + x_{\mathrm{S7P}} = x_{\mathrm{E4P}} + x_{\mathrm{G3P}}$",
        ha="center", fontsize=7.6, color=PAL["ink"], zorder=4)

    ax.add_patch(FancyBboxPatch((0.590, 0.022), 0.402, 0.105, boxstyle="round,pad=0.002,rounding_size=0.010",
                                facecolor=PAL["card_bg"], edgecolor=PAL["rule"], lw=0.8, zorder=2))
    txt(0.791, 0.075, "Identical across unit & flux-scaled weights; all 66 two-driver sets fail.",
        ha="center", fontsize=6.2, color=PAL["slate"], zorder=4)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=240, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=None, help="Optional directory with primary.csv and replication.csv")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for PDFs")
    ap.add_argument("--png-dir", type=Path, default=None, help="Optional PNG preview directory")
    ap.add_argument("--only", choices=("all", "fig2", "fig3"), default="all")
    args = ap.parse_args()

    if args.only in ("all", "fig2"):
        build_fig2(
            args.data_dir,
            args.out_dir / "fig2.pdf",
            (args.png_dir / "fig2.png") if args.png_dir else None,
        )
    if args.only in ("all", "fig3"):
        build_fig3(
            args.out_dir / "fig3.pdf",
            (args.png_dir / "fig3.png") if args.png_dir else None,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())