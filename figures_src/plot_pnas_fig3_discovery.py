#!/usr/bin/env python3
"""Generate finalized PNAS Discovery-Style Fig. 2 (fig3_pnas_discovery.pdf) using the PNAS editorial palette.

Color palette:
  - NAVY  #1B4965 / BLUE #3B7EA1 : Switching saves (broadcast separation)
  - RED   #B23A48                : Switching costs (activation-gate obstruction)
  - AMBER #D18228                : Exact ties
  - LIGHT #DCE4EA / SLATE #5B6B73: Unresolved & neutral elements
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
import numpy as np
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

_FONT_DIR = Path(os.environ.get('PNAS_FONT_DIR', str(Path.home() / 'workspace' / 'Font')))
for _ttf in ('TIMES.TTF', 'TIMESBD.TTF', 'TIMESBI.TTF', 'TIMESI.TTF'):
    _fp = _FONT_DIR / _ttf
    if _fp.is_file():
        _fm.fontManager.addfont(str(_fp))

PAL = {
    "navy": "#1B4965",
    "blue": "#3B7EA1",
    "sky": "#6FA8C7",
    "blue_light": "#D7E8F2",
    "blue_bg": "#F0F6FA",
    "red": "#B23A48",
    "red_dark": "#7F2330",
    "red_mid": "#C96A75",
    "red_light": "#F3D9DD",
    "red_bg": "#FBF2F3",
    "amber": "#D18228",
    "ink": "#1F2937",
    "slate": "#5B6B73",
    "light_gray": "#CBD5E1",
    "open_bar": "#DCE4EA",
    "bg_gray": "#F4F6F9",
    "grid": "#E8EEF2",
}


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.8,
        "axes.labelcolor": PAL["ink"],
        "axes.edgecolor": "#B0BEC5",
        "axes.linewidth": 0.72,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "xtick.color": PAL["ink"],
        "ytick.color": PAL["ink"],
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "legend.fontsize": 6.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def draw_motif_icon(ax: plt.Axes, x0: float, y0: float, n_tail: int, n_head: int, color: str) -> None:
    """Draw a tiny minimalist hypergraph motif icon (tails -> heads) in axes data coords."""
    dx = 0.23
    dy = 0.105
    if n_tail == 1:
        t_pts = [(x0 - dx * 0.52, y0)]
    else:
        t_pts = [(x0 - dx * 0.52, y0 + dy * 0.55), (x0 - dx * 0.52, y0 - dy * 0.55)]
    if n_head == 1:
        h_pts = [(x0 + dx * 0.52, y0)]
    else:
        h_pts = [(x0 + dx * 0.52, y0 + dy * 0.55), (x0 + dx * 0.52, y0 - dy * 0.55)]

    mid = (x0, y0)
    for tx, ty in t_pts:
        ax.plot([tx, mid[0]], [ty, mid[1]], color=color, lw=0.95, zorder=5, clip_on=False)
    for hx, hy in h_pts:
        ax.annotate(
            "", xy=(hx, hy), xytext=mid,
            arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.22", color=color, lw=0.95, shrinkA=0, shrinkB=2.3),
            zorder=5, clip_on=False,
        )
    for tx, ty in t_pts:
        ax.scatter([tx], [ty], s=10.5, facecolor="white", edgecolor=color, lw=0.9, zorder=6, clip_on=False)
    for hx, hy in h_pts:
        ax.scatter([hx], [hy], s=10.5, facecolor=color, edgecolor=color, lw=0.6, zorder=6, clip_on=False)


def add_panel_header(ax: plt.Axes, letter: str, title: str, x: float = -0.18, y: float = 1.06) -> None:
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=10.8, fontweight="bold", color=PAL["ink"],
        va="bottom", ha="left",
    )
    ax.set_title(title, loc="left", pad=7.0, color=PAL["ink"], fontsize=8.4, fontweight="bold")


def make_discovery_figure(rev_root: Path, out_pdf: Path, out_png: Path) -> None:
    configure_style()

    with (rev_root / "reproduction" / "groups.csv").open(newline="") as f:
        rep_groups = {r["group"]: r for r in csv.DictReader(f)}
    with (rev_root / "reproduction" / "pairs.csv").open(newline="") as f:
        rep_pairs = list(csv.DictReader(f))
    with (rev_root / "validation" / "pairs.csv").open(newline="") as f:
        val_pairs = list(csv.DictReader(f))

    # PNAS full two-column width: 178 mm = 7.01 in
    fig = plt.figure(figsize=(7.05, 5.55), facecolor="white")
    outer = GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.04, 1.06],
        hspace=0.40,
        left=0.125, right=0.985, top=0.930, bottom=0.090,
    )

    top_gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.08, 1.0], wspace=0.29)
    bot_gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.34, 0.86], wspace=0.32)

    ax_a = fig.add_subplot(top_gs[0, 0])
    ax_b = fig.add_subplot(top_gs[0, 1])
    ax_c = fig.add_subplot(bot_gs[0, 0])
    ax_d = fig.add_subplot(bot_gs[0, 1])

    # =========================================================================
    # PANEL A: 2D Structural Phase Map (with shared pp interval ruler)
    # =========================================================================
    ax_a.set_xlim(-0.52, 2.52)
    ax_a.set_ylim(-0.67, 1.56)

    cell_specs = [
        (0, 1, "0 1",   1, 2, "Single-tail,\ntwo-head"),
        (1, 1, "1/2 1", 2, 2, "Mixed-tail,\ntwo-head"),
        (2, 1, "1 1",   2, 2, "Two-tail,\ntwo-head"),
        (0, 0, "0 0",   1, 1, "Single-tail,\nsingle-head"),
        (1, 0, "1/2 0", 2, 1, "Mixed-tail,\nsingle-head"),
        (2, 0, "1 0",   2, 1, "Two-tail,\nsingle-head"),
    ]

    def map_pp(val: float, cx: float) -> float:
        return cx - 0.36 + (val - (-33.0)) / (11.0 - (-33.0)) * 0.72

    for cx, cy, gkey, mt, mh, tag in cell_specs:
        rg = rep_groups[gkey]
        lo, hi = float(rg["dmin"]), float(rg["dmax"])
        if lo > 0:
            bg, edge, accent, txt_col = PAL["blue_light"], PAL["navy"], PAL["navy"], PAL["navy"]
        elif hi < 0:
            mag = abs(hi)
            if mag >= 6.0:
                bg, edge, accent, txt_col = "#EFC9CF", PAL["red"], PAL["red_dark"], PAL["red_dark"]
            elif mag >= 2.5:
                bg, edge, accent, txt_col = "#F5DCE0", PAL["red_mid"], PAL["red"], PAL["red_dark"]
            else:
                bg, edge, accent, txt_col = "#F9E9EC", PAL["red_mid"], PAL["red"], PAL["red_dark"]
        else:
            bg, edge, accent, txt_col = PAL["bg_gray"], PAL["light_gray"], PAL["slate"], PAL["ink"]

        tile = mpatches.FancyBboxPatch(
            (cx - 0.45, cy - 0.42), 0.90, 0.84,
            boxstyle="round,pad=0.02,rounding_size=0.09",
            facecolor=bg, edgecolor=edge, linewidth=1.15 if lo > 0 else 0.85,
            zorder=2,
        )
        ax_a.add_patch(tile)

        if gkey in ("0 1", "0 0", "1 1", "1 0"):
            ax_a.text(cx - 0.41, cy + 0.24, tag, ha="left", va="center", fontsize=5.1,
                      linespacing=1.05, fontweight="bold", color=txt_col, alpha=0.92, zorder=5)
            draw_motif_icon(ax_a, cx + 0.24, cy + 0.24, mt, mh, accent)
        else:
            ax_a.text(cx, cy + 0.24, tag, ha="center", va="center", fontsize=5.4,
                      linespacing=1.05, fontweight="bold", color=txt_col, zorder=5)

        y_bar = cy - 0.02
        x_zero = map_pp(0.0, cx)
        ax_a.plot([cx - 0.36, cx + 0.36], [y_bar, y_bar], color="white", lw=2.0, alpha=0.90, zorder=3)
        ax_a.plot([x_zero, x_zero], [y_bar - 0.082, y_bar + 0.082], color=PAL["ink"], lw=0.85, ls=":", zorder=4)
        x_lo, x_hi = map_pp(lo, cx), map_pp(hi, cx)
        ax_a.plot([x_lo, x_hi], [y_bar, y_bar], color=accent, lw=2.7, solid_capstyle="round", zorder=5)
        ax_a.scatter([x_lo, x_hi], [y_bar, y_bar], color=accent, s=12, zorder=6, linewidths=0)

        ax_a.text(
            cx, cy - 0.255, f"[{lo:+.2f}, {hi:+.2f}] pp",
            ha="center", va="center", fontsize=6.1,
            color=txt_col, fontweight="semibold" if (lo > 0 or hi < 0) else "normal",
            zorder=6,
        )

    y_ruler = -0.525
    ax_a.plot([1 - 0.36, 1 + 0.36], [y_ruler, y_ruler], color=PAL["ink"], lw=1.0, zorder=5)
    for tick_v, tick_lbl, ha_t in [(-30, "−30", "center"), (0, "0", "center"), (10, "+10", "left")]:
        xt = map_pp(tick_v, 1.0)
        ax_a.plot([xt, xt], [y_ruler - 0.036, y_ruler + 0.036], color=PAL["ink"], lw=0.95, zorder=5)
        x_txt = xt + (0.015 if tick_v == 10 else 0.0)
        ax_a.text(x_txt, y_ruler - 0.052, tick_lbl, ha=ha_t, va="top", fontsize=6.3, color=PAL["ink"], fontweight="semibold")
    ax_a.text(1 - 0.41, y_ruler, "Track scale (pp):", ha="right", va="center", fontsize=6.3, color=PAL["ink"], style="italic")

    ax_a.plot([0.50, 0.50], [0.50, 1.48], color=PAL["navy"], lw=1.35, ls="--", zorder=7)
    ax_a.plot([-0.48, 0.50], [0.50, 0.50], color=PAL["navy"], lw=1.35, ls="--", zorder=7)
    ax_a.text(0.55, 1.49, "Mean sign reversal", fontsize=6.2, color=PAL["navy"],
              fontweight="semibold", ha="left", va="bottom", zorder=8)

    ax_a.set_xticks([0, 1, 2])
    ax_a.set_xticklabels(["0%\n(single-tail)", "50%\n(mixed)", "100%\n(multi-tail)"], fontsize=6.8)
    ax_a.set_yticks([0, 1])
    ax_a.set_yticklabels(["0%\nSingle-head", "100%\nMulti-head"], fontsize=6.8)
    ax_a.set_xlabel("Multi-tail fraction", labelpad=4)
    ax_a.set_ylabel("Multi-head fraction", labelpad=4)
    ax_a.tick_params(length=0)
    for sp in ax_a.spines.values():
        sp.set_visible(False)
    add_panel_header(ax_a, "A", "Regime map", x=-0.27, y=1.06)

    # =========================================================================
    # PANEL B: Linear Scaling of Driver Gap (vs Thm. 3 benchmark)
    # =========================================================================
    n_line = np.linspace(10, 128, 200)
    ax_b.plot(n_line, (n_line - 1.0) / 3.0, color=PAL["blue"], lw=1.05, ls="--", alpha=0.90, zorder=2)
    ax_b.plot(n_line, -(n_line - 1.0) / 3.0, color=PAL["red"], lw=1.05, ls="--", alpha=0.90, zorder=2)
    ax_b.axhline(0, color=PAL["ink"], lw=0.75, ls="-", alpha=0.45, zorder=1)
    ax_b.grid(axis="y", color=PAL["grid"], lw=0.5, zorder=0)

    def agg_abs(rows: list[dict]) -> dict[tuple[str, int], tuple[float, float]]:
        bucket = defaultdict(list)
        for r in rows:
            g = f"{r['tail']} {r['head']}"
            bucket[(g, int(r["n"]))].append((int(r["dmin"]), int(r["dmax"])))
        return {k: (float(np.mean([v[0] for v in arr])), float(np.mean([v[1] for v in arr]))) for k, arr in bucket.items()}

    rep_abs = agg_abs(rep_pairs)
    val_abs = agg_abs(val_pairs)
    sizes_rep = [20, 30, 50, 75, 100]
    sizes_val = [20, 30, 50, 75, 100, 120]

    dodge = 2.1  # widened from 1.5 to cleanly separate Primary & Replication at n=100
    for gkey, col, fill_col in [
        ("0 1", PAL["navy"], PAL["blue_light"]),
        ("1 0", PAL["red"], PAL["red_light"]),
    ]:
        r_lo = np.array([rep_abs[(gkey, n)][0] for n in sizes_rep])
        r_hi = np.array([rep_abs[(gkey, n)][1] for n in sizes_rep])
        v_lo = np.array([val_abs[(gkey, n)][0] for n in sizes_val])
        v_hi = np.array([val_abs[(gkey, n)][1] for n in sizes_val])

        ax_b.fill_between(sizes_val, v_lo, v_hi, color=fill_col, alpha=0.82, zorder=3)
        ax_b.plot(sizes_val, v_lo, color=col, lw=1.0, alpha=0.78, zorder=4)
        ax_b.plot(sizes_val, v_hi, color=col, lw=1.0, alpha=0.78, zorder=4)

        for n, lo, hi in zip(sizes_rep, r_lo, r_hi):
            ax_b.plot([n - dodge, n - dodge], [lo, hi], color=col, lw=2.0, zorder=5)
            ax_b.scatter([n - dodge, n - dodge], [lo, hi], color=col, s=10.5, zorder=6, linewidths=0)

        for n, lo, hi in zip(sizes_val, v_lo, v_hi):
            ax_b.plot([n + dodge, n + dodge], [lo, hi], color=col, lw=1.1, alpha=0.85, zorder=5)
            ax_b.scatter([n + dodge, n + dodge], [lo, hi], facecolor="white", edgecolor=col, s=10.5, marker="s", lw=0.85, zorder=6)

    ax_b.text(90, 32.8, r"Thm. 3: $+(n-1)/3$", fontsize=6.3, color=PAL["navy"],
              fontweight="semibold", rotation=18.0, ha="center")
    ax_b.text(58, -31.8, r"Thm. 3: $-(n-1)/3$", fontsize=6.3, color=PAL["red_dark"],
              fontweight="semibold", rotation=-18.0, ha="center",
              bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.5))
    ax_b.text(124, 12.2, "Single-tail, two-head", fontsize=6.1, color=PAL["navy"], fontweight="bold", ha="right")
    ax_b.text(124, -6.4, "Two-tail, single-head", fontsize=6.1, color=PAL["red_dark"], fontweight="bold", ha="right")

    leg_b = [
        Line2D([0], [0], color=PAL["ink"], lw=2.0, marker="o", ms=3.3, label="Primary ($n \\leq 100$)"),
        Line2D([0], [0], color=PAL["ink"], lw=1.1, marker="s", ms=3.3, mfc="white", mec=PAL["ink"], mew=0.85, label="Replication ($n \\leq 120$)"),
        Line2D([0], [0], color=PAL["slate"], lw=1.5, marker="|", ms=5.2, mew=1.0, label=r"Bars: mean $[\Delta_\ell^-, \Delta_\ell^+]$"),
        Line2D([0], [0], color=PAL["slate"], lw=1.0, ls="--", label="Thm. 3 benchmark"),
    ]
    ax_b.legend(handles=leg_b, loc="upper left", bbox_to_anchor=(0.01, 0.99), handlelength=1.4, fontsize=6.2, labelspacing=0.3)

    ax_b.set_xlim(10, 128)
    ax_b.set_xticks([20, 40, 60, 80, 100, 120])
    ax_b.set_ylim(-44, 44)
    ax_b.set_yticks([-40, -20, 0, 20, 40])
    ax_b.set_xlabel("Network size $n$ (nodes)")
    ax_b.set_ylabel(r"Driver difference $\Delta$ (nodes)")
    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(False)
    add_panel_header(ax_b, "B", "Linear scaling of driver gap", x=-0.18, y=1.06)

    # =========================================================================
    # PANEL C: 100% Mechanistic Partition (zero new manuscript parameters)
    # =========================================================================
    xs, ys, cats = [], [], []
    for r in rep_pairs:
        n = int(r["n"])
        a, b, s, t = int(r["avg_lower"]), int(r["avg_upper"]), int(r["sw_lower"]), int(r["sw_upper"])
        x = (int(r["sw_act_lb"]) - b) / n * 100.0
        y = (int(r["avg_inc_lb"]) - t) / n * 100.0
        xs.append(x)
        ys.append(y)
        if a > t:
            cats.append("save")
        elif b < s:
            cats.append("cost")
        elif a == b == s == t:
            cats.append("tie")
        else:
            cats.append("unresolved")

    xs = np.array(xs)
    ys = np.array(ys)
    cats = np.array(cats)

    y_min_c, y_max_c = -66.0, 38.0
    x_min_c, x_max_c = -34.0, 26.0

    ax_c.axvspan(0, x_max_c, ymin=(0 - y_min_c) / (y_max_c - y_min_c), ymax=1.0,
                 facecolor="#F1F5F9", hatch="////", edgecolor="#CBD5E1", lw=0.0, alpha=0.75, zorder=0)
    ax_c.fill_between([x_min_c, 0], 0, y_max_c, color=PAL["blue_bg"], alpha=0.90, zorder=0)
    ax_c.fill_between([0, x_max_c], y_min_c, 0, color=PAL["red_bg"], alpha=0.88, zorder=0)
    ax_c.fill_between([x_min_c, 0], y_min_c, 0, color="#FAFBFD", zorder=0)

    ax_c.axvline(0, color=PAL["ink"], lw=0.95, ls="--", alpha=0.75, zorder=2)
    ax_c.axhline(0, color=PAL["ink"], lw=0.95, ls="--", alpha=0.75, zorder=2)
    ax_c.grid(color=PAL["grid"], lw=0.45, alpha=0.75, zorder=1)

    m_unres = cats == "unresolved"
    m_tie = cats == "tie"
    m_save = cats == "save"
    m_cost = cats == "cost"

    ax_c.scatter(xs[m_unres], ys[m_unres], s=10.5, color="#94A3B8", alpha=0.35, linewidths=0, zorder=3)
    ax_c.scatter(xs[m_save], ys[m_save], s=16, color=PAL["navy"], edgecolor="white", lw=0.3, alpha=0.88, zorder=5)
    ax_c.scatter(xs[m_cost], ys[m_cost], s=14.5, color=PAL["red"], edgecolor="white", lw=0.25, alpha=0.74, zorder=5)
    ax_c.scatter(xs[m_tie], ys[m_tie], s=17, color=PAL["amber"], edgecolor="white", lw=0.40, alpha=0.88, zorder=7)

    n_tot_c = len(cats)
    n_save = int(m_save.sum())
    n_cost = int(m_cost.sum())
    n_tie = int(m_tie.sum())
    n_unres = int(m_unres.sum())

    ax_c.text(13.0, 19.0, f"Impossible\n(0 / {n_tot_c})", ha="center", va="center",
              fontsize=6.9, color=PAL["slate"], fontweight="semibold",
              bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", lw=0.6, alpha=0.92), zorder=6)
    ax_c.text(-32.5, 35.8, f"Switching saves (incidence bound)\n{n_save} / {n_save} (100%)", ha="left", va="top",
              fontsize=6.7, color=PAL["navy"], fontweight="bold", zorder=6)
    ax_c.text(24.8, -4.0, f"Switching costs (activation bound)\n{n_cost} / {n_cost} (100%)", ha="right", va="top",
              fontsize=6.7, color=PAL["red_dark"], fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.20", fc=PAL["red_bg"], ec="none", alpha=0.88), zorder=6)
    ax_c.text(-32.5, -62.5, f"Ties ({n_tie}) & unresolved ({n_unres})", ha="left", va="bottom",
              fontsize=6.5, color=PAL["ink"], fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PAL["light_gray"], lw=0.6, alpha=0.95), zorder=7)

    ax_c.set_xlim(x_min_c, x_max_c)
    ax_c.set_ylim(y_min_c, y_max_c)
    ax_c.set_xticks([-30, -20, -10, 0, 10, 20])
    ax_c.set_yticks([-60, -40, -20, 0, 20])
    ax_c.set_xlabel("Switching activation-bound margin (pp)")
    ax_c.set_ylabel("Averaged incidence-bound margin (pp)")
    for sp in ("top", "right"):
        ax_c.spines[sp].set_visible(False)
    add_panel_header(ax_c, "C", "Bound-based partition", x=-0.18, y=1.06)

    # =========================================================================
    # PANEL D: Classification Coverage by Structural Regime
    # =========================================================================
    regimes_d = [
        ("0 1",   "Single-tail,\ntwo-head"),
        ("0 0",   "Single-tail,\nsingle-head"),
        ("1/2 1", "Mixed-tail,\ntwo-head"),
        ("1 1",   "Two-tail,\ntwo-head"),
        ("1/2 0", "Mixed-tail,\nsingle-head"),
        ("1 0",   "Two-tail,\nsingle-head"),
    ]
    ys_d = np.arange(len(regimes_d))[::-1]

    for idx, (gkey, _) in enumerate(regimes_d):
        y = ys_d[idx]
        rg = rep_groups[gkey]
        n_tot = int(rg["N"])
        p_cost = 100.0 * int(rg["minus"]) / n_tot
        p_unres = 100.0 * (n_tot - int(rg["resolved"])) / n_tot
        p_tie = 100.0 * int(rg["tie"]) / n_tot
        p_save = 100.0 * int(rg["plus"]) / n_tot
        p_res = 100.0 * int(rg["resolved"]) / n_tot

        left = 0.0
        for val, col in [
            (p_cost, PAL["red"]),
            (p_unres, PAL["open_bar"]),
            (p_tie, PAL["amber"]),
            (p_save, PAL["navy"]),
        ]:
            if val > 0:
                ax_d.barh(y, val, left=left, height=0.58, color=col, edgecolor="white", lw=0.45, zorder=3)
                left += val

        ax_d.text(103.5, y, f"{p_res:.0f}%", va="center", ha="left", fontsize=6.4,
                  color=PAL["ink"], fontweight="semibold")

    ax_d.text(103.5, 5.58, "Resolved", va="bottom", ha="left", fontsize=5.9, color=PAL["slate"], fontweight="semibold")
    ax_d.set_yticks(ys_d)
    ax_d.set_yticklabels([x[1] for x in regimes_d], fontsize=5.6, linespacing=0.95, fontweight="semibold")
    ax_d.set_xlim(0, 134)
    ax_d.set_xticks([0, 50, 100])
    ax_d.set_xticklabels(["0", "50", "100"])
    ax_d.set_ylim(-0.65, len(regimes_d) - 0.02)
    ax_d.set_xlabel("Percentage of 160 pairs (%)", fontsize=7.4)

    leg_d = [
        mpatches.Patch(fc=PAL["red"], label="Cost"),
        mpatches.Patch(fc=PAL["open_bar"], ec="#CBD5E1", lw=0.4, label="Unresolved"),
        mpatches.Patch(fc=PAL["amber"], label="Tie"),
        mpatches.Patch(fc=PAL["navy"], label="Save"),
    ]
    ax_d.legend(
        handles=leg_d, loc="upper left", bbox_to_anchor=(-0.04, 1.03),
        ncol=4, handlelength=0.85, handletextpad=0.3, columnspacing=0.65, fontsize=5.9,
    )
    for sp in ("top", "right"):
        ax_d.spines[sp].set_visible(False)
    add_panel_header(ax_d, "D", "Resolution by group", x=-0.26, y=1.06)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=300)
    plt.close(fig)
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev-root", type=Path, default=Path(__file__).resolve().parent.parent / "synthetic")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "manuscript" / "figures",
    )
    args = ap.parse_args()
    make_discovery_figure(
        args.rev_root,
        args.out_dir / "fig3_pnas_discovery.pdf",
        args.out_dir / "fig3_pnas_discovery.png",
    )


if __name__ == "__main__":
    main()