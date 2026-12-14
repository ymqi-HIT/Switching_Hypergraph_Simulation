"""Common-terminal five-method benchmark (Main Fig. 4 — fig2_dong.pdf).

Clean PNAS two-panel layout (per-size breakdown reported in SI Table S8):
  - Panel A: 60-task unconditional mean terminal accessible dimension intervals [lower, upper] (%)
             with right-aligned certified full-dimension totals and timeout counts.
  - Panel B: Median driver-selection runtime on log10 scale (selection timeouts censored at 60 s cap;
             solid lines for uncensored sizes and dashed lines where right-censored timeouts occur).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
import numpy as np

_FONT_DIR = Path(os.environ.get('PNAS_FONT_DIR', str(Path.home() / 'workspace' / 'Font')))
for _ttf in ('TIMES.TTF', 'TIMESBD.TTF', 'TIMESBI.TTF', 'TIMESI.TTF'):
    _fp = _FONT_DIR / _ttf
    if _fp.is_file():
        _fm.fontManager.addfont(str(_fp))

ROOT = Path(__file__).resolve().parent.parent

METHODS = [
    'proposed',
    'thac_forward',
    'thac_static',
    'dong_snapshot_extension',
    'dong_origin',
]
LABELS = [
    'Proposed',
    r'Switching $\Lambda$',
    r'Averaged $\Lambda$',
    'Dong, all windows',
    'Dong, averaged',
]
COLORS = ['#1B4965', '#2A9D8F', '#D18228', '#3B7EA1', '#B23A48']
MARKERS = ['o', 'D', 'v', 's', '^']


def render(raw_csv: Path, out_dir: Path, timeout_cap: float | None = None) -> None:
    raw_csv = raw_csv.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if timeout_cap is None:
        plan_path = raw_csv.parent / 'plan.json'
        if plan_path.is_file():
            timeout_cap = float(json.loads(plan_path.read_text(encoding='utf-8')).get('timeout_seconds', 60.0))
        else:
            timeout_cap = 60.0

    with raw_csv.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    present = {r['method'] for r in rows}
    active = [(m, lbl, col, mk) for m, lbl, col, mk in zip(METHODS, LABELS, COLORS, MARKERS) if m in present]
    sizes = sorted({int(r['n']) for r in rows})
    n_m = len(active)
    n_s = len(sizes)

    by = defaultdict(list)
    by_m = defaultdict(list)
    for r in rows:
        by[int(r['n']), r['method']].append(r)
        by_m[r['method']].append(r)
        assert r['status'] in (
            'verified_full', 'verified_nonfull', 'resource_unresolved',
            'rank_unresolved', 'deadline_exceeded',
        )

    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Nimbus Roman', 'Liberation Serif', 'Times', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 8.0,
        'text.color': '#1F2937',
        'axes.labelcolor': '#243841',
        'axes.edgecolor': '#8FA1AB',
        'xtick.color': '#243841',
        'ytick.color': '#243841',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'pdf.fonttype': 42,
    })

    fig = plt.figure(figsize=(7.40, 2.95), facecolor='white')
    outer = GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.18, 1.00],
        wspace=0.28,
        left=0.165, right=0.985, top=0.845, bottom=0.240,
    )

    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])

    # =========================================================================
    # PANEL A: 60-task unconditional terminal accessible dimension [lo, hi] (%)
    #          with right-aligned certified full-dimension & timeout summary
    # =========================================================================
    ax_a.set_title('A   Unconditional terminal accessible dimension', loc='left',
                   fontsize=8.8, weight='bold', color='#1B4965', pad=10)
    ax_a.axvline(100.0, color='#CBD5E1', lw=0.85, ls=':', zorder=1)
    ax_a.grid(axis='x', color='#E8EEF2', lw=0.65, zorder=0)
    ax_a.set_axisbelow(True)

    panel_a_stats = []
    for m, lbl, col, mk in active:
        rs = by_m[m]
        n_cases = len(rs)
        n_full = sum(r['status'] == 'verified_full' for r in rs)
        n_tout = sum(r['status'] in ('resource_unresolved', 'deadline_exceeded') for r in rs)
        ulo = sum(100.0 * (int(r['rank_lower']) if r['rank_lower'] else int(r['b'])) / int(r['n']) for r in rs) / n_cases
        uhi = sum(100.0 * (int(r['rank_upper']) if r['rank_upper'] else int(r['n'])) / int(r['n']) for r in rs) / n_cases
        panel_a_stats.append((m, lbl, col, mk, n_cases, n_full, n_tout, ulo, uhi))

    min_ulo = min(item[7] for item in panel_a_stats)
    x_min = min(74.0, float(np.floor(min_ulo / 5.0) * 5.0) - 1.5)
    swatch_w = (100.0 - x_min) * 0.026

    for r_idx, (m, lbl, col, mk, n_cases, n_full, n_tout, ulo, uhi) in enumerate(panel_a_stats):
        y = n_m - 1 - r_idx

        # Subtle row guide & left method color bar
        ax_a.axhline(y, color='#F1F5F9', lw=0.75, zorder=0)
        ax_a.add_patch(Rectangle(
            (x_min - swatch_w * 1.25, y - 0.30), swatch_w, 0.60,
            facecolor=col, edgecolor='none', zorder=3, clip_on=False,
        ))

        # Horizontal [lo, hi] interval bar
        ax_a.plot([ulo, uhi], [y, y], '-', color=col, lw=3.0, solid_capstyle='butt', zorder=4)
        ax_a.plot([ulo, uhi], [y, y], '|', color=col, ms=7.0, mew=1.35, zorder=5)

        # Interval label cleanly placed
        txt = f'{ulo:.1f}–{uhi:.1f}%'
        if (uhi - ulo) >= 8.0:
            ax_a.text((ulo + uhi) / 2.0, y + 0.22, txt, ha='center', va='bottom',
                      fontsize=6.9, color=col, weight='bold', zorder=6)
        else:
            ax_a.text(ulo - 0.9, y, txt, ha='right', va='center',
                      fontsize=6.9, color=col, weight='bold', zorder=6)

        # Right-hand compact summary (certified full count + timeout count if any)
        if n_tout > 0:
            ax_a.text(101.6, y + 0.12, f'{n_full}/{n_cases} full', ha='left', va='center',
                      fontsize=6.7, weight='bold', color=col, zorder=6)
            ax_a.text(101.6, y - 0.18, f'{n_tout} TO', ha='left', va='center',
                      fontsize=6.2, weight='bold', color='#B23A48', zorder=6)
        else:
            ax_a.text(101.6, y, f'{n_full}/{n_cases} full', ha='left', va='center',
                      fontsize=6.7, weight='bold', color=col, zorder=6)

    ax_a.set_xlim(x_min, 111.5)
    first_tick = int(np.ceil((x_min + 0.5) / 5.0) * 5)
    ax_a.set_xticks(list(range(first_tick, 101, 5)))
    ax_a.set_ylim(-0.55, n_m - 0.45)
    ax_a.set_yticks(range(n_m))
    ax_a.set_yticklabels([lbl for _, lbl, _, _ in active][::-1], fontsize=7.6)
    # Highlight "Proposed" row label in bold navy
    ytick_labels = ax_a.get_yticklabels()
    if ytick_labels and active[0][0] == 'proposed':
        ytick_labels[-1].set_fontweight('bold')
        ytick_labels[-1].set_color('#1B4965')
    ax_a.tick_params(axis='y', length=0, pad=6)
    ax_a.tick_params(axis='x', length=2.8, width=0.75)
    ax_a.spines['left'].set_visible(False)
    ax_a.set_xlabel('Mean terminal accessible dimension (%)', fontsize=7.6, labelpad=4)

    # =========================================================================
    # PANEL B: Median driver-selection runtime (log10 scale, categorical x-axis)
    # =========================================================================
    ax_b.set_title('B   Selection runtime', loc='left',
                   fontsize=8.8, weight='bold', color='#1B4965', pad=10)
    ax_b.axhline(timeout_cap, color='#B23A48', lw=0.85, ls=':', alpha=0.85, zorder=1)
    ax_b.text(-0.34, timeout_cap * 1.15, f'{int(timeout_cap)} s cap',
              ha='left', va='bottom', fontsize=6.6, color='#B23A48', style='italic')

    x_base = np.arange(n_s)
    c_offsets = np.linspace(-0.12, 0.12, n_m)

    for (m, lbl, color, marker), dx in zip(active, c_offsets):
        meds = []
        touts = []
        for n in sizes:
            cases = by[n, m]
            vals = [float(r['selection_seconds']) if r['selection_seconds'] else timeout_cap for r in cases]
            meds.append(float(np.median(vals)))
            touts.append(sum(r['status'] in ('resource_unresolved', 'deadline_exceeded') for r in cases))
        xp = x_base + dx
        lw_use = 1.85 if m == 'proposed' else 1.45
        ms_use = 4.6 if m == 'proposed' else 4.0

        # Draw solid segments where both endpoints are uncensored; dashed where timeouts occur
        has_any_to = any(t > 0 for t in touts)
        if not has_any_to:
            ax_b.plot(xp, meds, '-', marker=marker, lw=lw_use, ms=ms_use,
                      color=color, label=lbl, zorder=5 if m == 'proposed' else 4)
        else:
            # Invisible handle for clean legend entry
            ax_b.plot([], [], '-', marker=marker, lw=lw_use, ms=ms_use, color=color, label=lbl)
            for i in range(len(sizes) - 1):
                ls_seg = '--' if (touts[i] > 0 or touts[i + 1] > 0) else '-'
                ax_b.plot(xp[i:i + 2], meds[i:i + 2], ls_seg, lw=lw_use, color=color, zorder=4)
            # Filled markers for uncensored sizes, white-filled markers for right-censored sizes
            for x_i, y_i, n_to in zip(xp, meds, touts):
                mfc = 'white' if n_to > 0 else color
                ax_b.plot([x_i], [y_i], marker=marker, ms=ms_use, color=color,
                          markerfacecolor=mfc, markeredgewidth=1.1, linestyle='none', zorder=5)

        if m == 'dong_snapshot_extension':
            for n_val, x_i, y_i, n_to in zip(sizes, xp, meds, touts):
                if n_to > 0:
                    x_off = -0.18 if n_val == 30 else 0.0
                    ax_b.text(x_i + x_off, y_i * 1.55, f'{n_to} TO', fontsize=6.1, weight='bold',
                              color=color, ha='center', va='bottom', zorder=6)

    ax_b.set_yscale('log')
    ax_b.set_ylim(0.0028, timeout_cap * 2.15)
    ax_b.set_yticks([0.01, 0.1, 1, 10, 60])
    ax_b.set_yticklabels(['0.01', '0.1', '1', '10', '60'], fontsize=7.4)
    ax_b.set_xlim(-0.46, n_s - 0.36)
    ax_b.set_xticks(range(n_s))
    ax_b.set_xticklabels([str(s) for s in sizes], fontsize=7.4)
    ax_b.set_xlabel('Nodes', fontsize=7.6, labelpad=4)
    ax_b.set_ylabel('Median selection time (s)', fontsize=7.6, labelpad=3)
    ax_b.grid(axis='y', which='major', color='#E8EEF2', lw=0.65)
    ax_b.set_axisbelow(True)
    ax_b.tick_params(axis='both', length=2.8, width=0.75)

    fig.legend(
        *ax_b.get_legend_handles_labels(),
        loc='lower center', bbox_to_anchor=(0.54, 0.018),
        frameon=False, ncol=min(5, n_m), handlelength=1.55, columnspacing=1.25, fontsize=7.5,
    )

    pdf_out = out_dir / 'fig2_dong.pdf'
    png_out = out_dir / 'fig2_dong.png'
    fig.savefig(pdf_out)
    fig.savefig(png_out, dpi=300)
    plt.close(fig)
    print(f'Saved {pdf_out}')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw-csv', type=Path, default=ROOT / 'dong_five_methods' / 'dong_timing_raw.csv')
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'manuscript' / 'figures')
    ap.add_argument('--timeout', type=float, default=None)
    args = ap.parse_args()
    render(args.raw_csv, args.out_dir, args.timeout)


if __name__ == '__main__':
    main()
