"""Common-terminal five-method benchmark (Main Fig. 4 — fig2_dong.pdf).

Clean PNAS three-panel layout:
  - Panel A: Annotated outcome heatmap (full-dimension count out of 10 per size + Total /60 + timeout counts).
  - Panel B: Row-aligned 60-task unconditional mean terminal dimension intervals [lower, upper] (%).
  - Panel C: Median driver-selection runtime on log10 scale (selection timeouts censored at 60 s cap).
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
    'Endpoint-guided',
    r'Switching $\Lambda$',
    r'Averaged $\Lambda$',
    'Dong, all windows',
    'Dong, averaged',
]
COLORS = ['#1B4965', '#2A9D8F', '#D18228', '#3B7EA1', '#B23A48']
MARKERS = ['o', 'D', 'v', 's', '^']


def _cell_bg(full_cnt: int, n_cases: int) -> tuple[str, str]:
    frac = full_cnt / max(1, n_cases)
    if full_cnt == 0:
        return '#F5D8DC', '#7F2330'
    if frac <= 0.25:
        return '#F8E6E8', '#7F2330'
    if frac <= 0.50:
        return '#EEF2F5', '#243841'
    if frac <= 0.70:
        return '#D4E6F1', '#1B4965'
    if frac <= 0.85:
        return '#9BC3DA', '#1B4965'
    if frac < 1.0:
        return '#4D8BB0', '#FFFFFF'
    return '#1B4965', '#FFFFFF'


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
        'font.size': 7.5,
        'text.color': '#1F2937',
        'axes.labelcolor': '#243841',
        'axes.edgecolor': '#8FA1AB',
        'xtick.color': '#243841',
        'ytick.color': '#243841',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'pdf.fonttype': 42,
    })

    fig = plt.figure(figsize=(7.85, 3.05), facecolor='white')
    outer = GridSpec(
        1, 3, figure=fig,
        width_ratios=[1.25, 0.88, 1.05],
        wspace=0.26,
        left=0.142, right=0.988, top=0.845, bottom=0.220,
    )

    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    ax_c = fig.add_subplot(outer[0, 2])

    # =========================================================================
    # PANEL A: Full-dimension outcomes heatmap (per size /10 + Total /60)
    # =========================================================================
    ax_a.set_title('A   Full-dimension outcomes', loc='left', fontsize=8.5, weight='bold', color='#1B4965', pad=10)
    tot_x = n_s + 0.28

    for r_idx, (m, lbl, col, mk) in enumerate(active):
        y = n_m - 1 - r_idx
        tot_full = 0
        tot_cases = 0
        tot_tout = 0
        for c_idx, n in enumerate(sizes):
            cases = by[n, m]
            n_cases = len(cases)
            n_full = sum(r['status'] == 'verified_full' for r in cases)
            n_unres = sum(r['status'] == 'rank_unresolved' for r in cases)
            n_tout = sum(r['status'] in ('resource_unresolved', 'deadline_exceeded') for r in cases)
            tot_full += n_full
            tot_cases += n_cases
            tot_tout += n_tout

            bg, fg = _cell_bg(n_full, n_cases)
            ax_a.add_patch(Rectangle(
                (c_idx - 0.46, y - 0.42), 0.92, 0.84,
                facecolor=bg, edgecolor='white', lw=1.0, zorder=2,
            ))
            if n_tout > 0 and n_unres > 0:
                ax_a.text(c_idx, y + 0.11, f'{n_full}', ha='center', va='center',
                          fontsize=7.3, weight='bold', color=fg, zorder=4)
                ax_a.text(c_idx, y - 0.22, f'{n_tout} TO/{n_unres} U', ha='center', va='center',
                          fontsize=4.7, color='#B23A48', weight='bold', zorder=4)
            elif n_tout > 0:
                ax_a.text(c_idx, y + 0.11, f'{n_full}', ha='center', va='center',
                          fontsize=7.3, weight='bold', color=fg, zorder=4)
                ax_a.text(c_idx, y - 0.22, f'{n_tout} TO', ha='center', va='center',
                          fontsize=5.3, color='#B23A48', weight='bold', zorder=4)
            elif n_unres > 0:
                sub_col = '#DDE7EE' if fg == '#FFFFFF' else '#5B6B73'
                ax_a.text(c_idx, y + 0.11, f'{n_full}', ha='center', va='center',
                          fontsize=7.3, weight='bold', color=fg, zorder=4)
                ax_a.text(c_idx, y - 0.22, f'{n_unres} U', ha='center', va='center',
                          fontsize=5.3, color=sub_col, weight='normal', zorder=4)
            else:
                ax_a.text(c_idx, y, f'{n_full}', ha='center', va='center',
                          fontsize=7.6, weight='bold', color=fg, zorder=4)

        ax_a.add_patch(Rectangle(
            (tot_x - 0.56, y - 0.42), 1.12, 0.84,
            facecolor='#F4F7FA', edgecolor='#CBD5E1', lw=0.75, zorder=2,
        ))
        ax_a.text(tot_x, y + (0.11 if tot_tout > 0 else 0.0), f'{tot_full}/{tot_cases}',
                  ha='center', va='center', fontsize=6.9, weight='bold', color=col, zorder=4)
        if tot_tout > 0:
            ax_a.text(tot_x, y - 0.22, f'{tot_tout} TO', ha='center', va='center',
                      fontsize=5.2, color='#B23A48', weight='bold', zorder=4)

        ax_a.add_patch(Rectangle(
            (-0.62, y - 0.34), 0.10, 0.68,
            facecolor=col, edgecolor='none', zorder=3, clip_on=False,
        ))

    ax_a.set_xlim(-0.60, tot_x + 0.62)
    ax_a.set_ylim(-0.55, n_m - 0.45)
    ax_a.set_xticks(list(range(n_s)) + [tot_x])
    ax_a.set_xticklabels([str(s) for s in sizes] + ['Total'], fontsize=7.0)
    ax_a.set_yticks(range(n_m))
    ax_a.set_yticklabels([lbl for _, lbl, _, _ in active][::-1], fontsize=6.9)
    ax_a.set_xlabel('Nodes (counts out of 10; U: unresolved, TO: timed out)', fontsize=6.8, labelpad=4)
    ax_a.tick_params(axis='both', length=0, pad=4)
    for sp in ax_a.spines.values():
        sp.set_visible(False)

    # =========================================================================
    # PANEL B: Row-aligned 60-task unconditional terminal dimension [lo, hi] (%)
    # =========================================================================
    ax_b.set_title('B   Unconditional dimension', loc='left', fontsize=8.5, weight='bold', color='#1B4965', pad=10)
    ax_b.axvline(100.0, color='#CBD5E1', lw=0.85, ls=':', zorder=1)
    ax_b.grid(axis='x', color='#E8EEF2', lw=0.65, zorder=0)
    ax_b.set_axisbelow(True)

    for r_idx, (m, lbl, col, mk) in enumerate(active):
        y = n_m - 1 - r_idx
        rs = by_m[m]
        ulo = sum(100.0 * (int(r['rank_lower']) if r['rank_lower'] else int(r['b'])) / int(r['n']) for r in rs) / len(rs)
        uhi = sum(100.0 * (int(r['rank_upper']) if r['rank_upper'] else int(r['n'])) / int(r['n']) for r in rs) / len(rs)

        # Subtle row guide
        ax_b.axhline(y, color='#F1F5F9', lw=0.7, zorder=0)
        # Clean horizontal [lo, hi] interval bar (matching Fig. 3 Panel B grammar)
        ax_b.plot([ulo, uhi], [y, y], '-', color=col, lw=2.6, solid_capstyle='butt', zorder=4)
        ax_b.plot([ulo, uhi], [y, y], '|', color=col, ms=6.2, mew=1.25, zorder=5)

        # Label placed cleanly to the left of the interval bar (or centered above for wide bars)
        txt = f'{ulo:.1f}–{uhi:.1f}%'
        if (uhi - ulo) >= 8.0:
            ax_b.text((ulo + uhi) / 2.0, y + 0.25, txt, ha='center', va='bottom',
                      fontsize=6.4, color=col, weight='bold', zorder=6)
        else:
            ax_b.text(ulo - 0.9, y, txt, ha='right', va='center',
                      fontsize=6.4, color=col, weight='bold', zorder=6)

    ax_b.set_xlim(74.0, 102.0)
    ax_b.set_xticks([75, 80, 85, 90, 95, 100])
    ax_b.set_ylim(-0.55, n_m - 0.45)
    ax_b.set_yticks(range(n_m))
    ax_b.set_yticklabels([])
    ax_b.tick_params(axis='y', length=0)
    ax_b.tick_params(axis='x', length=2.5, width=0.7)
    ax_b.spines['left'].set_visible(False)
    ax_b.set_xlabel('Mean terminal accessible dimension (%)', fontsize=6.9, labelpad=4)

    # =========================================================================
    # PANEL C: Median driver-selection runtime (log10 scale, no noisy IQR bars)
    # =========================================================================
    ax_c.set_title('C   Selection runtime', loc='left', fontsize=8.5, weight='bold', color='#1B4965', pad=10)
    ax_c.axhline(timeout_cap, color='#B23A48', lw=0.85, ls=':', alpha=0.85, zorder=1)
    ax_c.text(n_s - 0.42, timeout_cap * 1.12, f'{int(timeout_cap)} s cap',
              ha='right', va='bottom', fontsize=5.8, color='#B23A48', style='italic')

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
        ax_c.plot(xp, meds, '-', marker=marker, lw=1.45, ms=4.0, color=color, label=lbl, zorder=4)
        if m == 'dong_snapshot_extension':
            for n_val, x_i, y_i, n_to in zip(sizes, xp, meds, touts):
                if n_to > 0:
                    x_off = -0.18 if n_val == 30 else 0.0
                    ax_c.text(x_i + x_off, y_i * 1.55, f'{n_to} TO', fontsize=5.6, weight='bold',
                              color=color, ha='center', va='bottom', zorder=5)

    ax_c.set_yscale('log')
    ax_c.set_ylim(0.0028, timeout_cap * 2.15)
    ax_c.set_yticks([0.01, 0.1, 1, 10, 60])
    ax_c.set_yticklabels(['0.01', '0.1', '1', '10', '60'])
    ax_c.set_xlim(-0.46, n_s - 0.36)
    ax_c.set_xticks(range(n_s))
    ax_c.set_xticklabels([str(s) for s in sizes], fontsize=7.0)
    ax_c.set_xlabel('Nodes', labelpad=4)
    ax_c.set_ylabel('Median selection time (s)', labelpad=3)
    ax_c.grid(axis='y', which='major', color='#E8EEF2', lw=0.65)
    ax_c.set_axisbelow(True)
    ax_c.tick_params(axis='both', length=2.5, width=0.7)

    fig.legend(
        *ax_c.get_legend_handles_labels(),
        loc='lower center', bbox_to_anchor=(0.54, 0.022),
        frameon=False, ncol=min(5, n_m), handlelength=1.45, columnspacing=1.15, fontsize=7.2,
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
