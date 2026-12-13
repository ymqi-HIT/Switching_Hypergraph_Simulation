"""Fig. 3 (fig4_dfa.pdf): Empirical metabolic 2x2 transfer matrix and 139-episode driver-selection benchmark."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm

_FONT_DIR = Path(os.environ.get('PNAS_FONT_DIR', str(Path.home() / 'workspace' / 'Font')))
for _ttf in ('TIMES.TTF', 'TIMESBD.TTF', 'TIMESBI.TTF', 'TIMESI.TTF'):
    _fp = _FONT_DIR / _ttf
    if _fp.is_file():
        _fm.fontManager.addfont(str(_fp))

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

try:
    from pilot import prepare
except ImportError:
    prepare = None

HERE = Path(__file__).resolve().parent.parent
NAVY = '#1B4965'
BLUE = '#3B7EA1'
BLUE_LIGHT = '#D7E8F2'
CRIMSON = '#B23A48'
CRIMSON_LIGHT = '#F6DDE0'
AMBER = '#D18228'
AMBER_LIGHT = '#FDF1E0'
SLATE = '#5B6B73'
GRID = '#E8EEF2'
LIGHT = '#F0F6FA'
INK = '#243841'
GRAY = '#90A3AF'

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Nimbus Roman', 'Liberation Serif', 'Times', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 7.2,
    'text.color': INK,
    'axes.labelcolor': INK,
    'xtick.color': SLATE,
    'ytick.color': INK,
    'axes.edgecolor': '#C0CED6',
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'axes.linewidth': 0.65,
    'savefig.facecolor': 'white',
    'xtick.labelsize': 7.0,
})


def text(ax, x, y, s, **kw):
    return ax.text(x, y, s, va='center', transform=ax.transAxes, **kw)


def label(ax, letter, title):
    text(ax, 0.0, 1.11, letter, color=NAVY, weight='bold', fontsize=11.5)
    text(ax, 0.048 if letter == 'A' else 0.095, 1.11, title, color=NAVY, weight='bold', fontsize=9.0)


def node_pill(ax, xy, w, h, lbl, fc=LIGHT, ec=NAVY, lw=0.95, tc=NAVY, fs=7.0, bold=False):
    x, y = xy
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle='round,pad=0.002,rounding_size=0.020',
        linewidth=lw, edgecolor=ec, facecolor=fc,
        transform=ax.transAxes, zorder=5,
    ))
    text(ax, x, y, lbl, ha='center', color=tc, fontsize=fs,
         weight='bold' if bold else 'normal', zorder=6)


def rxn_box(ax, xy, w, h, lbl):
    x, y = xy
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle='round,pad=0.002,rounding_size=0.008',
        linewidth=0.85, edgecolor=BLUE, facecolor='#E6F1F7',
        transform=ax.transAxes, zorder=5,
    ))
    text(ax, x, y, lbl, ha='center', color=NAVY, fontsize=6.4, weight='bold', zorder=6)


def net_arrow(ax, p0, p1, color=BLUE, lw=0.95, rad=0.0, shrinkA=10, shrinkB=10, style='-|>', ms=7.0):
    ax.add_patch(FancyArrowPatch(
        p0, p1,
        connectionstyle=f'arc3,rad={rad}',
        arrowstyle=style,
        mutation_scale=ms,
        color=color,
        lw=lw,
        shrinkA=shrinkA,
        shrinkB=shrinkB,
        transform=ax.transAxes,
        clip_on=False,
        zorder=3,
    ))


def get_trial(data, driver, model):
    return next(
        x for x in data['transfer']
        if (x['variant'], x['condition'], x['weight'], x['set'], x['model']) ==
           ('buffered', 'prime', 'unit', driver, model)
    )


def panel_a(ax, results, dfa):
    if prepare is not None and dfa is not None and Path(dfa).exists():
        _, _, records, *_ = prepare(dfa)
        for rxn in ('TKT1', 'TALA', 'TKT2'):
            wins = {int(r['sigma']): r for r in records if r['condition'] == 'prime' and r['reaction'] == rxn}
            tail3, head3 = wins[3]['tail_nodes'], wins[3]['head_nodes']
            win_dirs = [
                (wins[w]['tail_nodes'], wins[w]['head_nodes']) == (tail3, head3)
                for w in (1, 2, 3)
            ]
            assert win_dirs == [True, False, True], f'Unexpected reversal pattern for {rxn}: {win_dirs}'

    ax.set_axis_off()
    label(ax, 'A', 'A driver set can lose a dimension after transfer')
    text(ax, 0.0, 0.968, 'Primed pentose phosphate panel  ·  12 metabolites  ·  3 reversible carbon-transfer hyperedges',
         color=SLATE, fontsize=7.2)

    # -------------------------------------------------------------------------
    # LEFT HALF (x = 0.00 .. 0.48): Coupled metabolic hypergraph network
    # -------------------------------------------------------------------------
    text(ax, 0.0, 0.855, 'Coupled carbon-transfer module', weight='bold', color=NAVY, fontsize=7.6)

    ax.add_patch(FancyBboxPatch(
        (0.0, 0.195), 0.482, 0.615,
        boxstyle='round,pad=0.004,rounding_size=0.016',
        facecolor='#FAFBFD', edgecolor=GRID, lw=0.85,
        transform=ax.transAxes, zorder=1,
    ))

    pos_m = {
        'R5P':  (0.048, 0.725),
        'S7P':  (0.242, 0.725),
        'F6P':  (0.436, 0.725),
        'G3P':  (0.242, 0.505),
        'Xu5P': (0.112, 0.285),
        'E4P':  (0.372, 0.285),
    }
    pos_r = {
        'TKT1': (0.145, 0.725),
        'TALA': (0.339, 0.725),
        'TKT2': (0.242, 0.285),
    }

    net_arrow(ax, pos_m['R5P'], pos_r['TKT1'], color=BLUE, shrinkA=14, shrinkB=14)
    net_arrow(ax, pos_m['Xu5P'], pos_r['TKT1'], color=BLUE, rad=-0.10, shrinkA=11, shrinkB=11)
    net_arrow(ax, pos_r['TKT1'], pos_m['S7P'], color=BLUE, shrinkA=14, shrinkB=14)
    net_arrow(ax, pos_r['TKT1'], pos_m['G3P'], color=BLUE, rad=0.14, shrinkA=11, shrinkB=11)

    net_arrow(ax, pos_m['S7P'], pos_r['TALA'], color=BLUE, shrinkA=14, shrinkB=14)
    net_arrow(ax, pos_m['G3P'], pos_r['TALA'], color=BLUE, rad=0.14, shrinkA=11, shrinkB=11)
    net_arrow(ax, pos_r['TALA'], pos_m['F6P'], color=BLUE, shrinkA=14, shrinkB=14)
    net_arrow(ax, pos_r['TALA'], pos_m['E4P'], color=BLUE, rad=-0.10, shrinkA=11, shrinkB=11)

    net_arrow(ax, pos_m['Xu5P'], pos_r['TKT2'], color=BLUE, shrinkA=15, shrinkB=15)
    net_arrow(ax, pos_m['E4P'], pos_r['TKT2'], color=BLUE, shrinkA=14, shrinkB=15)
    net_arrow(ax, pos_r['TKT2'], pos_m['G3P'], color=BLUE, shrinkA=10, shrinkB=10)
    net_arrow(ax, (pos_r['TKT2'][0] + 0.028, pos_r['TKT2'][1] - 0.036),
              (pos_m['F6P'][0] + 0.014, pos_m['F6P'][1] - 0.048),
              color=BLUE, rad=0.52, shrinkA=2, shrinkB=4)

    for m, xy in pos_m.items():
        if m == 'Xu5P':
            node_pill(ax, xy, 0.068, 0.095, m, fc=CRIMSON_LIGHT, ec=CRIMSON, lw=1.1, tc=CRIMSON, bold=True)
        elif m == 'E4P':
            node_pill(ax, xy, 0.062, 0.095, m, fc=BLUE_LIGHT, ec=NAVY, lw=1.1, tc=NAVY, bold=True)
        else:
            node_pill(ax, xy, 0.060, 0.092, m, fc='white', ec='#7E96A4', lw=0.85, tc=INK)

    for rxn, xy in pos_r.items():
        rxn_box(ax, xy, 0.064, 0.082, rxn)

    text(ax, 0.015, 0.485, 'Solid arrows:\nW1 & W3\n(forward)', color=SLATE, fontsize=5.8, ha='left')

    win_specs = [
        (0.000, 0.146, 'W1 (0–0.5)', r'Forward $\rightarrow$', LIGHT, BLUE, NAVY),
        (0.168, 0.146, 'W2 (0.5–1)', r'Reversed $\leftarrow$', CRIMSON_LIGHT, CRIMSON, CRIMSON),
        (0.336, 0.146, 'W3 (1–2)',   r'Forward $\rightarrow$', LIGHT, BLUE, NAVY),
    ]
    for wx, ww, wtop, wbot, fc, ec, tc in win_specs:
        ax.add_patch(FancyBboxPatch(
            (wx, 0.018), ww, 0.130,
            boxstyle='round,pad=0.002,rounding_size=0.012',
            facecolor=fc, edgecolor=ec, lw=0.8,
            transform=ax.transAxes, zorder=4,
        ))
        text(ax, wx + ww / 2, 0.112, wtop, ha='center', color=SLATE, fontsize=5.9, zorder=6)
        text(ax, wx + ww / 2, 0.056, wbot, ha='center', color=tc, fontsize=6.4, weight='bold', zorder=6)
    text(ax, 0.157, 0.083, '›', ha='center', color=SLATE, fontsize=9.0, weight='bold')
    text(ax, 0.325, 0.083, '›', ha='center', color=SLATE, fontsize=9.0, weight='bold')
    text(ax, 0.0, -0.042, 'Time windows (all three carbon transfers flip sign in Window 2)',
         color=SLATE, fontsize=6.2)

    ax.plot([0.506, 0.506], [0.015, 0.875], color=GRID, lw=1.0, transform=ax.transAxes)

    # -------------------------------------------------------------------------
    # RIGHT HALF (x = 0.525 .. 0.995): 2x2 transfer matrix (Average/Ordered x Xu5P/E4P)
    # -------------------------------------------------------------------------
    text(ax, 0.525, 0.855, 'Accessible dimension: 2×2 transfer matrix (exact min. = 3)',
         weight='bold', color=NAVY, fontsize=7.5)
    text(ax, 0.525, 0.778, r'Shared drivers in all four cells: 6-phosphogluconolactone (6PGL), NADP$^+$',
         color=SLATE, fontsize=6.25)

    col_xs = [0.698, 0.896]
    row_ys = [0.510, 0.270]
    cell_w, cell_h = 0.180, 0.190

    # Column headers
    text(ax, col_xs[0], 0.678, '+ Xu5P', ha='center', color=CRIMSON, fontsize=7.3, weight='bold')
    text(ax, col_xs[1], 0.678, '+ E4P', ha='center', color=NAVY, fontsize=7.3, weight='bold')

    # Row labels
    text(ax, 0.525, row_ys[0] + 0.015, 'Average', color=INK, fontsize=7.2, weight='bold')
    text(ax, 0.525, row_ys[0] - 0.040, 'drift', color=SLATE, fontsize=6.1)
    text(ax, 0.525, row_ys[1] + 0.015, 'Ordered', color=INK, fontsize=7.2, weight='bold')
    text(ax, 0.525, row_ys[1] - 0.040, 'schedule', color=SLATE, fontsize=6.1)

    matrix_specs = [
        (0, 0, 'xu', 'average',       'avg_full'),
        (1, 0, 'e4', 'average',       'joint_opt'),
        (0, 1, 'xu', 'chronological', 'loss'),
        (1, 1, 'e4', 'chronological', 'joint_opt'),
    ]

    for ci, ri, drv, model, mode in matrix_specs:
        r = get_trial(results, drv, model)
        assert r['lower'] == r['upper'] and len(r['drivers']) == 3
        dim, n = r['lower'], r['n']
        cx, cy = col_xs[ci], row_ys[ri]

        if mode == 'loss':
            bg, ec, lw = '#FCF0F2', CRIMSON, 1.1
        elif mode == 'joint_opt':
            bg, ec, lw = '#EFF6FA', NAVY, 1.05
        else:
            bg, ec, lw = '#F8FAFC', '#B7C8D2', 0.8

        ax.add_patch(FancyBboxPatch(
            (cx - cell_w / 2, cy - cell_h / 2), cell_w, cell_h,
            boxstyle='round,pad=0.002,rounding_size=0.014',
            facecolor=bg, edgecolor=ec, lw=lw,
            transform=ax.transAxes, zorder=2,
        ))

        # Big crisp dimension fraction at top of cell
        if mode == 'loss':
            top_lbl = f'{dim}/{n} (−1)'
            top_col = CRIMSON
            sub_lbl = 'transfer fails'
        elif mode == 'joint_opt' and model == 'chronological':
            top_lbl = f'{dim}/{n} full'
            top_col = NAVY
            sub_lbl = 'joint optimum'
        elif mode == 'joint_opt':
            top_lbl = f'{dim}/{n} full'
            top_col = NAVY
            sub_lbl = 'joint optimum'
        else:
            top_lbl = f'{dim}/{n} full'
            top_col = NAVY
            sub_lbl = 'average optimal'

        text(ax, cx, cy + 0.046, top_lbl, ha='center', color=top_col, fontsize=7.5, weight='bold', zorder=5)

        # 12 micro-state blocks across the middle of the cell
        seg_w = 0.0108
        seg_gap = 0.0022
        total_w = n * seg_w + (n - 1) * seg_gap
        sx0 = cx - total_w / 2
        seg_y = cy - 0.016
        seg_h = 0.042
        for k in range(n):
            sx = sx0 + k * (seg_w + seg_gap)
            if k < dim:
                fc = BLUE if mode == 'loss' else NAVY
                ax.add_patch(Rectangle(
                    (sx, seg_y - seg_h / 2), seg_w, seg_h,
                    facecolor=fc, edgecolor='white', lw=0.35,
                    transform=ax.transAxes, zorder=4,
                ))
            else:
                ax.add_patch(Rectangle(
                    (sx, seg_y - seg_h / 2), seg_w, seg_h,
                    facecolor=CRIMSON_LIGHT, edgecolor=CRIMSON, lw=0.85, hatch='////',
                    transform=ax.transAxes, zorder=4,
                ))

        text(ax, cx, cy - 0.064, sub_lbl, ha='center',
             color=CRIMSON if mode == 'loss' else SLATE, fontsize=5.8, style='italic', zorder=5)

    # Conservation law callout box underneath the 2x2 matrix
    ax.add_patch(FancyBboxPatch(
        (0.525, 0.018), 0.462, 0.105,
        boxstyle='round,pad=0.003,rounding_size=0.012',
        facecolor=CRIMSON_LIGHT, edgecolor=CRIMSON, lw=0.7, alpha=0.55,
        transform=ax.transAxes, zorder=2,
    ))
    text(ax, 0.756, 0.070,
         r'Lost mode (Ordered + Xu5P):  $x_{\mathrm{F6P}} + x_{\mathrm{S7P}} = x_{\mathrm{E4P}} + x_{\mathrm{G3P}}$',
         ha='center', color=CRIMSON, fontsize=6.7, weight='bold', zorder=3)


def common_axes(ax):
    for side in ['top', 'right', 'left']:
        ax.spines[side].set_visible(False)
    ax.grid(axis='x', color=GRID, zorder=0, lw=0.65)
    ax.tick_params(axis='y', length=0, pad=4)
    ax.tick_params(axis='x', length=3, pad=3)


def bounded(ax, y, lo, hi, color, lw=1.7, ms=5.0, clip_lo=None, clip_hi=None):
    if lo == hi:
        ax.plot(lo, y, 'o', color=color, ms=3.2, zorder=4)
        return
    d_lo = lo if clip_lo is None else max(lo, clip_lo)
    d_hi = hi if clip_hi is None else min(hi, clip_hi)
    ax.plot([d_lo, d_hi], [y, y], '-', color=color, linewidth=lw, zorder=4)
    if clip_lo is not None and lo < clip_lo:
        ax.plot(d_lo, y, '<', color=color, ms=3.5, zorder=5)
    else:
        ax.plot(d_lo, y, '|', color=color, ms=ms, mew=0.95, zorder=5)
    if clip_hi is not None and hi > clip_hi:
        ax.plot(d_hi, y, '>', color=color, ms=3.5, zorder=5)
    else:
        ax.plot(d_hi, y, '|', color=color, ms=ms, mew=0.95, zorder=5)


def panel_b(ax, archive):
    title = ax.inset_axes([-0.72, 0.99, 1.85, 0.18])
    title.axis('off')
    label(title, 'B', 'Fixed-cardinality driver selection')
    n_scores = len(archive['summary'])
    score_word = 'eight' if n_scores == 8 else ('seven' if n_scores == 7 else str(n_scores))
    text(title, 0.0, 0.43, f'139 of 156 planned episodes  ·  {score_word} ranking scores', color=SLATE, fontsize=7.0)
    names = {
        'thac_forward': r'Switching $\Lambda$',
        'thac_static': r'Averaged $\Lambda$',
        'temporal_broadcast_ratio': 'Broadcast ratio',
        'net_exposure': 'Net exposure',
        'union_hyperdegree': 'Static hyperdegree',
        'random': 'Random',
        'activation_closeness': 'Activation closeness',
        'temporal_closeness': 'Temporal closeness',
    }
    common_axes(ax)
    rows = [(x, names[x['metric']]) for x in archive['summary'] if x['metric'] in names]
    yy = list(range(len(rows)))
    ax.set(yticks=yy, yticklabels=[s for _, s in rows], ylim=(len(rows) - 0.22, -0.58), xlim=(77, 92.0))
    ax.set_xlabel('Mean terminal dimension (% of nodes)', fontsize=7.3, labelpad=5)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    for (row, name), y in zip(rows, yy):
        lo, hi = map(float, (row['mean_rho_lower_pct'], row['mean_rho_upper_pct']))
        c = {
            'thac_forward': NAVY,
            'thac_static': AMBER,
            'union_hyperdegree': CRIMSON,
            'random': SLATE,
        }.get(row['metric'], GRAY)
        bounded(ax, y - 0.14, lo, hi, c, 2.0, ms=5.5)
        ax.text((lo + hi) / 2, y + 0.22, f'{lo:.1f}–{hi:.1f}', ha='center', va='center', fontsize=6.0, color=c)
    for tick, (row, _) in zip(ax.get_yticklabels(), rows):
        tick.set_fontsize(6.6)
        if row['metric'] == 'thac_forward':
            tick.set_weight('bold')
            tick.set_color(NAVY)
        elif row['metric'] == 'thac_static':
            tick.set_weight('bold')
            tick.set_color(AMBER)


def panel_c(ax, archive):
    title = ax.inset_axes([-0.64, 0.99, 2.05, 0.18])
    title.axis('off')
    label(title, 'C', 'Paired improvement of Switching Λ')
    text(title, 0.0, 0.43, 'vs. static hyperdegree (navy)  ·  vs. Averaged Λ (amber)',
         color=SLATE, fontsize=6.6)

    stat_sub = archive['static']['subgroups']
    avg_sub = archive['avg']['subgroups']

    native = [
        ('DFA_hyperedges_naive', 'DFA naïve'),
        ('DFA_hyperedges_prime', 'DFA primed'),
        ('DFA_hyperedges_lin28+', 'DFA lin28+'),
        ('DFA_hyperedges_lin28-', 'DFA lin28−'),
        ('Witvliet_hyperedges', 'Witvliet'),
        ('SoCal_hyperedges', 'SoCal-derived'),
    ]
    assigned = [
        ('NDC-classes', 'NDC classes'),
        ('congress-bills', 'Congress bills'),
        ('email-Enron', 'Enron email'),
        ('email-Eu', 'EU email'),
        ('threads-ask-ubuntu', 'Ask Ubuntu'),
        ('contact-primary-school', 'Primary school'),
        ('contact-high-school', 'High school*'),
    ]
    assert set(stat_sub) == {k for k, _ in native + assigned}
    assert set(avg_sub) == {k for k, _ in native + assigned}

    items = [
        ('All episodes', archive['static']['all'], archive['avg']['all'], True),
        ('Native direction', archive['static']['native'], archive['avg']['native'], True),
    ] + [(name, stat_sub[k], avg_sub[k], False) for k, name in native] + [
        ('Assigned direction', archive['static']['assigned'], archive['avg']['assigned'], True),
    ] + [(name, stat_sub[k], avg_sub[k], False) for k, name in assigned]

    yy = []
    pos = 0.0
    for idx, (lbl, _, _, _) in enumerate(items):
        if idx in (1, 8):
            pos += 0.35
        yy.append(pos)
        pos += 1.0

    common_axes(ax)
    clip_lo, clip_hi = -16.0, 21.0
    ax.set(yticks=yy, yticklabels=[s for s, _, _, _ in items], ylim=(yy[-1] + 0.72, -1.35), xlim=(clip_lo, clip_hi))
    ax.axvline(0, color=SLATE, lw=0.85, linestyle=':', zorder=1)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.set_xlabel(r'Paired gain of Switching $\Lambda$ (pp)', fontsize=7.3, labelpad=5)

    for y, (lbl, r_stat, r_avg, emph) in zip(yy, items):
        s_lo, s_hi = float(r_stat['gain_lower_pp']), float(r_stat['gain_upper_pp'])
        a_lo, a_hi = float(r_avg['gain_lower_pp']), float(r_avg['gain_upper_pp'])

        bounded(ax, y - 0.16, s_lo, s_hi, NAVY, lw=1.85 if emph else 1.15, ms=4.2, clip_lo=clip_lo + 0.3, clip_hi=clip_hi - 0.3)
        bounded(ax, y + 0.16, a_lo, a_hi, AMBER, lw=1.85 if emph else 1.15, ms=4.2, clip_lo=clip_lo + 0.3, clip_hi=clip_hi - 0.3)

        ax.text(1.02, y, f"{r_stat['paired_cases']}/{r_stat['planned_cases']}",
                transform=ax.get_yaxis_transform(), ha='left', va='center',
                fontsize=5.95, color=INK, fontweight='bold' if emph else 'normal')
        ax.text(1.23, y, f"{r_stat['wins']}/{r_stat['losses']}",
                transform=ax.get_yaxis_transform(), ha='left', va='center',
                fontsize=5.95, color=NAVY, fontweight='bold' if emph else 'normal')
        ax.text(1.41, y, f"{r_avg['wins']}/{r_avg['losses']}",
                transform=ax.get_yaxis_transform(), ha='left', va='center',
                fontsize=5.95, color=AMBER, fontweight='bold' if emph else 'normal')

        if emph:
            ax.axhspan(y - 0.44, y + 0.44, color=LIGHT, zorder=-1)

    ax.text(1.02, -0.96, 'Pairs', transform=ax.get_yaxis_transform(), ha='left', va='center', weight='bold', fontsize=5.8, color=SLATE)
    ax.text(1.23, -0.96, 'W/L\n(Stat.)', transform=ax.get_yaxis_transform(), ha='left', va='center', weight='bold', fontsize=5.6, color=NAVY)
    ax.text(1.41, -0.96, 'W/L\n(Avg.)', transform=ax.get_yaxis_transform(), ha='left', va='center', weight='bold', fontsize=5.6, color=AMBER)

    for tick, (_, _, _, emph) in zip(ax.get_yticklabels(), items):
        tick.set_fontsize(6.2)
        if emph:
            tick.set_color(NAVY)
            tick.set_weight('bold')


def _load_topk_archive(topk_dir: Path):
    summary_csv = topk_dir / 'topk_accessibility_summary.csv'
    paired_csv = topk_dir / 'topk_accessibility_paired.csv'
    with summary_csv.open(newline='', encoding='utf-8') as f:
        summary = list(csv.DictReader(f))
    with paired_csv.open(newline='', encoding='utf-8') as f:
        paired = list(csv.DictReader(f))

    def extract(baseline_name: str):
        subgroups = {}
        all_row = native = assigned = None
        for r in paired:
            if r['baseline'] != baseline_name:
                continue
            if r['level'] == 'dataset':
                subgroups[r['group']] = r
            elif r['level'] == 'all' and r['group'] == 'all_cases':
                all_row = r
            elif r['level'] == 'direction' and r['group'] == 'source_direction':
                native = r
            elif r['level'] == 'direction' and r['group'] == 'assigned_direction':
                assigned = r
        return {'all': all_row, 'native': native, 'assigned': assigned, 'subgroups': subgroups}

    return {
        'summary': summary,
        'static': extract('union_hyperdegree'),
        'avg': extract('thac_static'),
    }


def render(dfa: Path | None, topk_dir: Path | None = None, out_dir: Path | None = None):
    results = json.loads((HERE / 'sensitivity_certificates.json').read_text(encoding='utf-8'))
    if topk_dir is None:
        cand = HERE / 'updated_topk_with_avg'
        topk_dir = cand if (cand / 'topk_accessibility_summary.csv').is_file() else (HERE / 'updated_topk')
    archive = _load_topk_archive(topk_dir)

    fig = plt.figure(figsize=(7.68, 6.12), facecolor='white')
    panel_a(fig.add_axes([0.042, 0.610, 0.916, 0.320]), results, dfa)
    fig.add_artist(Line2D([0.042, 0.958], [0.572, 0.572], transform=fig.transFigure, color=GRID, lw=1.0))
    panel_b(fig.add_axes([0.198, 0.075, 0.195, 0.400]), archive)
    panel_c(fig.add_axes([0.560, 0.075, 0.252, 0.400]), archive)



    target_dir = out_dir if out_dir is not None else (HERE / 'manuscript' / 'figures')
    target_dir.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(HERE / f'PNAS_Fig4.{ext}', dpi=330)
        if ext == 'pdf':
            fig.savefig(target_dir / 'fig4_dfa.pdf', dpi=330)
    plt.close(fig)
    print(f'Saved {target_dir / "fig4_dfa.pdf"} (from {topk_dir})')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dfa', type=Path, nargs='?', default=None)
    p.add_argument('--topk-dir', type=Path, default=None,
                   help='Directory with topk_accessibility_{summary,paired}.csv (default: updated_topk_with_avg)')
    p.add_argument('--out-dir', type=Path, default=None,
                   help='Output directory for fig4_dfa.pdf (default: manuscript/figures)')
    a = p.parse_args()
    render(a.dfa, a.topk_dir, a.out_dir)
