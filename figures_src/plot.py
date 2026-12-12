"""Fig. 4: Empirical metabolic case study and 139-episode driver-selection benchmark."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm

_FONT_DIR = Path('/home/qiyimeng/workspace/Font')
for _ttf in ('TIMES.TTF', 'TIMESBD.TTF', 'TIMESBI.TTF', 'TIMESI.TTF'):
    _fp = _FONT_DIR / _ttf
    if _fp.is_file():
        _fm.fontManager.addfont(str(_fp))

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from pilot import prepare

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


def panel_a(ax, results, dfa, archive):
    _, _, records, *_ = prepare(dfa)
    ax.set_axis_off()
    label(ax, 'A', 'A driver set can lose a dimension after transfer')
    text(ax, 0.0, 0.968, 'Primed pentose phosphate panel  ·  12 metabolites  ·  3 reversible carbon-transfer hyperedges',
         color=SLATE, fontsize=7.2)

    # Verify reaction directions across the 3 export-clock windows from primary data
    win_dirs = {}
    for rxn in ('TKT1', 'TALA', 'TKT2'):
        wins = {int(r['sigma']): r for r in records if r['condition'] == 'prime' and r['reaction'] == rxn}
        tail3, head3 = wins[3]['tail_nodes'], wins[3]['head_nodes']
        win_dirs[rxn] = [
            (wins[w]['tail_nodes'], wins[w]['head_nodes']) == (tail3, head3)
            for w in (1, 2, 3)
        ]
        assert win_dirs[rxn] == [True, False, True], f'Unexpected reversal pattern for {rxn}: {win_dirs[rxn]}'

    # -------------------------------------------------------------------------
    # LEFT HALF (x = 0.00 .. 0.48): Coupled metabolic hypergraph network
    # -------------------------------------------------------------------------
    text(ax, 0.0, 0.855, 'Coupled carbon-transfer module', weight='bold', color=NAVY, fontsize=7.6)

    # Subtle panel frame for the network
    ax.add_patch(FancyBboxPatch(
        (0.0, 0.195), 0.482, 0.615,
        boxstyle='round,pad=0.004,rounding_size=0.016',
        facecolor='#FAFBFD', edgecolor=GRID, lw=0.85,
        transform=ax.transAxes, zorder=1,
    ))

    # Shared metabolite coordinates (each metabolite appears ONCE)
    pos_m = {
        'R5P':  (0.048, 0.725),
        'S7P':  (0.242, 0.725),
        'F6P':  (0.436, 0.725),
        'G3P':  (0.242, 0.505),
        'Xu5P': (0.112, 0.285),
        'E4P':  (0.372, 0.285),
    }
    # Reaction junction coordinates
    pos_r = {
        'TKT1': (0.145, 0.725),
        'TALA': (0.339, 0.725),
        'TKT2': (0.242, 0.285),
    }

    # Draw hyperedge connections (W1 & W3 forward direction shown with solid arrows)
    # TKT1: {R5P, Xu5P} -> {S7P, G3P}
    net_arrow(ax, pos_m['R5P'], pos_r['TKT1'], color=BLUE, shrinkA=14, shrinkB=14)
    net_arrow(ax, pos_m['Xu5P'], pos_r['TKT1'], color=BLUE, rad=-0.10, shrinkA=11, shrinkB=11)
    net_arrow(ax, pos_r['TKT1'], pos_m['S7P'], color=BLUE, shrinkA=14, shrinkB=14)
    net_arrow(ax, pos_r['TKT1'], pos_m['G3P'], color=BLUE, rad=0.14, shrinkA=11, shrinkB=11)

    # TALA: {S7P, G3P} -> {F6P, E4P}
    net_arrow(ax, pos_m['S7P'], pos_r['TALA'], color=BLUE, shrinkA=14, shrinkB=14)
    net_arrow(ax, pos_m['G3P'], pos_r['TALA'], color=BLUE, rad=0.14, shrinkA=11, shrinkB=11)
    net_arrow(ax, pos_r['TALA'], pos_m['F6P'], color=BLUE, shrinkA=14, shrinkB=14)
    net_arrow(ax, pos_r['TALA'], pos_m['E4P'], color=BLUE, rad=-0.10, shrinkA=11, shrinkB=11)

    # TKT2: {Xu5P, E4P} -> {G3P, F6P}
    net_arrow(ax, pos_m['Xu5P'], pos_r['TKT2'], color=BLUE, shrinkA=15, shrinkB=15)
    net_arrow(ax, pos_m['E4P'], pos_r['TKT2'], color=BLUE, shrinkA=14, shrinkB=15)
    net_arrow(ax, pos_r['TKT2'], pos_m['G3P'], color=BLUE, shrinkA=10, shrinkB=10)
    # Smooth outer arc from TKT2 -> F6P curving cleanly below/right of E4P
    net_arrow(ax, (pos_r['TKT2'][0] + 0.028, pos_r['TKT2'][1] - 0.036),
              (pos_m['F6P'][0] + 0.014, pos_m['F6P'][1] - 0.048),
              color=BLUE, rad=0.52, shrinkA=2, shrinkB=4)

    # Draw metabolite nodes
    for m, xy in pos_m.items():
        if m == 'Xu5P':
            node_pill(ax, xy, 0.068, 0.095, m, fc=CRIMSON_LIGHT, ec=CRIMSON, lw=1.1, tc=CRIMSON, bold=True)
        elif m == 'E4P':
            node_pill(ax, xy, 0.062, 0.095, m, fc=BLUE_LIGHT, ec=NAVY, lw=1.1, tc=NAVY, bold=True)
        else:
            node_pill(ax, xy, 0.060, 0.092, m, fc='white', ec='#7E96A4', lw=0.85, tc=INK)

    # Draw reaction junction nodes
    for rxn, xy in pos_r.items():
        rxn_box(ax, xy, 0.064, 0.082, rxn)

    # Legend note inside bottom-left of network box
    text(ax, 0.015, 0.485, 'Solid arrows:\nW1 & W3\n(forward)', color=SLATE, fontsize=5.8, ha='left')


    # Clean, self-explanatory 3-window flux-direction timeline underneath the network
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
    # Connecting timeline chevrons between windows
    text(ax, 0.157, 0.083, '›', ha='center', color=SLATE, fontsize=9.0, weight='bold')
    text(ax, 0.325, 0.083, '›', ha='center', color=SLATE, fontsize=9.0, weight='bold')
    text(ax, 0.0, -0.042, 'Export-clock windows (all three carbon transfers flip sign in Window 2)',
         color=SLATE, fontsize=6.2)

    # Vertical divider between left and right halves
    ax.plot([0.506, 0.506], [0.015, 0.875], color=GRID, lw=1.0, transform=ax.transAxes)

    # -------------------------------------------------------------------------
    # RIGHT HALF (x = 0.525 .. 0.995): 12-state segmented accessibility tracks
    # -------------------------------------------------------------------------
    text(ax, 0.525, 0.855, 'Accessible state dimension (3 drivers; exact min. = 3)',
         weight='bold', color=NAVY, fontsize=7.6)
    text(ax, 0.525, 0.775, r'Shared drivers in all three rows: 6-phosphogluconolactone (6PGL), NADP$^+$',
         color=SLATE, fontsize=6.35)

    trials = [
        ('Average',       '+ Xu5P', get_trial(results, 'xu', 'average'),       NAVY,    'full'),
        ('Switching',     '+ Xu5P', get_trial(results, 'xu', 'chronological'), CRIMSON, 'loss'),
        ('Switching',     '+ E4P',  get_trial(results, 'e4', 'chronological'), NAVY,    'restored'),
    ]

    bar_x0 = 0.692
    seg_w = 0.0162
    seg_gap = 0.0028
    seg_h = 0.095
    row_ys = [0.605, 0.405, 0.205]

    for (model_lbl, drv_lbl, r, col, mode), ry in zip(trials, row_ys):
        assert r['lower'] == r['upper'] and len(r['drivers']) == 3
        dim, n = r['lower'], r['n']

        # Row label on the left of the bar
        text(ax, 0.525, ry + 0.022, model_lbl, color=INK, fontsize=7.0, weight='bold')
        drv_col = CRIMSON if drv_lbl == '+ Xu5P' and mode == 'loss' else (NAVY if mode == 'restored' else SLATE)
        text(ax, 0.525, ry - 0.036, drv_lbl, color=drv_col, fontsize=6.6, weight='bold')

        # 12 segmented state cells
        for k in range(n):
            sx = bar_x0 + k * (seg_w + seg_gap)
            if k < dim:
                if mode == 'restored' and k == n - 1:
                    fc, ec, lw = BLUE, NAVY, 0.85
                else:
                    fc, ec, lw = NAVY if mode != 'loss' else '#3B7EA1', 'white', 0.45
                ax.add_patch(Rectangle(
                    (sx, ry - seg_h / 2), seg_w, seg_h,
                    facecolor=fc, edgecolor=ec, lw=lw,
                    transform=ax.transAxes, zorder=4,
                ))
            else:
                # Lost 12th degree of freedom: crimson hatched empty cell
                ax.add_patch(Rectangle(
                    (sx, ry - seg_h / 2), seg_w, seg_h,
                    facecolor=CRIMSON_LIGHT, edgecolor=CRIMSON, lw=1.0, hatch='////',
                    transform=ax.transAxes, zorder=4,
                ))

        # Concise inline outcome tag to the right of the 12-cell track
        end_x = bar_x0 + n * (seg_w + seg_gap) + 0.010
        if mode == 'full':
            text(ax, end_x, ry, f'{dim}/{n} full', color=NAVY, fontsize=6.8, weight='bold')
        elif mode == 'loss':
            text(ax, end_x, ry, f'{dim}/{n} (−1)', color=CRIMSON, fontsize=6.8, weight='bold')
        else:
            text(ax, end_x, ry, f'{dim}/{n} restored', color=NAVY, fontsize=6.8, weight='bold')

    # Clean transition annotations between rows (left side)
    net_arrow(ax, (0.652, 0.565), (0.652, 0.445), color=CRIMSON, lw=1.0, shrinkA=0, shrinkB=0, ms=6.0)
    text(ax, 0.642, 0.505, 'transfer', ha='right', color=CRIMSON, fontsize=5.9, style='italic')
    net_arrow(ax, (0.652, 0.365), (0.652, 0.245), color=AMBER, lw=1.0, shrinkA=0, shrinkB=0, ms=6.0)
    text(ax, 0.642, 0.305, 'reselect', ha='right', color=AMBER, fontsize=5.9, style='italic')

    # Conservation law callout box underneath the 3 tracks
    ax.add_patch(FancyBboxPatch(
        (0.525, 0.018), 0.470, 0.105,
        boxstyle='round,pad=0.003,rounding_size=0.012',
        facecolor=CRIMSON_LIGHT, edgecolor=CRIMSON, lw=0.7, alpha=0.55,
        transform=ax.transAxes, zorder=2,
    ))
    text(ax, 0.760, 0.070,
         r'Lost mode with Xu5P:  $x_{\mathrm{F6P}} + x_{\mathrm{S7P}} = x_{\mathrm{E4P}} + x_{\mathrm{G3P}}$',
         ha='center', color=CRIMSON, fontsize=7.0, weight='bold', zorder=3)


def common_axes(ax):
    for side in ['top', 'right', 'left']:
        ax.spines[side].set_visible(False)
    ax.grid(axis='x', color=GRID, zorder=0, lw=0.65)
    ax.tick_params(axis='y', length=0, pad=4)
    ax.tick_params(axis='x', length=3, pad=3)


def bounded(ax, y, lo, hi, color, lw=1.7, ms=6):
    if lo == hi:
        ax.plot(lo, y, 'o', color=color, ms=3.6, zorder=4)
    else:
        ax.plot([lo, hi], [y, y], '-', color=color, linewidth=lw, zorder=4)
        ax.plot([lo, hi], [y, y], '|', color=color, ms=ms, mew=0.95, zorder=5)


def panel_b(ax, archive):
    title = ax.inset_axes([-0.72, 0.99, 1.85, 0.18])
    title.axis('off')
    label(title, 'B', 'Equal-budget driver selection')
    text(title, 0.0, 0.43, '139 of 156 planned episodes  ·  seven ranking scores', color=SLATE, fontsize=7.0)
    names = {
        'thac_forward': 'Proposed (incidence span)',
        'temporal_broadcast_ratio': 'Broadcast ratio',
        'net_exposure': 'Net exposure',
        'union_hyperdegree': 'Static hyperdegree',
        'random': 'Random (8 draws)',
        'activation_closeness': 'Activation closeness',
        'temporal_closeness': 'Temporal closeness',
    }
    common_axes(ax)
    rows = [(x, names[x['metric']]) for x in archive['summary']]
    yy = list(range(len(rows)))
    ax.set(yticks=yy, yticklabels=[s for _, s in rows], ylim=(6.8, -0.58), xlim=(77, 92.0))
    ax.set_xlabel('Mean terminal dimension (% of nodes)', fontsize=7.3, labelpad=5)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    for (row, name), y in zip(rows, yy):
        lo, hi = map(float, (row['mean_rho_lower_pct'], row['mean_rho_upper_pct']))
        c = {'thac_forward': NAVY, 'union_hyperdegree': CRIMSON, 'random': AMBER}.get(row['metric'], GRAY)
        bounded(ax, y - 0.13, lo, hi, c, 2.0)
        ax.text((lo + hi) / 2, y + 0.21, f'{lo:.1f}–{hi:.1f}', ha='center', va='center', fontsize=6.3, color=c)
    for tick, (row, _) in zip(ax.get_yticklabels(), rows):
        tick.set_fontsize(6.7)
        if row['metric'] == 'thac_forward':
            tick.set_weight('bold')
            tick.set_color(NAVY)


def panel_c(ax, archive):
    title = ax.inset_axes([-0.66, 0.99, 1.98, 0.18])
    title.axis('off')
    label(title, 'C', 'Paired gains over static hyperdegree')
    text(title, 0.0, 0.43, 'Same episodes and budgets  ·  gain in percentage points', color=SLATE, fontsize=7.0)
    files = archive['subgroups']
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
        ('contact-high-school', 'High school'),
    ]
    assert set(files) == {k for k, _ in native + assigned}
    items = [('Native direction', archive['native'], True, NAVY)] + [(name, files[k], False, BLUE) for k, name in native]
    items += [('Assigned direction', archive['assigned'], True, NAVY)] + [(name, files[k], False, BLUE) for k, name in assigned]
    yy = [i + (0.4 if i >= 7 else 0) for i in range(len(items))]
    common_axes(ax)
    ax.set(yticks=yy, yticklabels=[s for s, _, _, _ in items], ylim=(15.12, -1.04), xlim=(-26, 28))
    ax.axvline(0, color=SLATE, lw=0.85, linestyle=':', zorder=1)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.set_xlabel('Proposed − static hyperdegree (pp)', fontsize=7.3, labelpad=5)
    for y, (_, r, emph, base) in zip(yy, items):
        lo, hi = float(r['gain_lower_pp']), float(r['gain_upper_pp'])
        col = AMBER if lo <= 0 <= hi else base
        bounded(ax, y, lo, hi, col, lw=2.0 if emph else 1.1, ms=5.0)
        ax.text(1.025, y, f"{r['paired_cases']}/{r['planned_cases']}", transform=ax.get_yaxis_transform(),
                ha='left', va='center', fontsize=6.4, color=INK, fontweight='bold' if emph else 'normal')
        s = '/'.join(r[k] for k in ('wins', 'losses', 'ties', 'unresolved_pairs'))
        ax.text(1.25, y, s, transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=6.45, color=INK,
                fontweight='bold' if emph else 'normal')
        if emph:
            ax.axhspan(y - 0.42, y + 0.42, color=LIGHT, zorder=-1)
    ax.text(1.025, -0.77, 'Pairs', transform=ax.get_yaxis_transform(), ha='left', va='center', weight='bold', fontsize=6.3, color=SLATE)
    ax.text(1.25, -0.77, 'W/L/T/U', transform=ax.get_yaxis_transform(), ha='left', va='center', weight='bold', fontsize=6.3, color=SLATE)
    for tick, (_, _, emph, _) in zip(ax.get_yticklabels(), items):
        tick.set_fontsize(6.6)
        if emph:
            tick.set_color(NAVY)
            tick.set_weight('bold')


def render(dfa):
    results = json.loads((HERE / 'sensitivity_certificates.json').read_text())
    archive = json.loads((HERE / 'topk_audit.json').read_text())
    fig = plt.figure(figsize=(7.68, 6.05), facecolor='white')
    panel_a(fig.add_axes([0.042, 0.612, 0.916, 0.320]), results, dfa, archive)
    fig.add_artist(Line2D([0.042, 0.958], [0.576, 0.576], transform=fig.transFigure, color=GRID, lw=1.0))
    panel_b(fig.add_axes([0.205, 0.115, 0.195, 0.365]), archive)
    panel_c(fig.add_axes([0.585, 0.115, 0.242, 0.365]), archive)
    fig.text(0.042, 0.030,
             'Fixed parameter values  ·  B–C use direction-corrected DFA reactions  ·  W/L/T/U = win / loss / tie / unresolved',
             fontsize=6.55, color=SLATE)
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(HERE / f'PNAS_Fig4.{ext}', dpi=330)
        if ext == 'pdf':
            (HERE / 'manuscript' / 'figures').mkdir(parents=True, exist_ok=True)
            fig.savefig(HERE / 'manuscript' / 'figures' / 'fig4_dfa.pdf', dpi=330)
    plt.close(fig)
    print(f'Saved {HERE / "manuscript" / "figures" / "fig4_dfa.pdf"}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dfa', type=Path)
    render(p.parse_args().dfa)
