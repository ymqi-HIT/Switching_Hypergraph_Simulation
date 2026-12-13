"""Generate SI Appendix Fig. S1 (connected constructions and optimal-set membership)."""
import os
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
from matplotlib.patches import FancyBboxPatch

_FONT_DIR = Path(os.environ.get('PNAS_FONT_DIR', str(Path.home() / 'workspace' / 'Font')))
for _ttf in ('TIMES.TTF', 'TIMESBD.TTF', 'TIMESBI.TTF', 'TIMESI.TTF'):
    _fp = _FONT_DIR / _ttf
    if _fp.is_file():
        _fm.fontManager.addfont(str(_fp))

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / 'manuscript' / 'figures'
FIGS.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Nimbus Roman', 'Liberation Serif', 'Times', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 9,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'axes.labelcolor': '#263e52',
    'text.color': '#193348',
    'axes.edgecolor': '#a2b1b8',
    'xtick.color': '#324d5e',
    'ytick.color': '#324d5e',
})

BLUE = '#3B7EA1'
CRIMSON = '#B23A48'
NAVY = '#1B4965'

fig, axs = plt.subplots(1, 3, figsize=(9.2, 2.57), gridspec_kw={'width_ratios': [1.0, 1.0, 1.32]})
fig.subplots_adjust(left=0.01, bottom=0.07, right=0.99, top=0.84, wspace=0.14)

titles = ['A   Shared output', 'B   Reversed cascade', 'C   Optimal membership']
for k, (ax, title) in enumerate(zip(axs, titles)):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    ax.set_title(title, loc='left', fontsize=10, weight='bold', color=NAVY)
    if k < 2:
        col = [BLUE, CRIMSON][k]
        rows = [
            [r'$a_i\ \longrightarrow\ \{b_i,z\}$', r'$a_i\ \longrightarrow\ \{c_i,z\}$'],
            [r'$\{b_i,c_i\}\ \longrightarrow\ d_i$', r'$\{a,b_i\}\ \longrightarrow\ c_i$'],
        ][k]
        for j, line in enumerate(rows):
            y = 0.85 - 0.28 * j
            ax.add_patch(FancyBboxPatch(
                (0.012, y - 0.105), 0.955, 0.21,
                boxstyle='round,pad=0.006,rounding_size=0.03',
                fc=col, alpha=0.09, ec='none'
            ))
            ax.text(0.06, y, str(j + 1), va='center', color=col, weight='bold')
            ax.text(0.55, y, line, va='center', ha='center', color=col, fontsize=12)
        counts = [['$q+1$', '$2q+1$'], ['$2q+1$', '$q+1$']][k]
        for j, (label, val) in enumerate(zip(['Switched', 'Average'], counts)):
            ax.text(0.025, 0.324 - 0.142 * j, label, va='center')
            ax.text(0.94, 0.324 - 0.142 * j, val, va='center', ha='right')
        ax.text(0.49, 0.006, [r'$\Delta=+q$', r'$\Delta=-q$'][k],
                ha='center', weight='bold', color=col, fontsize=12)
    else:
        col_xs = [0.405, 0.640, 0.875]
        box_w = 0.205
        for j, s in enumerate(['$a,b_1,b_2$', '$c_1,d_1$', '$c_2,d_2$']):
            ax.text(col_xs[j], 0.87, s, ha='center', fontsize=8.8)
        row_lbls = [r'$(\mathcal{H}^{(1)},\mathcal{H}^{(2)})$', r'$(\mathcal{H}^{(2)},\mathcal{H}^{(1)})$']
        for i, s in enumerate(row_lbls):
            y = 0.66 - i * 0.258
            ax.text(0.265, y, s, va='center', ha='right', fontsize=8.4, color=NAVY)
            for j, val in enumerate([[1, 0, 0.5], [1, 0.5, 0]][i]):
                x = col_xs[j]
                ax.add_patch(FancyBboxPatch(
                    (x - box_w / 2, y - 0.104), box_w, 0.208,
                    boxstyle='round,pad=0.004,rounding_size=0.02',
                    fc={0: '#e8edf0', 1: BLUE, 0.5: '#c39bb6'}[val], ec='none'
                ))
                ax.text(x, y, {0: '0', 1: '1', 0.5: '½'}[val],
                        ha='center', va='center',
                        color='white' if val == 1 else NAVY,
                        weight='bold', fontsize=11)
        ax.text(0.64, 0.171, 'One reversed cascade per order', ha='center', fontsize=8.0)
        ax.text(0.64, 0.005, 'Four drivers in either order', ha='center', weight='bold', fontsize=8.2)

out_pdf = FIGS / 'figS1_constructions.pdf'
fig.savefig(out_pdf, bbox_inches='tight')
fig.savefig(FIGS / 'figS1_constructions.png', dpi=220, bbox_inches='tight')
plt.close(fig)
print(f'Saved {out_pdf}')