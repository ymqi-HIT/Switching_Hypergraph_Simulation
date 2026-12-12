"""Common-terminal baseline comparison (Fig. 2) with explicit denominators in Panel B."""
from pathlib import Path
import csv
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm

_FONT_DIR = Path('/home/qiyimeng/workspace/Font')
for _ttf in ('TIMES.TTF', 'TIMESBD.TTF', 'TIMESBI.TTF', 'TIMESI.TTF'):
    _fp = _FONT_DIR / _ttf
    if _fp.is_file():
        _fm.fontManager.addfont(str(_fp))

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / 'dong' / 'dong_timing_raw.csv'
OUT_DIR = ROOT / 'manuscript' / 'figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)

with RAW_CSV.open(newline='') as f:
    rows = list(csv.DictReader(f))

methods = ['proposed', 'dong_snapshot_extension', 'dong_origin']
labels = ['Proposed', 'Dong, all windows', 'Dong, averaged']
colors = ['#1B4965', '#3B7EA1', '#B23A48']
markers = ['o', 's', '^']
sizes = sorted({int(r['n']) for r in rows})

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 7.8,
    'text.color': '#1B4965',
    'axes.labelcolor': '#243841',
    'axes.edgecolor': '#8FA1AB',
    'xtick.color': '#243841',
    'ytick.color': '#243841',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
})

fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.85))
fig.subplots_adjust(left=0.075, right=0.985, bottom=0.30, top=0.80, wspace=0.40)

by = defaultdict(list)
for r in rows:
    by[int(r['n']), r['method']].append(r)
    assert r['status'] in ('verified_full', 'verified_nonfull', 'resource_unresolved',
                           'rank_unresolved', 'deadline_exceeded')

titles = [
    'A   Full dimension certified',
    'B   Dimension bounds (replayed)',
    'C   Capped wall time'
]
for a, title in zip(axs, titles):
    a.set_title(title, loc='left', fontsize=8.8, weight='bold', color='#1B4965', pad=9)
    a.set_xticks(range(len(sizes)), sizes)
    a.set_xlabel('Nodes', labelpad=3)
    a.grid(axis='y', color='#E8EEF2', lw=0.7)
    a.set_axisbelow(True)
    a.tick_params(axis='both', length=2.5, width=0.7)
    a.set_xlim(-0.38, 4.42)

for j, (m, color, marker) in enumerate(zip(methods, colors, markers)):
    xpos = np.arange(len(sizes)) + 0.16 * (j - 1)
    score = []
    dt = []
    for x, n in zip(xpos, sizes):
        cases = by[n, m]
        assert len(cases) == 10
        full = [r for r in cases if r['status'] == 'verified_full']
        observed = [r for r in cases if r['rank_lower']]
        k_obs = len(observed)
        score.append(len(full))
        dt.append((sum(float(r['completion_seconds']) for r in full) + (10 - len(full)) * 30.0) / 10.0)
        low, high = [100.0 * sum(int(r[k]) for r in observed) / (n * k_obs) for k in ('rank_lower', 'rank_upper')]

        low_cov = k_obs < 5
        alpha_pt = 0.55 if low_cov else 1.0
        ls_bar = '--' if low_cov else '-'

        axs[1].vlines(x, low, high, lw=1.25, color=color, linestyle=ls_bar, alpha=alpha_pt)
        axs[1].plot(x, low, marker, ms=3.9, mfc='white', mew=1.0, color=color, alpha=alpha_pt)
        if low != high:
            axs[1].plot(x, high, marker, ms=3.4, mfc=color, color=color, alpha=alpha_pt)

        if k_obs < 10:
            if m == 'dong_origin':
                y_off = -3.4 if n == 20 else -4.9
                x_off = 0.08 if n == 20 else 0.14
                axs[1].text(x + x_off, low + y_off, f'{k_obs}/10',
                            ha='center', va='top', fontsize=6.4, color=color, weight='bold')
            elif m == 'dong_snapshot_extension':
                axs[1].text(x - 0.16, low - 2.4, f'{k_obs}/10',
                            ha='center', va='top', fontsize=6.2, color=color)

    axs[0].plot(xpos, score, '-', marker=marker, lw=1.3, ms=4.3, color=color, label=labels[j])
    axs[2].plot(xpos, dt, '-', marker=marker, lw=1.3, ms=4.3, color=color)

axs[0].set(ylim=(-0.5, 10.65), yticks=[0, 2, 4, 6, 8, 10], ylabel='Tasks out of 10')
axs[1].set(ylim=(70, 102.5), yticks=[70, 80, 90, 100], ylabel='Mean terminal dimension (%)')
axs[2].set(ylim=(-0.9, 31.6), yticks=[0, 10, 20, 30], ylabel='Mean capped time (s)')

axs[1].text(0.03, 0.06, 'Labels show k/10 replayed\n(unlabeled = 10/10); faded < 5/10',
            transform=axs[1].transAxes, fontsize=6.3, color='#5B6B73', va='bottom', ha='left')

fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.51, 0.095),
           frameon=False, ncol=3, handlelength=1.6, columnspacing=1.6, fontsize=8.0)
fig.text(0.51, 0.022,
         'Two budgets per size  ·  Panel B averages only tasks returning a replayed rank record  ·  shared-load wall time, 30 s cap',
         ha='center', color='#5B6B73', fontsize=6.9)

fig.savefig(OUT_DIR / 'fig2_dong.pdf')
fig.savefig(OUT_DIR / 'fig2_dong.png', dpi=220)
print(f'Saved {OUT_DIR / "fig2_dong.pdf"}')
