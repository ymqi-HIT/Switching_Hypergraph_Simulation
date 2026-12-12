"""Assemble P0 + P1 + P2 finalized PNAS main and SI manuscripts with all 4 main figures + SI Fig. S1."""
from pathlib import Path
import csv
import re
import shutil

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / 'source_manuscript'
ALIGNED = ROOT
BUILD = ROOT / 'manuscript'
FIGS = BUILD / 'figures'
FIGS.mkdir(parents=True, exist_ok=True)

# Verify all 4 finalized main figures + SI Fig. S1 exist in manuscript/figures/
for _req_fig in ('fig1_pnas_merged.pdf', 'fig2_dong.pdf', 'fig3_pnas_discovery.pdf', 'fig4_dfa.pdf', 'figS1_constructions.pdf'):
    if not (FIGS / _req_fig).is_file():
        print(f'[WARN] Missing {FIGS / _req_fig} — run the corresponding script in figures_src/ before compiling LaTeX.')

main = (SRC_DIR / 'manuscript_pnas_main.tex').read_text()
si = (SRC_DIR / 'manuscript_pnas_si.tex').read_text()

def take_figure(text, label):
    for m in re.finditer(r'\\begin\{figure\*\}.*?\\end\{figure\*\}', text, re.S):
        if f'\\label{{fig:{label}}}' in m.group():
            return m.group()
    raise ValueError(f'Figure label fig:{label} not found')

def make_fig(filename, label, caption, width=r'\textwidth'):
    return (
        r'\begin{figure*}[t]' + '\n'
        r'\centering' + '\n'
        rf'\includegraphics[width={width}]{{figures/{filename}}}' + '\n'
        rf'\caption{{{caption}}}' + '\n'
        rf'\label{{fig:{label}}}' + '\n'
        r'\end{figure*}'
    )

# ============================================================================
# P1: MAIN MANUSCRIPT
# ============================================================================

# 1.1 Merge Fig. 1 (switching-snapshots + order -> fig1_pnas_merged.pdf)
fig1_caption = (
    r'\textbf{Switching polynomial hypergraph dynamics and schedule-order sensitivity.} '
    r'(A) Three consecutive windows with continuously driven nodes $D=\{1,2\}$ (double circles). '
    r'In $\mathcal H_1$, the conjunctive gate $e_1(\theta_1)$ activates node 3 while nodes 4 and 5 stay at rest ($S_1=\{1,2,3\}$). '
    r'In $\mathcal H_2$, the broadcast hyperedge $e_2(\theta_2)$ drives nodes 4 and 5 identically, locking $x_4(t)=x_5(t)$. '
    r'In $\mathcal H_3$, $e_3(\theta_2)$ reuses the shared weight $\theta_2$ ($\pi(2,e_2)=\pi(3,e_3)$). '
    r'(B) Reversing two windows alters the minimum driver count without changing interactions, gains, or durations. '
    r'With $D=\{1,2\}$, the forward schedule $(\mathcal H_A,\mathcal H_B)$ activates node 3 before switching and produces a four-dimensional terminal set (two-dimensional open projection onto $(x_3,x_4)$, $m^\star=2$). '
    r'The reversed schedule $(\mathcal H_B,\mathcal H_A)$ leaves the gate in $\mathcal H_B$ silent and confines the terminal projection to $x_4=\theta_2 x_3^2/(2\theta_1)$, dropping dimension to three and raising $m^\star$ to three.'
)
fig1_block = make_fig('fig1_pnas_merged.pdf', 'concept', fig1_caption, width=r'\textwidth')
main = main.replace(take_figure(main, 'switching-snapshots'), fig1_block)
main = main.replace(take_figure(main, 'order'), '')
main = main.replace(r'\ref{fig:switching-snapshots}', r'\ref{fig:concept}A')
main = main.replace(r'\ref{fig:order}', r'\ref{fig:concept}B')

# 1.2 Move old fig:families -> SI Fig. S1
families_block = take_figure(main, 'families')
supp_families = (
    families_block
    .replace('figure*', 'figure')
    .replace(r'figures/fig3.pdf', r'figures/figS1_constructions.pdf')
    .replace(r'\label{fig:families}', r'\label{fig:si_families}')
)
main = main.replace(families_block, '')
for suffix in 'ABC':
    main = main.replace(r'Fig.~\ref{fig:families}' + suffix, r'\emph{SI Appendix}, Fig.~S1' + suffix)
main = main.replace(
    r'Figs.~\ref{fig:concept}B and~\ref{fig:families}',
    r'Fig.~\ref{fig:concept}B and \emph{SI Appendix}, Fig.~S1'
)

# 1.3 Insert Fig. 2 (Dong common-terminal benchmark) with explicit Panel B denominator clarity
fig2_caption = (
    r'\textbf{Common-terminal benchmark against Dong-inspired selectors at matched driver budgets.} '
    r'Five frozen four-window switching systems at each size ($n\in\{6,10,20,30,50\}$) are evaluated at two exact budgets ($\lceil n/2\rceil$ and $\lceil 2n/3\rceil$, giving 10 tasks per size and method). '
    r'Baseline selectors apply the hypergraph controllability criterion of Dong et al.~\cite{dong} to the time-averaged drift or across individual windows; all selected sets are scored and replayed on the same original ordered schedule. '
    r'(A) Tasks certified to reach full terminal dimension $n$ out of 10. '
    r'(B) Mean lower and upper terminal-dimension bounds among tasks returning a replayed rank record within the 30-s cap; incomplete denominators ($k/10$) are labeled directly, and points with fewer than half of tasks completed ($<5/10$) are faded to highlight survivorship conditioning (complete counts in \emph{SI Appendix}, Section~S8 and Table~S6). '
    r'(C) Mean end-to-end wall time on a shared host (six concurrent single-threaded workers), assigning the 30-s cap to any task without a full-dimension certificate.'
)
fig2_block = make_fig('fig2_dong.pdf', 'dong_bench', fig2_caption, width=r'\textwidth')
benchmark_section = (
    '\n'
    r'\subsection*{Benchmarking selectors at a common terminal horizon}' + '\n'
    r'We tested the proposed selector and two adaptations of the hypergraph controllability approach of Dong et al.~\cite{dong} on 25 frozen four-window switching systems across five sizes and two matched driver budgets (50 tasks per method). '
    r'The baseline selectors evaluate candidate sets using the averaged drift or a per-window extension, and a common endpoint verifier scores and replays every selected set on the original ordered schedule. '
    r'Across all 50 tasks per method, full terminal dimension was certified in 48 tasks for the proposed selector, 39 for the all-windows baseline, and 24 for the averaged baseline (Fig.~\ref{fig:dong_bench}A). '
    r'At 50 nodes the corresponding counts were 10, 7, and 1 out of 10. '
    r'Mean terminal-dimension bounds in Fig.~\ref{fig:dong_bench}B average only over tasks that returned a replayable rank record within 30~s; because the averaged baseline timed out on 22 of 30 tasks at $n\ge 20$ (leaving denominators of 4/10, 2/10, and 2/10), those conditional bounds must be read alongside the completion rates in panel~A and the capped end-to-end times in panel~C (\emph{SI Appendix}, Section~S8 and Table~S6).' + '\n\n'
    + fig2_block + '\n'
)
anchor = r'\subsection*{Two connected families with opposite effects}'
assert anchor in main
main = main.replace(anchor, benchmark_section + '\n' + anchor, 1)

# 1.4 Reorder empirical sections (DFA + 139 TOP_K) right before Discussion so Fig. 3 = Discovery, Fig. 4 = Empirical
idx_dfa = main.index(r'\subsection*{A reaction panel can retain')
idx_comp = main.index(r'\subsection*{Comparing optima', idx_dfa)
dfa_chunk = main[idx_dfa:idx_comp]
main = main[:idx_dfa] + main[idx_comp:]
main = main.replace(r'\section*{Discussion}', dfa_chunk + '\n' + r'\section*{Discussion}', 1)

# 1.5 Replace Fig. 3 (fig4.pdf -> fig3_pnas_discovery.pdf) and align caption + text references (zero new parameters!)
old_fig3 = take_figure(main, 'survey')
fig3_caption = (
    r'\textbf{Structural phase separation, linear scaling, and mechanistic certification across 960 matched pairs.} '
    r'(A) Mechanistic phase map of certified mean driver differences from Eq.~\eqref{eq:bounds} across six structural groups (160 pairs per cell; positive values favor switching). '
    r'Single-tail multi-head broadcasts ($1\to 2$) yield certified savings ($[+3.7,+8.1]$~pp), whereas every group with multi-tail conjunctive gates reverses sign to certified costs. '
    r'(B) Linear growth of the certified driver gap $\Delta$ in node count $n$ for the two extreme groups ($1\to 2$ and $2\to 1$) across both the primary ($n\le 100$, filled circles) and independent-seed replication ($n\le 120$, open squares) runs, benchmarked against the Theorem~\ref{thm:families} bounds $\pm(n-1)/3$ (dashed lines). '
    r'(C) Complete mechanistic partition of all 960 primary pairs by their switching activation-bound margin and averaged incidence-bound margin (percentage points of $n$): all 123 certified savings (100\%) lie in the incidence-bound quadrant and all 504 certified costs (100\%) lie in the activation-bound quadrant, with 0/960 in the forbidden quadrant. '
    r'(D) Share of each 160-pair group certified as a saving, cost, or tie (44\%--98\%). Complete group-by-size tables appear in \emph{SI Appendix}, Section~S5.'
)
new_fig3 = make_fig('fig3_pnas_discovery.pdf', 'survey', fig3_caption, width=r'\textwidth')
main = main.replace(old_fig3, new_fig3, 1)

# Align Fig. 3 in-text panel pointers to match the new 4-panel Discovery Fig. 3
main = main.replace(
    r'with 123 savings, 504 costs and 24 ties (Fig.~\ref{fig:survey}B).',
    r'with 123 savings, 504 costs and 24 ties (Fig.~\ref{fig:survey}C,D).'
)
main = main.replace(
    r'Five of the six group means retained their signs at every original size (Fig.~\ref{fig:survey}A,C).',
    r'Five of the six group means retained their signs at every original size (Fig.~\ref{fig:survey}A,B).'
)
main = main.replace(
    r'At 100 nodes we could classify 134 of 192 pairs but certify both minima in only two (Fig.~\ref{fig:survey}D).',
    r'At 100 nodes we could classify 134 of 192 pairs but certify both minima in only two (\emph{SI Appendix}, Table~S3).'
)

# 1.6 Update Fig. 4 path, SoCal robustness framing, and caption admission note
main = main.replace('figures/PNAS_Fig4.pdf', 'figures/fig4_dfa.pdf')
main = main.replace(
    'For the 72 episodes with directions supplied by the source records, this interval is 8.32--8.67 points, with 60 wins, 10 ties and 2 unresolved comparisons. Excluding the 12 SoCal-derived episodes gives approximately 6.28--6.71 points in that stratum',
    'The mean gain remains positive after excluding the 12 SoCal-derived proxy episodes, at approximately 6.28--6.71 points across the remaining 60 direction-supplied episodes. Across all 72 episodes with supplied directions, the interval is 8.32--8.67 points, with 60 wins, 10 ties and 2 unresolved comparisons'
)
main = main.replace(
    'The 72 native-direction episodes include four conditions from one DFA source.',
    'The 72 episodes with supplied directions include four DFA conditions from one source and 12 SoCal-derived proxy models; the 17 absent assigned-direction episodes (including 10 high-school episodes) reflect deterministic pre-ranking admission criteria (\\emph{SI Appendix}, Section~S7).'
)
main = main.replace(
    'The accompanying source archives contain the reaction-panel export, experimental generator, DFA and synthetic witnesses, ranking tables, source-direction audit, correction receipts, coverage tables, and plotting and replay code. The public DFA method is documented in Ref.~\\cite{dfa2017}. Figures~\\ref{fig:concept}A and~\\ref{fig:concept}B are drawn in the manuscript source.',
    'The accompanying source archives contain the reaction-panel export, experimental generator, verified DFA, synthetic and benchmark witnesses, the complete 139-case / 1,946-record ranking archive, admission and orientation ledgers, coverage tables, and plotting and replay code. The public DFA method is documented in Ref.~\\cite{dfa2017}.'
)

# ============================================================================
# P2: SI APPENDIX
# ============================================================================

si = si.replace(
    r'\usepackage{booktabs,tabularx,longtable,xcolor,microtype,caption}',
    r'\usepackage{booktabs,tabularx,longtable,xcolor,microtype,caption,graphicx}'
)
si = si.replace(
    r'\renewcommand{\thetable}{S\arabic{table}}',
    r'\renewcommand{\thetable}{S\arabic{table}}' + '\n' + r'\renewcommand{\thefigure}{S\arabic{figure}}'
)
si = si.replace(r'Fig.~\ref{M-fig:order}', r'Fig.~\ref{M-fig:concept}B')
si = si.replace(r'Fig.~\ref{M-fig:families}C', r'Fig.~\ref{fig:si_families}C')
si = si.replace(
    r'\section{Paired experiments and complete denominators}',
    supp_families + '\n\n' + r'\section{Paired experiments and complete denominators}'
)

# S6: DFA provenance + Chandrasekaran 2017 + export clock
si = si.replace(
    'Time coordinates, including window widths, were used as supplied. The provenance of the derived export, including the original flux file, model version, temporal units and omission rule, requires source-level confirmation.',
    r'The public DFA study documents the Duarte human reconstruction as its primary model, with Recon 2.0 and a mouse reconstruction used for validation~\cite{dfa_si}. The byte-identical archival input to the empirical runner is available and the direction audit links its rows to modeled occurrences. A mapping from this derived CSV to an original flux output, exact model version, physical time units, and the export omission rule was unavailable. We therefore use the supplied numerical window coordinates and report time in export units without inferring physical units.'
)

# S7: 10-s aligned budget + 25-s probe
si = si.replace(
    'Rank search in the correction used a 1.25-s per-selection budget, compared with 10 s in the archived run.',
    'We ran all 40 modified DFA cases through the original ranking API with the exact archived 10-s candidate and replay budgets, 60-s feature budget, and identical seeds and draw counts, so all 139 episodes share identical nominal search settings. Of the 560 corrected rank records, 548 are exact. A separate 25-s candidate probe on all 12 remaining interval-valued records did not sharpen any endpoint; the primary summaries retain the nominal 10-s protocol throughout.'
)

# S7: Inclusion criteria and unbuilt episodes + Table S4 (admission ledger summary)
si = si.replace(
    r'\subsection{Coverage and interpretation}',
    r'\subsection{Inclusion criteria and unbuilt episodes}'
)
start_s7 = si.index('All 17 absent episodes')
end_s7 = si.index(r'\begin{thebibliography}', start_s7)

# Build Table S4 from qa/admission_ledger.csv
adm_rows = list(csv.DictReader((ALIGNED / 'qa/admission_ledger.csv').open()))
adm_by_ds = {}
for r in adm_rows:
    ds = r['dataset']
    adm_by_ds.setdefault(ds, {'planned': 0, 'built': 0, 'hash_ok': 0, 'core': 0, 'dwell': 0})
    adm_by_ds[ds]['planned'] += 1
    st = r['rebuilt_status']
    if st == 'built':
        adm_by_ds[ds]['built'] += 1
        if r['dynamics_hash_matches'].lower() in ('true', '1', 'yes'):
            adm_by_ds[ds]['hash_ok'] += 1
    elif 'core_growth' in st:
        adm_by_ds[ds]['core'] += 1
    else:
        adm_by_ds[ds]['dwell'] += 1

s4_lines = []
tot_p = tot_b = tot_h = tot_c = tot_d = 0
for ds in ['contact-high-school', 'contact-primary-school', 'congress-bills', 'NDC-classes']:
    d = adm_by_ds[ds]
    tot_p += d['planned']; tot_b += d['built']; tot_h += d['hash_ok']; tot_c += d['core']; tot_d += d['dwell']
    s4_lines.append(f"\\texttt{{{ds}}} & {d['planned']} & {d['built']} & {d['hash_ok']}/{d['built']} & {d['core']} & {d['dwell']} \\\\")
s4_lines.append(r'\midrule')
s4_lines.append(f"Total (four sources) & {tot_p} & {tot_b} & {tot_h}/{tot_b} & {tot_c} & {tot_d} \\\\")

table_s4 = (
    r'\begin{center}' + '\n'
    r'\captionof{table}{Deterministic pre-ranking admission audit for the four assigned-direction sources with unbuilt episodes. All 31 admitted models reproduce the archived dynamics SHA-256 hash; all 17 omissions fail deterministic construction checks prior to driver selection or rank evaluation.}' + '\n'
    r'\label{tab:si_admission}' + '\n'
    r'\small\begin{tabular}{lccccc}' + '\n'
    r'\toprule' + '\n'
    r'Source dataset & Planned & Admitted & Hash match & Core-growth fail & Dwell-bin fail \\' + '\n'
    r'\midrule' + '\n'
    + '\n'.join(s4_lines) + '\n'
    r'\bottomrule' + '\n'
    r'\end{tabular}' + '\n'
    r'\end{center}'
)

# Build Table S5 directly from dong/dong_timing_summary.csv (30 rows, zero transcription error!)
dong_rows = list(csv.DictReader((ALIGNED / 'dong/dong_timing_summary.csv').open()))
method_disp = {
    'proposed': 'Proposed',
    'dong_snapshot_extension': 'Dong, all windows',
    'dong_origin': 'Dong, averaged',
}
# Order: proposed, dong_snapshot_extension, dong_origin
order_m = ['proposed', 'dong_snapshot_extension', 'dong_origin']
dong_rows.sort(key=lambda r: (order_m.index(r['method']), int(r['n']), int(r['b'])))

s5_lines = []
prev_m = None
for r in dong_rows:
    m = r['method']
    if prev_m is not None and m != prev_m:
        s5_lines.append(r'\midrule')
    lbl = method_disp[m] if m != prev_m else ''
    prev_m = m
    vfull = int(r['verified_full'])
    vnon = int(r['verified_nonfull'])
    ropen = int(r['rank_unresolved'])
    resun = int(r['resource_unresolved'])
    replayed = vfull + vnon + ropen
    rmean = float(r['restricted_mean_lower_s'])
    s5_lines.append(
        f"{lbl} & {r['n']} & {r['b']} & {vfull} & {vnon} & {ropen} & {resun} & {replayed}/5 & {rmean:.2f} \\\\"
    )

table_s5 = (
    r'\begin{center}' + '\n'
    r'\captionof{table}{Complete 30-cell breakdown of the common-terminal benchmark (5 frozen four-window systems per $(n,b)$ cell; 150 total tasks). Replayed counts equal Full + Nonfull + Rank open (124 total). Capped time averages end-to-end wall time on the shared host (six concurrent single-threaded workers), assigning 30.00~s to any task without a full-dimension certificate.}' + '\n'
    r'\label{tab:si_dong}' + '\n'
    r'\small\begin{tabular}{lrrrrrrrr}' + '\n'
    r'\toprule' + '\n'
    r'Method & $n$ & $b$ & Full & Nonfull & Rank open & Res.\ unres. & Replayed & Capped (s) \\' + '\n'
    r'\midrule' + '\n'
    + '\n'.join(s5_lines) + '\n'
    r'\bottomrule' + '\n'
    r'\end{tabular}' + '\n'
    r'\end{center}'
)

s7_s8_replacement = (
    r"""Before ranking, the generator partitions the source stream into fixed blocks and attempts 48 reproducibly seeded growths of an interaction-connected induced core at the planned target size, requiring at least four retained complete interactions and positive physical-time dwell lengths across all windows. We verified all four public source archives matching the original input fingerprints, regenerated all 48 planned blocks across these four sources, and reproduced the exact dynamical hashes of all 31 admitted episodes (Table~\ref{tab:si_admission}). Of the 17 unbuilt episodes, 13 failed connected-core growth (ten high-school contacts, two primary-school contacts, one Congress bills) and four failed positive-dwell construction due to tied timestamps or empty bins (two Congress bills, two NDC classes). All 17 exclusions occur deterministically before any driver set is selected or rank evaluated.

""" + table_s4 + r"""

The 139 common episodes form the built analysis cohort. Assigning each of the 17 missing contrasts the full theoretical interval $[-100,100]$ percentage points yields a conservative full-roster interval of $[-6.94,20.40]$ points across all 156 planned episodes. Excluding the 12 SoCal-derived proxy episodes leaves 60 direction-supplied episodes with a certified mean gain of $[377/60, 1207/180]\approx[6.28, 6.71]$ percentage points. We treat the SoCal record solely as a derived interaction proxy because the original node-to-physical-bus crosswalk is unavailable. Witvliet snapshots derive from distinct developmental specimens, and the four DFA conditions share one metabolic source.

\clearpage
\section{Common-terminal benchmark}
\label{sec:si_dong}
The benchmark fixes 25 numerical four-window switching systems, five at each size $n\in\{6,10,20,30,50\}$, evaluated at matched budgets $b\in\{\lceil n/2\rceil,\lceil 2n/3\rceil\}$ (150 registered tasks total). The two baseline adaptations apply the hypergraph controllability criterion of Dong et al.\ to the time-averaged drift or as a per-window extension, whereas the proposed selector acts directly on the ordered schedule. A common endpoint verifier scores and independently replays every selected driver set on the original ordered system from rest at the prescribed horizon.

We regenerated all 25 systems from the registered seed and verified every model hash against the archived 150-task plan. The rerun executed with one numerical-library thread per cold worker and six concurrent workers on a shared Linux host under a common 30-s deadline covering selection, rank scoring, and proof replay. The restricted wall-time statistic assigns 30~s to any task without a full-dimension certificate and describes shared-host end-to-end performance rather than an isolated complexity bound. All 124 attained rank records were independently replayed: 111 certify full terminal dimension $n$ (48 proposed, 39 all-windows, 24 averaged), eight certify a strict upper bound below $n$, five remain open with valid rank intervals, and 26 tasks hit the resource cap without a replayable rank record (Table~\ref{tab:si_dong}). Consequently, the conditional dimension bounds in main-text Fig.~\ref{M-fig:dong_bench}B carry per-size denominators $(10,10,10,10,10)$ for the proposed selector, $(10,10,10,8,8)$ for the all-windows baseline, and $(10,10,4,2,2)$ for the averaged baseline, whereas panels~A and~C always use all 10 tasks per size.

""" + table_s5 + '\n\n'
)

si = si[:start_s7] + s7_s8_replacement + si[end_s7:]
si = si.replace(
    r'\end{thebibliography}',
    r'\bibitem{dfa_si} S.~Chandrasekaran et al., Comprehensive mapping of pluripotent stem cell metabolism using dynamic genome-scale network modeling. \emph{Cell Rep.} \textbf{21}, 2965--2977 (2017).' + '\n' + r'\end{thebibliography}'
)

# Sanity assertions
assert len(re.findall(r'\\begin\{figure\*\}', main)) == 4, 'Expected exactly 4 main figures'
assert '1.25-s' not in si
assert 'ref{fig:families}' not in main
assert 'ref{fig:order}' not in main
assert 'ref{fig:switching-snapshots}' not in main
assert 'thac_forward' not in main
assert 'dong_origin' not in main

(BUILD / 'manuscript_pnas_main.tex').write_text(main)
(BUILD / 'manuscript_pnas_si.tex').write_text(si)
print('Wrote finalized manuscript_pnas_main.tex and manuscript_pnas_si.tex to', BUILD)
