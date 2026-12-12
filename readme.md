# Structural Accessibility and Driver Node Selection in Switching Polynomial Hypergraphs

Complete reproduction, independent verification, figure generation, and manuscript assembly repository for the four-figure PNAS submission.

## Paths Used on the Current Server

- **Project root**: `/home/qiyimeng/workspace/Switching_Hypergraph_Simulation_v43_PNAS`
- **External empirical dataset directory**: `/home/qiyimeng/workspace/Switching_Hypergraph_V17/dataset`

```bash
export PROJECT_ROOT=/home/qiyimeng/workspace/Switching_Hypergraph_Simulation_v43_PNAS
export DATA_ROOT=/home/qiyimeng/workspace/Switching_Hypergraph_V17/dataset
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$PROJECT_ROOT"
```

---

## Repository Layout

| Directory / File | Role |
| :--- | :--- |
| `e16/`, `configs/`, `paper_suite/` | Core polynomial hypergraph dynamics, activation/incidence bounds, dynamical cuts, Dong benchmark, and empirical episode builders (`e16/data.py` preserves recorded negative-flux DFA orientations without double-flipping). |
| `synthetic/` | Certified paired synthetic ensembles: `reproduction/` (960 primary pairs, $n \le 100$, seed `2026113001`) and `validation/` (1,152 replication pairs, $n \le 120$, seed `2026121207`, plus 120-node post hoc extension). |
| `dfa/`, `sensitivity.py`, `sensitivity_certificates.json` | 12-metabolite buffered and 7-metabolite nonoxidative pentose-phosphate DFA flagship models, 24 sensitivity arms, 16 exact optima, and 32 fixed-set transfer certificates. |
| `updated_topk/` | Complete 10-s aligned 139-episode / 1,946-record ranking archive (`cases/`, `rank_records/`, row-level CSV, coverage, strategy/paired summaries, and checksum manifest). |
| `dong/`, `dong_archived/` | 25 frozen four-window systems, 150 registered common-terminal benchmark tasks, and 124 independently replayable rank records. |
| `admission/` | Deterministic 48-block pre-ranking admission audit for the four assigned-direction sources (`contact-high-school`, `contact-primary-school`, `congress-bills`, `NDC-classes`). |
| `qa/`, `run_aligned.py` | Independent verification, exact-rational reaggregation, 1,946-record replayer, 25-s open-interval probe, admission auditor, and Dong benchmark auditor. |
| `figures_src/` | Final vector artwork sources for all four main figures (`fig1_pnas_merged.tex`, `plot_dong_final.py`, `plot_pnas_fig3_discovery.py`, `plot.py`), SI Fig. S1 (`plot_figS1.py`), and `assemble_final_pnas.py`. |
| `manuscript/` | Final compiled PNAS main text (`manuscript_pnas_main.{tex,pdf}`), Supporting Information (`manuscript_pnas_si.{tex,pdf}`), and `figures/*.pdf`. |
| `tests/` | Unit and contract tests for core dynamics, datasets, and closure checks. |

---

## 1. Environment Setup & Unit Tests

```bash
cd "$PROJECT_ROOT"
pip install -r requirements.txt
pytest tests/
```

> Note: Ensure `tests/test_v42_directed_datasets.py` asserts that negative-flux DFA rows preserve their recorded `tail_nodes` and `head_nodes` (matching the fixed `e16/data.py`).

---

## 2. Independent Verification & Replay (Zero Re-solving Required)

Run all five independent audits from `$PROJECT_ROOT` to verify every numerical claim in the main text and SI Appendix:

```bash
cd "$PROJECT_ROOT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# (1) 139-episode / 1,946-record archive completeness & worst-case bounds
python3 qa/audit_topk.py --archive updated_topk

# (2) Exact rational reaggregation (7 strategies, 120 paired contrasts, 60 non-SoCal native cases)
python3 qa/reaggregate.py updated_topk --output /tmp/local_agg

# (3) Full independent replay of all 1,946 point-scope rank certificates
python3 qa/replay_rank_cases.py updated_topk . --workers 6 --output /tmp/local_replay_1946.csv

# (4) 24-arm DFA sensitivity & 32 fixed-set transfer replay
# Uses either dfa/data/DFA_hyperedges(1).csv or $DATA_ROOT/DFA_hyperedges.csv (byte-identical)
PYTHONPATH=dfa python3 sensitivity.py "$DATA_ROOT/DFA_hyperedges.csv" --replay

# (5) Common-terminal Dong benchmark replay (124/150 replayable rank records)
PYTHONPATH=. python3 qa/audit_dong.py dong dong_archived /tmp/local_dong_replay.csv
```

### Optional: Regenerate Pre-Ranking Admission Audit from `$DATA_ROOT`

Reconstructs all 48 planned blocks across the four assigned-direction sources, verifies all 31 admitted dynamics hashes, and reproduces the 17 deterministic pre-ranking omissions (13 connected-core growth failures + 4 positive-dwell failures):

```bash
cd "$PROJECT_ROOT"
PYTHONPATH=. python3 -m paper_suite.empirical_episode \
  --project . \
  --config configs/v37_formal.json \
  --data-root "$DATA_ROOT" \
  --dest /tmp/admission_rebuilt \
  --datasets contact-high-school contact-primary-school congress-bills NDC-classes \
  --sizes 20 30 50 --windows 4 --seed 20261201

python3 qa/admission_audit.py updated_topk/topk_accessibility_coverage.csv \
  /tmp/admission_rebuilt /tmp/local_admission.csv
```

### Optional: Verify Certified Synthetic Ensembles (Fig. 3 & SI Sec. S5)

```bash
cd "$PROJECT_ROOT/synthetic/reproduction"
python3 verify.py && python3 integer.py

cd "$PROJECT_ROOT/synthetic/validation"
python3 verify.py && python3 integer.py && python3 extended_verify.py
```

---

## 3. Regenerating All Four Main Figures & SI Fig. S1

All vector PDFs are written to `manuscript/figures/` using the unified PNAS palette (`#1B4965`, `#3B7EA1`, `#B23A48`, `#D18228`):

```bash
cd "$PROJECT_ROOT"
mkdir -p manuscript/figures

# Fig. 1 (TikZ borderless merged mechanism figure)
pdflatex -interaction=nonstopmode -output-directory=manuscript/figures figures_src/fig1_pnas_merged.tex
pdfcrop manuscript/figures/fig1_pnas_merged.pdf manuscript/figures/fig1_pnas_merged.pdf

# Fig. 2 (Dong common-terminal benchmark with explicit Panel B denominators)
python3 figures_src/plot_dong_final.py

# Fig. 3 (4-panel PNAS discovery figure: 2D phase map + Thm. 3 linear cone + 100% partition)
python3 figures_src/plot_pnas_fig3_discovery.py \
  --rev-root synthetic \
  --out-dir manuscript/figures

# Fig. 4 (12-metabolite buffered DFA transfer + 139-episode 10-s aligned TOP_K ranking)
PYTHONPATH=dfa python3 figures_src/plot.py "$DATA_ROOT/DFA_hyperedges.csv"
cp PNAS_Fig4.pdf manuscript/figures/fig4_dfa.pdf

# SI Fig. S1 (Connected constructions & optimal-set membership)
python3 figures_src/plot_figS1.py
```

---

## 4. Compiling Main Manuscript & SI Appendix

```bash
cd "$PROJECT_ROOT/manuscript"
pdflatex -interaction=nonstopmode manuscript_pnas_main.tex
pdflatex -interaction=nonstopmode manuscript_pnas_main.tex
pdflatex -interaction=nonstopmode manuscript_pnas_si.tex
pdflatex -interaction=nonstopmode manuscript_pnas_si.tex
pdflatex -interaction=nonstopmode manuscript_pnas_si.tex
```

Verify zero undefined cross-references:

```bash
grep -E "Undefined|Rerun|Error:|!" manuscript_pnas_main.log manuscript_pnas_si.log || echo "ALL CLEAN"
```

---

## 5. Final Release Sealing (`MANIFEST.sha256`)

After all checks pass, remove Python bytecode caches and generate the final SHA-256 manifest:

```bash
cd "$PROJECT_ROOT"
find . -type d -name '__pycache__' -exec rm -rf {} +
find . -type f ! -name 'MANIFEST.sha256' | sort | xargs sha256sum > MANIFEST.sha256
sha256sum -c MANIFEST.sha256 | grep -v ': OK$' || echo "ALL CHECKSUMS OK"
```
