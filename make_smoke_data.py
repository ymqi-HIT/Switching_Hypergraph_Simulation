#!/usr/bin/env python3
"""Make synthetic Benson-format fixtures solely for E6 I/O regression."""
import argparse
from pathlib import Path
from e16.data import DATASETS
p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();root=Path(a.out)
if root.exists() and any(root.iterdir()):raise SystemExit('fixture output must be empty')
for name in DATASETS:
    d=root/name;d.mkdir(parents=True,exist_ok=True);events=[]
    for t in range(16):
        for v in range(9):events.append((t,[v,(v+1)%9,(v+2)%9]))
    (d/'nverts.txt').write_text(''.join('3\n' for _ in events));(d/'times.txt').write_text(''.join(str(t)+'\n' for t,_ in events));(d/'simplices.txt').write_text(''.join(str(v)+'\n' for _,vs in events for v in vs))
(root/'SYNTHETIC_FIXTURE_ONLY.txt').write_text('Not real empirical data. Use only with v31_smoke.json.\n')
