"""Self-contained exact integer left-nullspace solver for Fig. 4C linear_windows (point scope).

Computes:
  1. Exact minimum driver counts for forward and reverse switching linear acyclic networks
     using exact rational transported subspace blocks + exact integer left-nullspace quotient cuts.
  2. Exact optimal driver roles (mandatory / necessary / optional / impossible) for every node
     on equal-minimum pairs via forced-include / forced-exclude queries, independently replaying
     every infeasibility cut set via e16.activation_minimum._hitting_excludes().

Usage (from Switching_Hypergraph_Simulation_v43_PNAS root):
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python3 -m paper_suite.fig4c_linear_exact_roles --output out_fig4c_linear --workers 4
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

from e16.activation_minimum import _bits, _hitting_excludes, _packing_bound
from e16.algebra import mandatory
from e16.design import reorder
from e16.exact_endpoint import snapshot_order
from e16.model import Budget, ResourceLimit, dynamic_hash, with_drivers
from e16.switching_linear import certify as switching_linear_certify
from paper_suite.revision_design import synthetic_cases


def _window_matrix(snap, n: int) -> list[dict[int, Fraction]]:
    """Return sparse column-wise adjacency matrix A[col][row] = gain for single-tail snapshot."""
    cols: list[dict[int, Fraction]] = [{} for _ in range(n)]
    for e in snap:
        if len(e["tail"]) != 1:
            raise ValueError("fig4c_linear_exact_roles requires single-tail linear snapshots")
        t = e["tail"][0]
        g = Fraction(e["gain"])
        col = cols[t]
        for h in e["head"]:
            col[h] = col.get(h, Fraction(0)) + g
    return cols


def _mat_vec(cols: list[dict[int, Fraction]], vec: dict[int, Fraction]) -> dict[int, Fraction]:
    out: dict[int, Fraction] = {}
    for j, xj in vec.items():
        if not xj:
            continue
        for i, aij in cols[j].items():
            val = out.get(i, Fraction(0)) + aij * xj
            if val:
                out[i] = val
            elif i in out:
                del out[i]
    return out


def _exp_mat_vec_acyclic(cols: list[dict[int, Fraction]], dt: Fraction, vec: dict[int, Fraction], n: int, budget: Budget) -> dict[int, Fraction]:
    """Exact exp(dt * A) @ vec for nilpotent (acyclic) matrix A."""
    res = dict(vec)
    term = dict(vec)
    for k in range(1, n + 1):
        budget.tick()
        nxt = _mat_vec(cols, term)
        if not nxt:
            break
        scale = dt / k
        term = {i: v * scale for i, v in nxt.items() if v}
        for i, v in term.items():
            nv = res.get(i, Fraction(0)) + v
            if nv:
                res[i] = nv
            elif i in res:
                del res[i]
    return res


def transported_int_blocks(case, budget: Budget) -> list[list[dict[int, int]]]:
    """Compute exact integer-scaled terminal reachable column blocks R_v for every single node v."""
    n = case["n"]
    snaps = case["snapshots"]
    durs = [Fraction(t) for t in case["durations"]]
    L = len(snaps)
    # Verify every snapshot is acyclic (nilpotent A_k)
    for s in snaps:
        snapshot_order(s, n)
    mats = [_window_matrix(s, n) for s in snaps]

    # For each window k and each node v, compute Krylov basis {A_k^r e_v} transported through windows k+1..L-1
    blocks_frac: list[list[dict[int, Fraction]]] = [[] for _ in range(n)]
    for k in range(L):
        Ak = mats[k]
        for v in range(n):
            budget.tick()
            vec: dict[int, Fraction] = {v: Fraction(1)}
            while vec:
                # Transport vec through remaining windows k+1..L-1 via exact exp(dt_j * A_j)
                cur = dict(vec)
                for j in range(k + 1, L):
                    cur = _exp_mat_vec_acyclic(mats[j], durs[j], cur, n, budget)
                if cur:
                    blocks_frac[v].append(cur)
                vec = _mat_vec(Ak, vec)

    # Convert each column to primitive integer sparse dict
    int_blocks: list[list[dict[int, int]]] = []
    for cols in blocks_frac:
        ib = []
        for col in cols:
            if not col:
                continue
            denom = 1
            for f in col.values():
                denom = math.lcm(denom, f.denominator)
            iv = {i: int(f * denom) for i, f in col.items() if f}
            g = 0
            for val in iv.values():
                g = math.gcd(g, abs(val))
            if g > 1:
                iv = {i: val // g for i, val in iv.items()}
            if iv:
                ib.append(iv)
        int_blocks.append(ib)
    return int_blocks


class FastFractionSpace:
    """Exact sparse rational column space over Python Fraction with integer left-nullspace extraction."""

    def __init__(self, n: int, budget: Budget):
        self.n = n
        self.budget = budget
        self.pivots: dict[int, dict[int, Fraction]] = {}

    @property
    def rank(self) -> int:
        return len(self.pivots)

    def copy(self) -> "FastFractionSpace":
        sp = FastFractionSpace(self.n, self.budget)
        sp.pivots = {p: dict(col) for p, col in self.pivots.items()}
        return sp

    def add_int_columns(self, cols: list[dict[int, int]]) -> None:
        for raw in cols:
            if self.rank == self.n:
                return
            self.budget.tick()
            v = {i: Fraction(val) for i, val in raw.items() if val}
            while v:
                p = min(v)
                if p not in self.pivots:
                    inv = Fraction(1, v[p])
                    self.pivots[p] = {i: val * inv for i, val in v.items()}
                    break
                factor = v[p]
                piv_col = self.pivots[p]
                for i, pv in piv_col.items():
                    nv = v.get(i, Fraction(0)) - factor * pv
                    if nv:
                        v[i] = nv
                    elif i in v:
                        del v[i]

    def left_nullspace_int(self) -> list[dict[int, int]]:
        """Return primitive integer basis vectors of the exact left nullspace of current span."""
        pivs = sorted(self.pivots)
        piv_set = set(pivs)
        # Back-substitute into reduced column echelon form
        rcef = {p: dict(self.pivots[p]) for p in pivs}
        for p in reversed(pivs):
            col_p = rcef[p]
            for q in pivs:
                if q >= p:
                    break
                if p in rcef[q]:
                    fac = rcef[q][p]
                    for i, pv in col_p.items():
                        nv = rcef[q].get(i, Fraction(0)) - fac * pv
                        if nv:
                            rcef[q][i] = nv
                        elif i in rcef[q]:
                            del rcef[q][i]
        duals: list[dict[int, int]] = []
        for i in range(self.n):
            if i in piv_set:
                continue
            self.budget.tick()
            w_frac: dict[int, Fraction] = {i: Fraction(1)}
            for p in pivs:
                val = rcef[p].get(i)
                if val:
                    w_frac[p] = -val
            denom = 1
            for f in w_frac.values():
                denom = math.lcm(denom, f.denominator)
            w_int = {j: int(f * denom) for j, f in w_frac.items()}
            g = 0
            for val in w_int.values():
                g = math.gcd(g, abs(val))
            if g > 1:
                w_int = {j: val // g for j, val in w_int.items()}
            duals.append(w_int)
        return duals


def dual_quotient_cuts(int_blocks: list[list[dict[int, int]]], chosen_mask: int, space: FastFractionSpace, budget: Budget) -> list[int]:
    duals = space.left_nullspace_int()
    n = len(int_blocks)
    free_nodes = [v for v in range(n) if not (chosen_mask & (1 << v))]
    cuts: list[int] = []
    seen: set[int] = set()
    for w_int in duals:
        budget.tick()
        mask = 0
        w_items = tuple(w_int.items())
        for v in free_nodes:
            for col in int_blocks[v]:
                dot = 0
                if len(w_items) <= len(col):
                    for idx, wv in w_items:
                        cv = col.get(idx)
                        if cv:
                            dot += wv * cv
                else:
                    for idx, cv in col.items():
                        wv = w_int.get(idx)
                        if wv:
                            dot += wv * cv
                if dot != 0:
                    mask |= 1 << v
                    break
        if mask == 0:
            raise AssertionError("union of all driver spaces must have full rank")
        if mask not in seen:
            seen.add(mask)
            cuts.append(mask)
    return cuts


def compact_cuts(cuts: list[int]) -> tuple[int, ...]:
    out: list[int] = []
    for m in sorted(set(cuts), key=lambda x: (x.bit_count(), x)):
        if not any((o & m) == o for o in out):
            out.append(m)
    return tuple(out)


def hitting_candidate(required: int, cuts: tuple[int, ...], quota: int, budget: Budget) -> int | None:
    rem = compact_cuts([c for c in cuts if not (c & required)])
    stack = [(required, rem, quota - required.bit_count())]
    seen = set()
    while stack:
        budget.tick()
        drivers, missing, left = stack.pop()
        if not missing:
            return drivers
        if left <= 0 or (missing, left) in seen or _packing_bound(missing, budget) > left:
            continue
        if len(seen) >= 100_000:
            seen.clear()
        seen.add((missing, left))
        for bit in sorted(_bits(missing[0]), key=lambda b: (sum(bool(m & b) for m in missing), -b)):
            budget.tick(len(missing))
            stack.append((drivers | bit, tuple(m for m in missing if not (m & bit)), left - 1))
    return None


def solve_linear_exact(case, int_blocks: list[list[dict[int, int]]], seconds: float = 20.0) -> dict:
    budget = Budget(seconds=seconds)
    n = case["n"]
    must = sorted(mandatory(case))
    req = sum(1 << v for v in must)
    lo = len(must)
    # Greedy full-rank upper bound
    sub = FastFractionSpace(n, budget)
    for v in must:
        sub.add_int_columns(int_blocks[v])
    greedy = list(must)
    while sub.rank < n:
        best_v, best_sp = None, sub
        for v in range(n):
            if v in greedy:
                continue
            ch = sub.copy()
            ch.add_int_columns(int_blocks[v])
            if ch.rank > best_sp.rank:
                best_v, best_sp = v, ch
                if best_sp.rank == n:
                    break
        if best_v is None:
            raise AssertionError("full-rank greedy extension must exist")
        sub = best_sp
        greedy.append(best_v)
    best = sorted(greedy)
    cuts: list[int] = []
    cut_set: set[int] = set()
    try:
        while lo < len(best):
            cand = hitting_candidate(req, compact_cuts(cuts), lo, budget)
            if cand is None:
                # Independent exact infeasibility replay
                if not _hitting_excludes(req, list(compact_cuts(cuts)), lo, budget):
                    raise AssertionError("infeasibility replay mismatch")
                lo += 1
                continue
            sp = FastFractionSpace(n, budget)
            for v in range(n):
                if cand & (1 << v):
                    sp.add_int_columns(int_blocks[v])
            if sp.rank == n:
                best = [v for v in range(n) if cand & (1 << v)]
                break
            for nc in dual_quotient_cuts(int_blocks, cand, sp, budget):
                if nc not in cut_set:
                    cut_set.add(nc)
                    cuts.append(nc)
    except ResourceLimit:
        pass
    # Independent v43 switching_linear.certify replay on best witness
    cert = switching_linear_certify(with_drivers(case, best), Budget(seconds=30))
    if cert["rank_lower"] != n:
        raise AssertionError("v43 switching_linear.certify replay failed on best witness")
    return {"lower": lo, "upper": len(best), "best": best, "cuts": list(compact_cuts(cuts))}


def exact_roles_linear(case, opt_m: int, cuts_init: list[int], int_blocks: list[list[dict[int, int]]], seconds: float = 60.0) -> tuple[dict[int, str], int]:
    n = case["n"]
    must = set(mandatory(case))
    must_mask = sum(1 << v for v in must)
    full = (1 << n) - 1
    cuts = list(cuts_init)
    cut_set = set(cuts)
    b = Budget(seconds=seconds)

    def feasible(req_mask: int, forbid_mask: int) -> bool:
        allowed = full ^ forbid_mask
        while True:
            rem: list[int] = []
            for c in cuts:
                if c & req_mask:
                    continue
                cm = c & allowed
                if cm == 0:
                    return False
                rem.append(cm)
            comp = compact_cuts(rem)
            cand = hitting_candidate(req_mask, comp, opt_m, b)
            if cand is None:
                if not _hitting_excludes(req_mask, list(comp), opt_m, b):
                    raise AssertionError("constrained role infeasibility replay mismatch")
                return False
            sp = FastFractionSpace(n, b)
            for v in range(n):
                if cand & (1 << v):
                    sp.add_int_columns(int_blocks[v])
            if sp.rank == n:
                return True
            for nc in dual_quotient_cuts(int_blocks, cand, sp, b):
                if nc not in cut_set:
                    cut_set.add(nc)
                    cuts.append(nc)

    roles: dict[int, str] = {}
    unresolved = 0
    for v in range(n):
        if v in must:
            roles[v] = "mandatory"
            continue
        try:
            inc = feasible(must_mask | (1 << v), 0)
            exc = feasible(must_mask, 1 << v)
            if inc and not exc:
                roles[v] = "necessary"
            elif not inc and exc:
                roles[v] = "impossible"
            elif inc and exc:
                roles[v] = "optional"
            else:
                raise AssertionError("contradictory constrained role result")
        except ResourceLimit:
            roles[v] = "unresolved"
            unresolved += 1
    return roles, unresolved


def _run_pair(task):
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    key, cf, solve_sec, role_sec = task
    n = cf["n"]
    cr = reorder(cf, list(reversed(range(len(cf["snapshots"])))))
    t0 = time.monotonic()
    ib_f = transported_int_blocks(cf, Budget(seconds=30))
    ib_r = transported_int_blocks(cr, Budget(seconds=30))
    rf = solve_linear_exact(cf, ib_f, seconds=solve_sec)
    rr = solve_linear_exact(cr, ib_r, seconds=solve_sec)
    closed = (rf["lower"] == rf["upper"]) and (rr["lower"] == rr["upper"])
    eq_m = closed and (rf["lower"] == rr["lower"])
    row = {
        "key": key,
        "n": n,
        "fwd_hash": dynamic_hash(cf)[:12],
        "rev_hash": dynamic_hash(cr)[:12],
        "fwd_lo": rf["lower"],
        "fwd_hi": rf["upper"],
        "rev_lo": rr["lower"],
        "rev_hi": rr["upper"],
        "closed": closed,
        "eq_m": eq_m,
        "nodes_tested": 0,
        "nodes_unresolved": 0,
        "nodes_flipped": 0,
        "flip_types": {},
        "role_counts_fwd": {},
        "role_counts_rev": {},
    }
    if eq_m:
        m = rf["lower"]
        roles_f, _ = exact_roles_linear(cf, m, rf["cuts"], ib_f, seconds=role_sec)
        roles_r, _ = exact_roles_linear(cr, m, rr["cuts"], ib_r, seconds=role_sec)
        for v in range(n):
            a, b_role = roles_f[v], roles_r[v]
            row["role_counts_fwd"][a] = row["role_counts_fwd"].get(a, 0) + 1
            row["role_counts_rev"][b_role] = row["role_counts_rev"].get(b_role, 0) + 1
            if a == "mandatory" and b_role == "mandatory":
                continue
            row["nodes_tested"] += 1
            if a == "unresolved" or b_role == "unresolved":
                row["nodes_unresolved"] += 1
            elif a != b_role:
                row["nodes_flipped"] += 1
                ft = f"{a}->{b_role}"
                row["flip_types"][ft] = row["flip_types"].get(ft, 0) + 1
    row["elapsed_sec"] = round(time.monotonic() - t0, 2)
    return row


def main():
    ap = argparse.ArgumentParser(description="Exact 50/50 Fig. 4C linear_windows solver and role-flip verifier.")
    ap.add_argument("--config", default="configs/v37_terminal_cuts_safe.json")
    ap.add_argument("--output", required=True)
    ap.add_argument("--sizes", default="6,8,20,30,50")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--solve-seconds", type=float, default=20.0)
    ap.add_argument("--role-seconds", type=float, default=90.0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    sizes = tuple(int(x) for x in args.sizes.split(","))
    recs = list(synthetic_cases(cfg, "confirmation", sizes, args.repeats, profiles=("linear_windows",)))
    tasks = [(r["key"], r["case"], args.solve_seconds, args.role_seconds) for r in recs]

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_pair, t) for t in tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())
    rows.sort(key=lambda r: (r["n"], r["key"]))

    # Write per-pair CSV + full JSON
    csv_fields = ["key", "n", "fwd_hash", "rev_hash", "fwd_lo", "fwd_hi", "rev_lo", "rev_hi",
                  "closed", "eq_m", "nodes_tested", "nodes_unresolved", "nodes_flipped", "flip_types", "elapsed_sec"]
    with (out_dir / "fig4c_linear_exact_roles.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(r[k]) if isinstance(r[k], dict) else r[k] for k in csv_fields})
    (out_dir / "fig4c_linear_exact_roles.json").write_text(json.dumps(rows, indent=2))

    # Print summary by size
    for n in sizes:
        sub = [r for r in rows if r["n"] == n]
        cl = sum(r["closed"] for r in sub)
        eq = sum(r["eq_m"] for r in sub)
        pf = sum(r["nodes_flipped"] > 0 for r in sub)
        nt = sum(r["nodes_tested"] for r in sub)
        nu = sum(r["nodes_unresolved"] for r in sub)
        nf = sum(r["nodes_flipped"] for r in sub)
        print(f"n={n:2d} | closed={cl}/{len(sub)} eq_m={eq}/{len(sub)} | pairs_flip={pf} | nodes_flip={nf}/{nt} (unres={nu})")
    print(f"Completed {len(rows)} linear_windows pairs in {time.monotonic() - t_start:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
