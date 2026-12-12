#!/usr/bin/env python3
"""Exact Temporal Higher-Order Accessibility Metrics (THAC, TOAP, Co-tail Synergy).

Read-only post-processing engine built on V37's exact rational algebra primitives:
  - THAC = C_self + C_unlock (duration-weighted prefix structural span marginal gain)
  - TOAP = Z_v (original minus mean over window permutations; exhaustive for L<=4)
  - Co-tail Conditional Synergy (Psi_v^{co+}, Psi_v^{co-}): second-order discrete
    difference conditioned on partners u sharing at least one multi-tail hyperedge
    with v. Nodes with zero co-tail optional partners (or synergy_draws=0) emit
    empty string (NaN/missing) rather than 0, distinguishing undefined from zero.

Exact-arithmetic performance optimizations (zero approximation, bit-exact over Q):
  1. Native Python `fractions.Fraction` exact sparse column-space elimination
     (mathematically identical to SymPy RationalColumnSpace over Q, without SymPy
     object overhead).
  2. Exact reuse of `original` and `reverse` PrefixSpanMetric objects when they
     appear inside the window permutation list.
  3. Larger per-metric prefix cache (`maxsize=4096`) to avoid cache thrashing on
     large networks (n=50..100).
  4. Deterministic multi-process group execution (`--workers`), gathering results
     in exact original `selected` order for byte-identical CSV output.

Does NOT modify V37 frozen source, configs, plans, or verified evidence.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import itertools
import json
import math
import random
import sys
import time
from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


def _ensure_project_path(project: Path) -> None:
    p = str(project.resolve())
    if p not in sys.path:
        sys.path.insert(0, p)


class ExactIntColumnSpace:
    """Exact fraction-free sparse Gaussian elimination over Q using arbitrary-precision Python ints.

    Each column is cleared of denominators once during preparation (multiplying by the LCM
    of its denominators). Eliminating pivot p with nonzero integer pivot value `a = piv[p]`
    via `v <- a * v - b * piv` (reduced by gcd when needed) is an exact invertible scaling
    over Q and therefore preserves the exact column span and rank with zero approximation.
    """

    __slots__ = ("n", "budget", "basis", "unit_mask")

    def __init__(
        self,
        n: int,
        budget: Any,
        basis: Optional[Dict[int, Dict[int, int]]] = None,
        unit_mask: Optional[Set[int]] = None,
    ) -> None:
        self.n = n
        self.budget = budget
        self.basis: Dict[int, Dict[int, int]] = {} if basis is None else dict(basis)
        self.unit_mask: Set[int] = set() if unit_mask is None else set(unit_mask)

    @property
    def rank(self) -> int:
        return len(self.basis) + len(self.unit_mask)

    def copy(self) -> "ExactIntColumnSpace":
        return ExactIntColumnSpace(self.n, self.budget, self.basis, self.unit_mask)

    def add_unit(self, idx: int) -> bool:
        """Insert standard basis vector e_idx exactly."""
        if self.rank == self.n or idx in self.unit_mask:
            return False
        if idx not in self.basis:
            self.budget.tick()
            self.unit_mask.add(idx)
            return True
        return self.add_column({idx: 1})

    def add_column(self, col: Dict[int, int]) -> bool:
        if self.rank == self.n or not col:
            return False
        self.budget.tick()
        um = self.unit_mask
        # Project out coordinates already spanned by standard unit basis vectors in O(len(col))
        if um:
            v = {i: val for i, val in col.items() if i not in um}
        else:
            v = dict(col)
        basis = self.basis
        while v:
            p = min(v)
            piv_vec = basis.get(p)
            if piv_vec is None:
                # Normalize by positive gcd of entries to keep arbitrary-precision ints small
                g = 0
                for val in v.values():
                    g = math.gcd(g, val)
                    if g == 1:
                        break
                if g > 1:
                    v = {i: val // g for i, val in v.items()}
                basis[p] = v
                return True
            a = piv_vec[p]
            b = v[p]
            if a == 1:
                for i, pv in piv_vec.items():
                    nv = v.get(i, 0) - b * pv
                    if nv:
                        v[i] = nv
                    elif i in v:
                        del v[i]
            else:
                g = math.gcd(a, b)
                a_r = a // g
                b_r = b // g
                # Scale existing entries of v by a_r, then subtract b_r * piv_vec
                if a_r != 1:
                    for i in list(v.keys()):
                        v[i] *= a_r
                for i, pv in piv_vec.items():
                    nv = v.get(i, 0) - b_r * pv
                    if nv:
                        v[i] = nv
                    elif i in v:
                        del v[i]
        return False


def _prepare_exact_int_columns(case: Dict[str, Any], budget: Any) -> List[List[Tuple[Set[int], Dict[int, int]]]]:
    """Group hyperedge incidence columns by (window, tail_set) and clear denominators exactly."""
    out: List[List[Tuple[Set[int], Dict[int, int]]]] = []
    for snap in case["snapshots"]:
        budget.tick(1 + len(snap))
        by_tail: Dict[Tuple[int, ...], Dict[int, Q]] = {}
        for e in snap:
            tail = tuple(e["tail"])
            gain = Q(e["gain"])
            col = by_tail.setdefault(tail, {})
            for h in e["head"]:
                col[h] = col.get(h, Q(0)) + gain
        win_cols: List[Tuple[Set[int], Dict[int, int]]] = []
        for tail, col in by_tail.items():
            nz = {i: q for i, q in col.items() if q}
            if not nz:
                continue
            lcm_d = 1
            for q in nz.values():
                lcm_d = math.lcm(lcm_d, q.denominator)
            int_col = {i: int(q.numerator * (lcm_d // q.denominator)) for i, q in nz.items()}
            g = 0
            for val in int_col.values():
                g = math.gcd(g, val)
                if g == 1:
                    break
            if g > 1:
                int_col = {i: val // g for i, val in int_col.items()}
            win_cols.append((set(tail), int_col))
        out.append(win_cols)
    return out


class PrefixSpanMetric:
    """Exact duration-weighted prefix structural span F_H(D) on a switching hypergraph."""

    def __init__(self, case: Dict[str, Any], budget: Any, cache_size: int = 4096) -> None:
        from e16.algebra import activation

        self.case = case
        self.budget = budget
        self.n = int(case["n"])
        self._activation = activation
        self.prep = _prepare_exact_int_columns(case, budget)
        durs = [Q(d) for d in case["durations"]]
        total_t = sum(durs, Q(0))
        if total_t <= 0:
            raise ValueError("total duration must be positive")
        self.weights = [d / (self.n * total_t) for d in durs]
        self._prefix_cache = lru_cache(maxsize=cache_size)(self._prefix_impl)

    def _prefix_impl(self, drivers: Tuple[int, ...]) -> Tuple[ExactIntColumnSpace, ...]:
        states = self._activation(self.case, drivers, self.budget)
        space = ExactIntColumnSpace(self.n, self.budget)
        for v in drivers:
            space.add_unit(v)
        prefixes: List[ExactIntColumnSpace] = []
        for cols, active in zip(self.prep, states):
            if space.rank < self.n:
                for tail, col in cols:
                    if tail <= active:
                        space.add_column(col)
                        if space.rank == self.n:
                            break
            prefixes.append(space.copy())
        return tuple(prefixes)

    def prefix(self, drivers: Iterable[int]) -> Tuple[ExactIntColumnSpace, ...]:
        return self._prefix_cache(tuple(sorted(set(drivers))))

    def value(self, drivers: Iterable[int]) -> Q:
        return sum(
            (w * spc.rank for w, spc in zip(self.weights, self.prefix(drivers))),
            Q(0),
        )

    def parts(self, drivers: Iterable[int], node: int) -> Tuple[Q, Q, Q]:
        """Return (THAC_total, C_self, C_unlock) for adding `node` to `drivers`."""
        base = tuple(sorted(set(drivers)))
        if node in base:
            return Q(0), Q(0), Q(0)
        old = self.prefix(base)
        new = self.prefix(base + (node,))
        direct = Q(0)
        total = Q(0)
        for w, s_old, s_new in zip(self.weights, old, new):
            inc = s_new.rank - s_old.rank
            if inc == 0:
                continue
            if node not in s_old.basis and node not in s_old.unit_mask:
                self_inc = 1
            else:
                tmp = s_old.copy()
                self_inc = 1 if tmp.add_unit(node) else 0
            if not (0 <= self_inc <= inc):
                raise ValueError(
                    f"non-monotone structural span: self_inc={self_inc}, inc={inc}"
                )
            direct += w * self_inc
            total += w * inc
        return total, direct, total - direct

    def interaction(self, drivers: Iterable[int], u: int, v: int) -> Q:
        """Second-order discrete difference I_H(u, v | D)."""
        dset = set(drivers)
        return (
            self.value(dset | {u, v})
            - self.value(dset | {u})
            - self.value(dset | {v})
            + self.value(dset)
        )


def cotail_neighbors(case: Dict[str, Any]) -> Dict[int, List[int]]:
    """Return sorted co-tail partners sharing at least one multi-tail hyperedge."""
    adj: Dict[int, Set[int]] = {v: set() for v in range(int(case["n"]))}
    for snap in case["snapshots"]:
        for edge in snap:
            tail = edge["tail"]
            if len(tail) >= 2:
                for u in tail:
                    for v in tail:
                        if u != v:
                            adj[int(u)].add(int(v))
    return {v: sorted(nbrs) for v, nbrs in adj.items()}


def select_plan_groups(
    plan: Dict[str, Any],
    *,
    experiments: Set[str],
    families: Optional[Set[str]],
    sizes: Set[int],
    core_kind: str = "interaction",
    primary_only: bool = True,
    per_group_cap: int = 0,
) -> List[Dict[str, Any]]:
    """Filter groups from a frozen V37 plan.json (reads `detail.family` cleanly)."""
    selected: List[Dict[str, Any]] = []
    counts: Dict[Tuple[str, str, int], int] = defaultdict(int)
    for g in plan["groups"]:
        exp = g.get("experiment", "")
        if exp not in experiments:
            continue
        if int(g["n"]) not in sizes:
            continue
        models = g.get("models", {})
        if not {"original", "static", "reverse"}.issubset(models.keys()):
            continue
        det = g.get("detail", {})
        fam = g.get("family") or det.get("family", "")
        if families is not None and fam not in families:
            continue
        if exp == "E6":
            if primary_only and (det.get("orientation") != "primary" or det.get("resolution") != "primary"):
                continue
            if core_kind != "all" and det.get("subnetwork_scope") != core_kind:
                continue
            bucket = det.get("dataset", fam)
        else:
            bucket = fam
        key = (exp, bucket, int(g["n"]))
        if per_group_cap and counts[key] >= per_group_cap:
            continue
        counts[key] += 1
        selected.append(g)
    return selected


def compute_group_metrics(
    cases: Dict[str, Dict[str, Any]],
    meta: Dict[str, Any],
    *,
    extra_fraction: Q,
    draws: int,
    permutations: int,
    synergy_draws: int,
    group_seconds: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute THAC, TOAP, Co-tail Synergy, and Global Synergy for one paired group."""
    from e16.algebra import mandatory
    from e16.design import reorder
    from e16.model import Budget, ResourceLimit, seed_for

    base = meta["base"]
    n = int(meta["n"])
    budget = Budget(seconds=group_seconds)
    ori = cases["original"]
    L = len(ori["snapshots"])
    must = set.union(*(mandatory(c) for c in cases.values()))
    opt = sorted(set(range(n)) - must)
    if len(opt) < (2 if synergy_draws else 1):
        return [], {
            **meta,
            "status": "not_computed",
            "rows": 0,
            "error": "ValueError: too few optional nodes",
            "permutations": 0,
        }

    q_opt = min(
        math.ceil(extra_fraction * len(opt)),
        len(opt) - (2 if synergy_draws else 1),
    )
    total_budget = len(must) + q_opt

    rng_ref = random.Random(seed_for(seed, base, "reference"))
    orders = [rng_ref.sample(opt, len(opt)) for _ in range(draws)]
    refs = {
        v: [tuple(sorted(must | set([u for u in order if u != v][:q_opt]))) for order in orders]
        for v in opt
    }

    co_nbrs = cotail_neighbors(ori)
    co_opt_nbrs = {v: [u for u in co_nbrs[v] if u in opt] for v in opt}
    sy_global: Dict[int, List[Tuple[Tuple[int, ...], int]]] = {}
    sy_cotail: Dict[int, List[Tuple[Tuple[int, ...], int]]] = {}
    for v in opt:
        rng_g = random.Random(seed_for(seed, base, "synergy_global", v))
        sy_global[v] = []
        pool_all = [u for u in opt if u != v]
        for _ in range(synergy_draws):
            u = rng_g.choice(pool_all)
            d_ref = tuple(sorted(must | set(rng_g.sample([x for x in opt if x not in (u, v)], q_opt))))
            sy_global[v].append((d_ref, u))

        rng_c = random.Random(seed_for(seed, base, "synergy_cotail", v))
        sy_cotail[v] = []
        pool_co = co_opt_nbrs[v]
        if pool_co and synergy_draws > 0:
            for _ in range(synergy_draws):
                u = rng_c.choice(pool_co)
                d_ref = tuple(sorted(must | set(rng_c.sample([x for x in opt if x not in (u, v)], q_opt))))
                sy_cotail[v].append((d_ref, u))

    if L > 8:
        raise ValueError(f"window count L={L} exceeds permutation cap 8")
    if permutations == 0 and L > 4:
        raise ValueError(f"exhaustive permutations (permutations=0) only allowed for L<=4; got L={L}")
    all_orders = list(itertools.permutations(range(L)))
    rng_p = random.Random(seed_for(seed, base, "permutations"))
    if permutations == 0 or permutations >= len(all_orders):
        perms = all_orders
        exhaustive = True
    else:
        perms = sorted(rng_p.sample(all_orders, permutations))
        exhaustive = False

    ori_order = tuple(range(L))
    rev_order = tuple(reversed(range(L)))

    try:
        metrics = {m: PrefixSpanMetric(c, budget) for m, c in cases.items()}
        perm_metrics: List[PrefixSpanMetric] = []
        for order in perms:
            if order == ori_order:
                perm_metrics.append(metrics["original"])
            elif order == rev_order:
                perm_metrics.append(metrics["reverse"])
            else:
                perm_metrics.append(PrefixSpanMetric(reorder(ori, list(order)), budget))

        out_rows: List[Dict[str, Any]] = []
        for v in opt:
            mode_vals: Dict[str, Tuple[Q, Q, Q]] = {}
            for m, met in metrics.items():
                pts = [met.parts(d_ref, v) for d_ref in refs[v]]
                mode_vals[m] = (
                    sum((x[0] for x in pts), Q(0)) / draws,
                    sum((x[1] for x in pts), Q(0)) / draws,
                    sum((x[2] for x in pts), Q(0)) / draws,
                )

            p_thac_list, p_self_list, p_unlk_list = [], [], []
            for order, pm in zip(perms, perm_metrics):
                if order == ori_order:
                    mv = mode_vals["original"]
                    p_thac_list.append(mv[0])
                    p_self_list.append(mv[1])
                    p_unlk_list.append(mv[2])
                elif order == rev_order:
                    mv = mode_vals["reverse"]
                    p_thac_list.append(mv[0])
                    p_self_list.append(mv[1])
                    p_unlk_list.append(mv[2])
                else:
                    pts = [pm.parts(d_ref, v) for d_ref in refs[v]]
                    p_thac_list.append(sum((x[0] for x in pts), Q(0)) / draws)
                    p_self_list.append(sum((x[1] for x in pts), Q(0)) / draws)
                    p_unlk_list.append(sum((x[2] for x in pts), Q(0)) / draws)

            p_mean_thac = sum(p_thac_list, Q(0)) / len(perms)
            p_mean_self = sum(p_self_list, Q(0)) / len(perms)
            p_mean_unlk = sum(p_unlk_list, Q(0)) / len(perms)

            # Global synergy (empty string when synergy_draws == 0)
            g_pos: Dict[str, str] = {}
            g_neg: Dict[str, str] = {}
            for m, met in metrics.items():
                if synergy_draws > 0:
                    vals = [met.interaction(d_ref, u, v) for d_ref, u in sy_global[v]]
                    g_pos[m] = str(sum((max(Q(0), x) for x in vals), Q(0)) / synergy_draws)
                    g_neg[m] = str(sum((max(Q(0), -x) for x in vals), Q(0)) / synergy_draws)
                else:
                    g_pos[m] = ""
                    g_neg[m] = ""

            # Co-tail conditional synergy (empty string when node has no co-tail optional partners)
            c_pos_q: Dict[str, Optional[Q]] = {}
            c_neg_q: Dict[str, Optional[Q]] = {}
            n_co = len(co_opt_nbrs[v])
            for m, met in metrics.items():
                if sy_cotail[v]:
                    vals = [met.interaction(d_ref, u, v) for d_ref, u in sy_cotail[v]]
                    c_pos_q[m] = sum((max(Q(0), x) for x in vals), Q(0)) / len(vals)
                    c_neg_q[m] = sum((max(Q(0), -x) for x in vals), Q(0)) / len(vals)
                else:
                    c_pos_q[m] = None
                    c_neg_q[m] = None

            row = {
                **meta,
                "node": v,
                "mandatory_union_count": len(must),
                "optional_count": len(opt),
                "cotail_optional_neighbors": n_co,
                "has_cotail_partner": n_co > 0,
                "reference_budget": total_budget,
                "reference_draws": draws,
                "synergy_draws": synergy_draws,
                "permutation_count": len(perms),
                "permutation_exhaustive": exhaustive,
                "scope": "point_descriptor",
                "original_thac": str(mode_vals["original"][0]),
                "static_thac": str(mode_vals["static"][0]),
                "reverse_thac": str(mode_vals["reverse"][0]),
                "sw_minus_static_thac": str(mode_vals["original"][0] - mode_vals["static"][0]),
                "sw_minus_reverse_thac": str(mode_vals["original"][0] - mode_vals["reverse"][0]),
                "permutation_mean_thac": str(p_mean_thac),
                "toap_thac": str(mode_vals["original"][0] - p_mean_thac),
                "original_self": str(mode_vals["original"][1]),
                "static_self": str(mode_vals["static"][1]),
                "reverse_self": str(mode_vals["reverse"][1]),
                "sw_minus_static_self": str(mode_vals["original"][1] - mode_vals["static"][1]),
                "sw_minus_reverse_self": str(mode_vals["original"][1] - mode_vals["reverse"][1]),
                "permutation_mean_self": str(p_mean_self),
                "toap_self": str(mode_vals["original"][1] - p_mean_self),
                "original_unlock": str(mode_vals["original"][2]),
                "static_unlock": str(mode_vals["static"][2]),
                "reverse_unlock": str(mode_vals["reverse"][2]),
                "sw_minus_static_unlock": str(mode_vals["original"][2] - mode_vals["static"][2]),
                "sw_minus_reverse_unlock": str(mode_vals["original"][2] - mode_vals["reverse"][2]),
                "permutation_mean_unlock": str(p_mean_unlk),
                "toap_unlock": str(mode_vals["original"][2] - p_mean_unlk),
                "original_cotail_synergy_pos": "" if c_pos_q["original"] is None else str(c_pos_q["original"]),
                "static_cotail_synergy_pos": "" if c_pos_q["static"] is None else str(c_pos_q["static"]),
                "reverse_cotail_synergy_pos": "" if c_pos_q["reverse"] is None else str(c_pos_q["reverse"]),
                "sw_minus_static_cotail_synergy_pos": "" if (c_pos_q["original"] is None or c_pos_q["static"] is None) else str(c_pos_q["original"] - c_pos_q["static"]),
                "sw_minus_reverse_cotail_synergy_pos": "" if (c_pos_q["original"] is None or c_pos_q["reverse"] is None) else str(c_pos_q["original"] - c_pos_q["reverse"]),
                "original_cotail_synergy_neg": "" if c_neg_q["original"] is None else str(c_neg_q["original"]),
                "static_cotail_synergy_neg": "" if c_neg_q["static"] is None else str(c_neg_q["static"]),
                "reverse_cotail_synergy_neg": "" if c_neg_q["reverse"] is None else str(c_neg_q["reverse"]),
                "original_global_synergy_pos": g_pos["original"],
                "static_global_synergy_pos": g_pos["static"],
                "reverse_global_synergy_pos": g_pos["reverse"],
                "original_global_synergy_neg": g_neg["original"],
            }
            out_rows.append(row)

        return out_rows, {
            **meta,
            "status": "computed",
            "rows": len(out_rows),
            "error": "",
            "permutations": len(perms),
        }
    except (ResourceLimit, MemoryError, ValueError) as exc:
        return [], {
            **meta,
            "status": "not_computed",
            "rows": 0,
            "error": f"{type(exc).__name__}: {exc}",
            "permutations": 0,
        }


def _worker_group(payload: Tuple[int, str, str, Dict[str, Any], Dict[str, str], str, int, int, int, float, int]) -> Tuple[int, List[Dict[str, Any]], Dict[str, Any]]:
    """Top-level picklable worker for deterministic multi-process group evaluation."""
    idx, project_str, root_str, meta, model_hashes, extra_frac_str, draws, permutations, synergy_draws, group_seconds, seed = payload
    _ensure_project_path(Path(project_str))
    from e16.model import dynamic_hash, read_json

    root = Path(root_str)
    cases: Dict[str, Dict[str, Any]] = {}
    for m, h in model_hashes.items():
        c = read_json(root / "cases" / f"{h}.json")
        if dynamic_hash(c) != h:
            raise ValueError(f"dynamic_hash mismatch for {h}")
        cases[m] = c
    rows, st = compute_group_metrics(
        cases,
        meta,
        extra_fraction=Q(extra_frac_str),
        draws=draws,
        permutations=permutations,
        synergy_draws=synergy_draws,
        group_seconds=group_seconds,
        seed=seed,
    )
    return idx, rows, st


def run_self_test(project: Path) -> None:
    """Verify all mathematical contracts of THAC, TOAP, and Co-tail Synergy."""
    import copy

    _ensure_project_path(project)
    from e16.algebra import screen
    from e16.design import reorder
    from e16.model import Budget, validate
    from e16.story_networks import average

    c = validate(
        dict(
            n=4,
            durations=["1", "1"],
            snapshots=[
                [dict(tail=[0, 1], head=[2], gain="1")],
                [dict(tail=[0, 2], head=[3], gain="1")],
            ],
        )
    )
    r = reorder(c, [1, 0])
    m_ori = PrefixSpanMetric(c, Budget())
    m_rev = PrefixSpanMetric(r, Budget())
    assert m_ori.parts([0], 1) == (Q(5, 8), Q(1, 4), Q(3, 8))
    assert m_rev.parts([0], 1) == (Q(3, 8), Q(1, 4), Q(1, 8))
    assert m_ori.interaction([], 0, 1) > 0
    nbrs = cotail_neighbors(c)
    assert nbrs[0] == [1, 2] and nbrs[1] == [0]

    # Single-block refinement invariance (fixed physical blocks)
    z = copy.deepcopy(c)
    z["snapshots"] = [copy.deepcopy(s) for s in c["snapshots"] for _ in range(2)]
    z["durations"] = ["1/2"] * 4
    assert PrefixSpanMetric(validate(z), Budget()).parts([0], 1) == m_ori.parts([0], 1)

    for x in (c, r, average(c)):
        mx = PrefixSpanMetric(x, Budget())
        for k in range(5):
            for d_set in itertools.combinations(range(4), k):
                assert mx.prefix(d_set)[-1].rank == screen(x, list(d_set))["rho_upper"]

    lin = validate(
        dict(
            n=4,
            durations=["1", "2"],
            snapshots=[
                [dict(tail=[0], head=[1, 2], gain="1"), dict(tail=[1], head=[3], gain="1")],
                [dict(tail=[2], head=[0, 3], gain="1")],
            ],
        )
    )
    assert all(len(v) == 0 for v in cotail_neighbors(lin).values())
    for x in (lin, reorder(lin, [1, 0]), average(lin)):
        mx = PrefixSpanMetric(x, Budget())
        for u, v in itertools.combinations(range(4), 2):
            free = [j for j in range(4) if j not in (u, v)]
            for k in range(len(free) + 1):
                for d_set in itertools.combinations(free, k):
                    assert mx.interaction(d_set, u, v) <= 0

    print(
        "PASS: THAC=Self+Unlock, original/reverse TOAP, co-tail positive synergy, "
        "window refinement invariance, terminal screen equivalence, single-tail submodularity."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, required=True, help="V37 root directory")
    ap.add_argument("--run-dir", type=Path, help="Frozen V37 run dir (formal_discovery or formal_E6_discovery) or episode dir")
    ap.add_argument("--dest", type=Path, help="New empty output directory")
    ap.add_argument("--experiments", nargs="+", default=["E4", "E5", "E6"])
    ap.add_argument("--families", nargs="*", default=None, help="Optional detail.family filter")
    ap.add_argument("--sizes", nargs="+", type=int, default=[20, 30])
    ap.add_argument("--core-kind", choices=["interaction", "active", "episode", "all"], default="interaction")
    ap.add_argument("--primary-only", action="store_true", default=True, help="For E6, restrict to primary orientation & resolution")
    ap.add_argument("--per-group-cap", type=int, default=0, help="Max groups per (experiment, family/dataset, n); 0 means all")
    ap.add_argument("--draws", type=int, default=32)
    ap.add_argument("--permutations", type=int, default=0, help="0 means exhaustive for L<=4")
    ap.add_argument("--extra-fraction", type=Q, default=Q(1, 4))
    ap.add_argument("--synergy-draws", type=int, default=16)
    ap.add_argument("--group-seconds", type=float, default=180.0)
    ap.add_argument("--workers", type=int, default=1, help="Number of parallel worker processes (deterministic order preserved)")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.project)
        return

    if not args.run_dir or not args.dest:
        ap.error("--run-dir and --dest are required unless --self-test is set")

    _ensure_project_path(args.project)
    from e16.model import code_fingerprint, digest, read_json

    root = args.run_dir.resolve()
    dest = args.dest.resolve()
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f"destination must be empty: {dest}")

    plan = read_json(root / "plan.json")
    if (root / "plan.sha256").exists():
        if (root / "plan.sha256").read_text().strip() != digest(plan):
            raise ValueError("plan.sha256 mismatch")

    selected = select_plan_groups(
        plan,
        experiments=set(args.experiments),
        families=set(args.families) if args.families else None,
        sizes=set(args.sizes),
        core_kind=args.core_kind,
        primary_only=args.primary_only,
        per_group_cap=args.per_group_cap,
    )
    if not selected:
        raise ValueError("No matching groups found in plan.json for the specified filters")

    dest.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_dir": str(root),
        "plan_sha256": digest(plan),
        "v37_source_sha256": code_fingerprint()["sha256"],
        "selected_count": len(selected),
        "settings": {k: str(v) if isinstance(v, (Path, Q)) else v for k, v in vars(args).items()},
        "estimand": "exact point-parameter duration-weighted prefix structural span (THAC=Self+Unlock, TOAP, Co-tail Conditional Synergy, Global Synergy)",
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    payloads = []
    for idx, g in enumerate(selected):
        det = g.get("detail", {})
        meta = {
            "experiment": g.get("experiment", ""),
            "base": g["base"],
            "family": g.get("family") or det.get("family", ""),
            "dataset": det.get("dataset", ""),
            "core": det.get("core", g["base"]),
            "n": int(g["n"]),
            "orientation_law": det.get("orientation_law", ""),
            "resolution": det.get("resolution", ""),
            "core_kind": det.get("subnetwork_scope", ""),
        }
        model_hashes = {m: g["models"][m] for m in ("original", "static", "reverse")}
        payloads.append(
            (
                idx,
                str(args.project.resolve()),
                str(root),
                meta,
                model_hashes,
                str(args.extra_fraction),
                args.draws,
                args.permutations,
                args.synergy_draws,
                args.group_seconds,
                args.seed,
            )
        )

    total = len(payloads)
    results_by_idx: Dict[int, Tuple[List[Dict[str, Any]], Dict[str, Any]]] = {}
    t_start = time.monotonic()
    workers = max(1, int(args.workers))

    if workers == 1:
        for done, pl in enumerate(payloads, 1):
            idx, rows, st = _worker_group(pl)
            results_by_idx[idx] = (rows, st)
            elapsed = time.monotonic() - t_start
            eta = (elapsed / done) * (total - done)
            print(
                f"[{done}/{total}] {st['experiment']} {st['base']} (n={st['n']}) "
                f"status={st['status']} elapsed={elapsed:.1f}s eta={eta:.1f}s",
                flush=True,
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_worker_group, pl) for pl in payloads]
            for done, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                idx, rows, st = fut.result()
                results_by_idx[idx] = (rows, st)
                elapsed = time.monotonic() - t_start
                eta = (elapsed / done) * (total - done)
                print(
                    f"[{done}/{total}] {st['experiment']} {st['base']} (n={st['n']}) "
                    f"status={st['status']} elapsed={elapsed:.1f}s eta={eta:.1f}s",
                    flush=True,
                )

    all_rows: List[Dict[str, Any]] = []
    status_rows: List[Dict[str, Any]] = []
    for idx in range(total):
        rows, st = results_by_idx[idx]
        all_rows.extend(rows)
        status_rows.append(st)

    if status_rows:
        with (dest / "group_status.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(status_rows[0].keys()))
            w.writeheader()
            w.writerows(status_rows)
    if all_rows:
        with (dest / "temporal_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
    print(f"Done: {len(all_rows)} node rows across {len(status_rows)} groups saved to {dest} in {time.monotonic() - t_start:.1f}s")


if __name__ == "__main__":
    main()
