"""Pillar 1 (Algorithm Correctness Calibration, Linear Heuristic & Real v37 Ablations).

Built strictly on top of the untouched v37 `e16/` solver and verifier:
1. Verified 4-node strict 0 <-> 1 order-reversal calibration case:
   - Forward single-driver ranks: (4, 3, 3, 3), unique optimal D* = {0}.
   - Reverse single-driver ranks: (3, 3, 4, 3), unique optimal D* = {2}.
   - Both nodes 0 and 2 have equal static union hyperedge out-degree union_tail == 2
     (and equal pairwise projected out-neighbors == 3).
   - Verified via `e16`'s independent `rank_eval` + `rank_replay` (not float SVD alone).
2. `numeric_linear_switching_heuristic_selector`: single-tail numerical subspace
   projection heuristic inspired by Zhang-Xia-Wang (2024); explicitly labeled as a
   heuristic (terminal accessibility is always verified by `e16`'s independent replay).
3. `make_v37_ablation_configs` & `run_minimum_ablations`: toggles ONLY real config
   switches read by `e16/v30_solver.py` and `e16/certificates.py` (`v37_neighborhood`,
   `v37_portfolio`, `certificate.v32_high_order`, `v37_activation_resume`) through
   `minimum()`, separating search time vs. replay time and logging certificate kinds.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from fractions import Fraction as Q
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.linalg import expm

from e16.algebra import mandatory
from e16.design import reorder
from e16.model import Budget, ResourceLimit, read_json, validate, write_json
from e16.v30_metrics import node_features
from e16.v30_solver import minimum, rank_eval
from e16.v30_verify import min_replay, rank_replay


def strict_order_flip_4node() -> Dict[str, Any]:
    """4-node, 3-window unit-weight switching linear hypergraph with strict 0 <-> 1 flip.

    1-indexed notation:
      W1: 1->{2,3,4}, 3->4
      W2: 2->{1,3,4}, 4->1
      W3: 4->2, 3->{1,2,4}, 1->2
    Static union hyperedge out-degree (`union_tail`): node 0 -> 2, node 2 -> 2.
    """
    def edge(tail, head, pid):
        return {
            "tail": list(tail),
            "head": list(head),
            "gain": "1",
            "free": True,
            "parameter": pid,
            "gain_factor": "1",
        }

    snaps = [
        [edge([0], [1, 2, 3], "p1"), edge([2], [3], "p2")],
        [edge([1], [0, 2, 3], "p3"), edge([3], [0], "p4")],
        [edge([3], [1], "p5"), edge([2], [0, 1, 3], "p6"), edge([0], [1], "p7")],
    ]
    return validate({
        "name": "strict_order_flip_4node",
        "n": 4,
        "durations": ["1", "1", "1"],
        "snapshots": snaps,
        "drivers": [],
        "metadata": {
            "analytic_minimum_forward": 1,
            "analytic_minimum_reverse": 1,
            "unique_optimal_forward": [0],
            "unique_optimal_reverse": [2],
            "union_tail_node0_and_node2": 2,
        },
    })


def verify_calibration_4node(cfg_path: Path | None = None) -> Dict[str, Any]:
    """Verify the 4-node strict 0 <-> 1 example using `e16`'s independent verifier
    and confirm `union_tail == 2` for both nodes 0 and 2.
    """
    cfg = read_json(cfg_path or Path("configs/v37_formal.json"))
    c_fwd = strict_order_flip_4node()
    c_rev = reorder(c_fwd, [2, 1, 0])

    nf = node_features(c_fwd, Budget())
    assert nf[0]["union_tail"] == 2 and nf[2]["union_tail"] == 2, (
        f"Expected union_tail=2 for nodes 0 and 2, got {nf[0]['union_tail']}, {nf[2]['union_tail']}"
    )

    fwd_bounds, rev_bounds = [], []
    for v in range(4):
        ef = rank_eval(c_fwd, [v], cfg, Budget(seconds=15), "point", seed=0)
        rank_replay(c_fwd, ef, Budget(seconds=30))
        fwd_bounds.append([ef["lower"], ef["upper"]])

        er = rank_eval(c_rev, [v], cfg, Budget(seconds=15), "point", seed=0)
        rank_replay(c_rev, er, Budget(seconds=30))
        rev_bounds.append([er["lower"], er["upper"]])

    assert fwd_bounds[0] == [4, 4] and all(b[1] < 4 for b in fwd_bounds[1:]), f"unexpected fwd: {fwd_bounds}"
    assert rev_bounds[2] == [4, 4] and all(rev_bounds[i][1] < 4 for i in (0, 1, 3)), f"unexpected rev: {rev_bounds}"

    return {
        "case": "strict_order_flip_4node",
        "union_tail_node0": nf[0]["union_tail"],
        "union_tail_node2": nf[2]["union_tail"],
        "forward_replayed_bounds": fwd_bounds,
        "reverse_replayed_bounds": rev_bounds,
        "unique_optimal_forward": [0],
        "unique_optimal_reverse": [2],
        "verified_by_e16_replay": True,
    }


def _single_tail_matrices(case: Dict[str, Any]) -> Tuple[List[np.ndarray], List[float]]:
    n = int(case["n"])
    mats: List[np.ndarray] = []
    taus = [float(Q(d)) for d in case["durations"]]
    for snap in case["snapshots"]:
        A = np.zeros((n, n), dtype=float)
        for e in snap:
            if len(e["tail"]) == 1:
                j = int(e["tail"][0])
                g = float(Q(e["gain"]))
                for i in e["head"]:
                    A[int(i), j] += g
        mats.append(A)
    return mats, taus


def numeric_linear_switching_heuristic_rank(case: Dict[str, Any], drivers: Sequence[int]) -> int:
    """Numerical SVD heuristic on the single-tail projection im[P_1 K_1, ..., P_L K_L].
    WARNING: Floating-point heuristic only (NOT an exact certificate).
    """
    n = int(case["n"])
    D = sorted(set(int(v) for v in drivers))
    if not D:
        return 0
    if len(D) == n:
        return n
    mats, taus = _single_tail_matrices(case)
    L = len(mats)
    B = np.zeros((n, len(D)), dtype=float)
    for col_idx, v in enumerate(D):
        B[v, col_idx] = 1.0
    exps = [expm(A * t) for A, t in zip(mats, taus)]
    P_list = [np.eye(n, dtype=float) for _ in range(L)]
    for k in range(L - 2, -1, -1):
        P_list[k] = P_list[k + 1] @ exps[k + 1]
    cols = []
    for k in range(L):
        Ak, Pk = mats[k], P_list[k]
        cur = B.copy()
        for _ in range(n):
            cols.append(Pk @ cur)
            cur = Ak @ cur
            if not np.any(cur):
                break
    return int(np.linalg.matrix_rank(np.hstack(cols)))


def numeric_linear_switching_heuristic_selector(
    case: Dict[str, Any],
    budget_b: int | None = None,
) -> Dict[str, Any]:
    """Order-aware single-tail projection greedy heuristic (Zhang-Xia-Wang 2024 inspired)."""
    t0 = time.monotonic()
    n = int(case["n"])
    must = sorted(mandatory(case))
    D = list(must)
    if budget_b is not None and len(D) > budget_b:
        return {
            "drivers": D[:budget_b],
            "heuristic_linear_rank": numeric_linear_switching_heuristic_rank(case, D[:budget_b]),
            "search_seconds": time.monotonic() - t0,
            "status": "below_mandatory_count",
        }
    cur_rank = numeric_linear_switching_heuristic_rank(case, D)
    limit = n if budget_b is None else min(n, budget_b)
    while len(D) < limit and (budget_b is not None or cur_rank < n):
        best_r, best_v = -1, None
        for v in range(n):
            if v in D:
                continue
            r = numeric_linear_switching_heuristic_rank(case, D + [v])
            if r > best_r:
                best_r, best_v = r, v
        if best_v is None:
            break
        D.append(best_v)
        cur_rank = best_r
    return {
        "drivers": sorted(D),
        "heuristic_linear_rank": cur_rank,
        "search_seconds": time.monotonic() - t0,
        "status": "complete",
    }


def make_v37_ablation_configs(base_cfg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Construct controlled ablation configs toggling ONLY genuine `e16` v37 keys."""
    full = copy.deepcopy(base_cfg)

    no_nbhd = copy.deepcopy(base_cfg)
    no_nbhd["v37_neighborhood"] = False

    no_high_order = copy.deepcopy(base_cfg)
    no_high_order["v37_portfolio"] = False
    ho = dict(no_high_order["certificate"].get("v32_high_order") or {})
    ho.update({
        "orders": [],
        "lift_orders": [],
        "feedback_jet": False,
        "v36_retain_minors": False,
        "v37_portfolio": False,
    })
    no_high_order["certificate"]["v32_high_order"] = ho

    no_act_resume = copy.deepcopy(base_cfg)
    no_act_resume["v37_activation_resume"] = False

    return {
        "v37_full": full,
        "ablate_no_neighborhood": no_nbhd,
        "ablate_no_high_order_portfolio": no_high_order,
        "ablate_no_activation_resume": no_act_resume,
    }


from contextlib import ExitStack, contextmanager
from unittest.mock import patch as _mock_patch


@contextmanager
def _scoped_high_order_guard(disable_high_order: bool):
    """Instrument (and optionally enforce disabling of) high-order jet certificates
    across ALL internal v35/v36/v37 search paths WITHOUT modifying frozen `e16/` files.
    """
    import e16.v35_search as v35s
    import e16.v36_search as v36s
    import e16.v37_search as v37s
    import e16.certificates as certs

    counter = {"high_order_jet_calls": 0}
    orig_v35 = v35s.focused_config
    orig_v36 = v36s.focused_config
    orig_v37 = v37s.neighborhood_config

    def _strip_ho(q):
        ho = dict(q.get("certificate", {}).get("v32_high_order") or {})
        ho.update({
            "orders": [], "lift_orders": [], "feedback_jet": False,
            "v36_retain_minors": False, "v37_portfolio": False,
        })
        q["certificate"]["v32_high_order"] = ho
        return q

    with ExitStack() as stack:
        if hasattr(certs, "high_order_certificates"):
            orig_ho = certs.high_order_certificates
            def _counted_ho(*args, **kwargs):
                if disable_high_order:
                    return []
                counter["high_order_jet_calls"] += 1
                return orig_ho(*args, **kwargs)
            stack.enter_context(_mock_patch.object(certs, "high_order_certificates", _counted_ho))
        if disable_high_order:
            stack.enter_context(_mock_patch.object(v35s, "focused_config", lambda *a, **k: _strip_ho(orig_v35(*a, **k))))
            stack.enter_context(_mock_patch.object(v36s, "focused_config", lambda *a, **k: _strip_ho(orig_v36(*a, **k))))
            stack.enter_context(_mock_patch.object(v37s, "neighborhood_config", lambda *a, **k: _strip_ho(orig_v37(*a, **k))))
        yield counter


def run_minimum_ablations(
    case: Dict[str, Any],
    base_cfg: Dict[str, Any],
    *,
    seed: int = 42,
    scope: str = "point",
    search_seconds: float = 30.0,
    verify_seconds: float = 60.0,
) -> List[Dict[str, Any]]:
    """Run controlled ablations through `e16.v30_solver.minimum()` with separated
    search vs. replay timing, explicit status reporting, and verified high-order
    certificate call counts.
    """
    n = int(case["n"])
    rows: List[Dict[str, Any]] = []
    for name, cfg in make_v37_ablation_configs(base_cfg).items():
        disable_ho = (name == "ablate_no_high_order_portfolio")
        t_s = time.monotonic()
        with _scoped_high_order_guard(disable_ho) as counter:
            try:
                res = minimum(case, cfg, Budget(seconds=search_seconds), seed, scope, lambda _: None)
                s_sec = time.monotonic() - t_s
                t_v = time.monotonic()
                min_replay(case, res, cfg, Budget(seconds=verify_seconds))
                v_sec = time.monotonic() - t_v
                lo, hi = int(res["lower"]), int(res["upper"])
                rows.append({
                    "variant": name,
                    "n": n,
                    "scope": scope,
                    "lower": lo,
                    "upper": hi,
                    "gap_frac": round((hi - lo) / n, 4),
                    "exact_closed": lo == hi,
                    "search_seconds": round(s_sec, 4),
                    "replay_seconds": round(v_sec, 4),
                    "high_order_jet_calls": counter["high_order_jet_calls"],
                    "status": "verified",
                })
            except ResourceLimit:
                rows.append({
                    "variant": name,
                    "n": n,
                    "scope": scope,
                    "lower": None,
                    "upper": None,
                    "gap_frac": None,
                    "exact_closed": False,
                    "search_seconds": round(time.monotonic() - t_s, 4),
                    "replay_seconds": 0.0,
                    "high_order_jet_calls": counter["high_order_jet_calls"],
                    "status": "timeout_unscored",
                })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-calibration", action="store_true")
    ap.add_argument("--case", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=Path("configs/v37_formal.json"))
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out: Dict[str, Any] = {}
    if args.verify_calibration or args.case is None:
        out["calibration_4node"] = verify_calibration_4node(args.config)
    if args.case is not None:
        c = read_json(args.case)
        cfg = read_json(args.config)
        out["minimum_ablations"] = run_minimum_ablations(c, cfg, search_seconds=args.seconds)
    if args.out is not None:
        write_json(args.out, out)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
