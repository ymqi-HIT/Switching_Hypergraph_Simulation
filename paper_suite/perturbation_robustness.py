#!/usr/bin/env python3
"""Structural boundary robustness experiments for switching polynomial hypergraphs.

Quantifies the two physical/structural boundary regimes discussed in the manuscript:
  1. Non-zero initial state perturbation x(0) = eps * 1 vs. the x(0) = 0 multi-tail
     activation barrier: integrates the exact variational finite-horizon controllability
     Gramian W_c(T) along the unforced trajectory x_0(t) and measures how sigma_min(W_c),
     condition number kappa(W_c), and worst-case unit-sphere control energy E_max = 1/sigma_min
     scale as eps -> 0+.
  2. Heterogeneous multi-head weight perturbation theta_{k,e,i} = theta_{k,e} * (1 + delta * eta_i)
     vs. equal-weight static broadcast locking: compares the finite-horizon Gramian of the
     perturbed static network (delta > 0) against the switching network (even at delta = 0).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path
import sys
_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from e16.model import read_json, validate, write_json


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rhs_and_jacobian(
    x: np.ndarray,
    edges: Sequence[Dict[str, Any]],
    head_weights: Optional[Sequence[Sequence[float]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate polynomial hypergraph drift f_k(x) and Jacobian J_k(x) = df_k/dx."""
    n = len(x)
    f = np.zeros(n, dtype=float)
    J = np.zeros((n, n), dtype=float)
    for idx, e in enumerate(edges):
        tail = e["tail"]
        head = e["head"]
        base_gain = float(e["gain"]) if not isinstance(e["gain"], str) else float(_parse_rat(e["gain"]))
        prod = 1.0
        for u in tail:
            prod *= x[u]
        # Partial derivatives of prod_{u in tail} x_u with respect to each u in tail
        dprod: List[Tuple[int, float]] = []
        for pos, u in enumerate(tail):
            dp = 1.0
            for pos2, u2 in enumerate(tail):
                if pos2 != pos:
                    dp *= x[u2]
            dprod.append((u, dp))
        if head_weights is not None:
            gains = head_weights[idx]
        else:
            gains = [base_gain] * len(head)
        for v, g in zip(head, gains):
            f[v] += g * prod
            for u, dp in dprod:
                J[v, u] += g * dp
    return f, J


def _parse_rat(val: Any) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if "/" in s:
        a, b = s.split("/", 1)
        return float(a) / float(b)
    return float(s)


def finite_horizon_gramian(
    case: Dict[str, Any],
    x0: np.ndarray,
    *,
    head_weights_by_snap: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> Dict[str, Any]:
    """Integrate the exact linearized switching controllability Gramian ODE:
         dx/dt   = f_k(x),                             x(0) = x0
         dW_c/dt = J_k(x) W_c + W_c J_k(x)^T + B B^T,  W_c(0) = 0
    across all switching windows k = 1, ..., L.
    """
    n = case["n"]
    drivers = case["drivers"]
    B = np.zeros((n, len(drivers)), dtype=float)
    for col, d in enumerate(drivers):
        B[d, col] = 1.0
    BBt = B @ B.T

    x_cur = np.array(x0, dtype=float).copy()
    W_cur = np.zeros((n, n), dtype=float)

    for k, (snap, dur_raw) in enumerate(zip(case["snapshots"], case["durations"])):
        dt = _parse_rat(dur_raw)
        hw = head_weights_by_snap[k] if head_weights_by_snap is not None else None

        def ode(_t: float, y: np.ndarray) -> np.ndarray:
            x_vec = y[:n]
            W_mat = y[n:].reshape((n, n))
            f_val, J_val = _rhs_and_jacobian(x_vec, snap, hw)
            dW = J_val @ W_mat + W_mat @ J_val.T + BBt
            return np.concatenate([f_val, dW.ravel()])

        y0 = np.concatenate([x_cur, W_cur.ravel()])
        sol = solve_ivp(ode, (0.0, dt), y0, method="DOP853", rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(f"Gramian ODE integration failed in window {k}: {sol.message}")
        y_end = sol.y[:, -1]
        x_cur = y_end[:n]
        W_cur = 0.5 * (y_end[n:].reshape((n, n)) + y_end[n:].reshape((n, n)).T)

    eigvals = np.linalg.eigvalsh(W_cur)
    eigvals = np.maximum(eigvals, 0.0)
    s_min = float(eigvals[0])
    s_max = float(eigvals[-1])
    cond = float(s_max / s_min) if s_min > 1e-300 else math.inf
    energy_max = float(1.0 / s_min) if s_min > 1e-300 else math.inf
    return {
        "W_c": W_cur,
        "x_T": x_cur,
        "sigma_min": s_min,
        "sigma_max": s_max,
        "condition_number": cond,
        "worst_case_energy": energy_max,
        "eigenvalues": [float(v) for v in eigvals],
    }


def canonical_multitail_barrier_case() -> Dict[str, Any]:
    """3-node multi-tail switching motif:
       Window 1: {0, 1} -> {2} (requires both 0 and 1 active at x(0)=0)
       Window 2: {0} -> {1}    (activates 1 too late for Window 1)
       Driver D = {0} fails at x(0) = 0, while D = {0, 1} succeeds.
    """
    return validate(
        {
            "n": 3,
            "durations": ["1/2", "1/2"],
            "drivers": [0],
            "snapshots": [
                [{"tail": [0, 1], "head": [2], "gain": "1", "parameter": "a1", "free": True}],
                [{"tail": [0], "head": [1], "gain": "1", "parameter": "a2", "free": True}],
            ],
        }
    )


def canonical_multihead_decoupling_cases() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """3-node symmetric multi-head motif where switching_case and static_case share the
    EXACT same time-averaged generator:
       Window 1: {0} -> {1, 2}  (gain 1)
       Window 2: {1} -> {2}     (gain 1)
       Window 3: {2} -> {1}     (gain 1)
    In the static average with equal head weights (delta = 0), nodes 1 and 2 are locked
    by symmetry (det([B, AB, A^2 B]) = 0). Under heterogeneous head weights (1+delta, 1-delta),
    det([B, AB, A^2 B]) = 4*delta / 9 != 0, so static controllability is algebraically restored
    but suffers an O(delta^{-2}) Gramian energy penalty, whereas switching decouples nodes 1
    and 2 with O(1) Gramian conditioning even at delta = 0.
    """
    static_case = validate(
        {
            "n": 3,
            "durations": ["1"],
            "drivers": [0],
            "snapshots": [
                [
                    {"tail": [0], "head": [1, 2], "gain": "1/2", "parameter": "b1", "free": True},
                    {"tail": [1], "head": [2], "gain": "1/4", "parameter": "b2", "free": True},
                    {"tail": [2], "head": [1], "gain": "1/4", "parameter": "b3", "free": True},
                ],
            ],
        }
    )
    switching_case = validate(
        {
            "n": 3,
            "durations": ["1/4", "1/4", "1/4", "1/4"],
            "drivers": [0],
            "snapshots": [
                [{"tail": [0], "head": [1, 2], "gain": "1", "parameter": "b1", "free": True}],
                [{"tail": [1], "head": [2], "gain": "1", "parameter": "b2", "free": True}],
                [{"tail": [0], "head": [1, 2], "gain": "1", "parameter": "b1", "free": True}],
                [{"tail": [2], "head": [1], "gain": "1", "parameter": "b3", "free": True}],
            ],
        }
    )
    return static_case, switching_case


def run_nonzero_initial_state_sweep(
    case: Optional[Dict[str, Any]] = None,
    epsilons: Sequence[float] = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 5e-1),
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Sweep x(0) = eps * 1 and estimate log-log scaling exponent sigma_min ~ eps^beta."""
    c = case if case is not None else canonical_multitail_barrier_case()
    n = c["n"]
    rows: List[Dict[str, Any]] = []
    for eps in epsilons:
        res = finite_horizon_gramian(c, np.full(n, float(eps), dtype=float))
        rows.append(
            {
                "epsilon": float(eps),
                "sigma_min": res["sigma_min"],
                "sigma_max": res["sigma_max"],
                "condition_number": res["condition_number"],
                "worst_case_energy": res["worst_case_energy"],
                "log10_sigma_min": math.log10(res["sigma_min"]) if res["sigma_min"] > 0 else None,
                "log10_energy": math.log10(res["worst_case_energy"]) if math.isfinite(res["worst_case_energy"]) else None,
            }
        )
    # Fit power-law slope beta on small positive epsilons (<= 0.1)
    fit_pts = [(r["epsilon"], r["sigma_min"]) for r in rows if 0.0 < r["epsilon"] <= 0.1 and r["sigma_min"] > 0]
    beta = None
    if len(fit_pts) >= 2:
        lx = np.log10([p[0] for p in fit_pts])
        ly = np.log10([p[1] for p in fit_pts])
        beta = float(np.polyfit(lx, ly, 1)[0])
    return rows, {"scaling_exponent_beta": beta, "n": n, "drivers": c["drivers"]}


def run_heterogeneous_head_sweep(
    deltas: Sequence[float] = (0.0, 1e-4, 1e-3, 1e-2, 1e-1),
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Sweep heterogeneous head weights theta_{e,i} = theta_e * (1 +/- delta) on static vs switching."""
    c_stat, c_sw = canonical_multihead_decoupling_cases()
    sw_ref = finite_horizon_gramian(c_sw, np.zeros(c_sw["n"], dtype=float))
    rows: List[Dict[str, Any]] = []
    for delta in deltas:
        d = float(delta)
        hw_stat = [[[0.5 * (1.0 + d), 0.5 * (1.0 - d)], [0.25], [0.25]]]
        res_stat = finite_horizon_gramian(c_stat, np.zeros(c_stat["n"], dtype=float), head_weights_by_snap=hw_stat)
        ratio = (
            res_stat["worst_case_energy"] / sw_ref["worst_case_energy"]
            if math.isfinite(res_stat["worst_case_energy"]) and sw_ref["worst_case_energy"] > 0
            else math.inf
        )
        rows.append(
            {
                "delta": d,
                "static_sigma_min": res_stat["sigma_min"],
                "static_condition_number": res_stat["condition_number"],
                "static_worst_case_energy": res_stat["worst_case_energy"],
                "switching_delta0_sigma_min": sw_ref["sigma_min"],
                "switching_delta0_worst_case_energy": sw_ref["worst_case_energy"],
                "energy_penalty_static_over_switching": ratio,
            }
        )
    fit_pts = [(r["delta"], r["static_sigma_min"]) for r in rows if r["delta"] > 0 and r["static_sigma_min"] > 0]
    gamma = None
    if len(fit_pts) >= 2:
        lx = np.log10([p[0] for p in fit_pts])
        ly = np.log10([p[1] for p in fit_pts])
        gamma = float(np.polyfit(lx, ly, 1)[0])
    return rows, {"static_sigma_min_exponent_gamma": gamma, "switching_delta0_sigma_min": sw_ref["sigma_min"]}


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--case", type=Path, default=None, help="Optional case JSON for non-zero initial state sweep")
    args = ap.parse_args(argv)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    custom_case = validate(read_json(args.case)) if args.case is not None else None
    eps_rows, eps_meta = run_nonzero_initial_state_sweep(case=custom_case)
    head_rows, head_meta = run_heterogeneous_head_sweep()

    eps_csv = out / "epsilon_perturbation.csv"
    head_csv = out / "heterogeneous_head_perturbation.csv"
    _write_csv(eps_csv, eps_rows)
    _write_csv(head_csv, head_rows)

    write_json(
        out / "perturbation_manifest.json",
        {
            "protocol": "v41_boundary_perturbation_robustness_v1",
            "epsilon_experiment": eps_meta,
            "heterogeneous_head_experiment": head_meta,
            "outputs_sha256": {
                eps_csv.name: _file_sha256(eps_csv),
                head_csv.name: _file_sha256(head_csv),
            },
        },
    )
    print(
        f"Perturbation robustness complete: eps beta={eps_meta['scaling_exponent_beta']:.2f}, "
        f"head gamma={head_meta['static_sigma_min_exponent_gamma']:.2f} -> {out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
