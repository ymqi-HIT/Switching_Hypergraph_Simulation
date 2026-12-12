"""Same-denominator source-optimal transfer & concrete witness recovery for Fig. 3(b)-(c).

Improves on v38 by:
1. Reusing any already-replayed target feasible driver set `target_feasible_drivers`
   when |D_target| <= b (padding to exact size b and independently replaying via
   `e16` to emit a concrete replacement witness set at zero search cost).
2. Returning `None` (undefined) instead of dividing by zero when the failed-transfer
   denominator is empty.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from e16.model import Budget, ResourceLimit, seed_for, write_json
from e16.v30_solver import choose_budget, rank_eval
from e16.v30_verify import rank_replay


def recover_same_budget_witness(
    target_case: Dict[str, Any],
    source_drivers: List[int],
    target_min_lower: int,
    cfg: Dict[str, Any],
    seed: int,
    *,
    target_feasible_drivers: Optional[List[int]] = None,
    search_seconds: float = 30.0,
    verify_seconds: float = 60.0,
) -> Dict[str, Any]:
    """Evaluate one certified source-optimal driver set on `target_case` and, if
    direct transfer fails, produce a concrete replayed size-|D| replacement witness
    (first by padding an existing verified target feasible set if |D_target| <= b,
    otherwise via bounded `choose_budget` search).
    """
    n = int(target_case["n"])
    b = len(source_drivers)
    out: Dict[str, Any] = {
        "n": n,
        "b": b,
        "source_drivers": sorted(source_drivers),
        "target_min_lower": int(target_min_lower),
        "relocated_drivers": None,
        "witness_source": None,
    }

    try:
        tr = rank_eval(target_case, source_drivers, cfg, Budget(seconds=search_seconds), "point", seed)
        rank_replay(target_case, tr, Budget(seconds=verify_seconds))
        out["transfer_rho_lower"] = tr["lower"]
        out["transfer_rho_upper"] = tr["upper"]
    except ResourceLimit:
        out["outcome"] = "transfer_unresolved"
        return out

    if tr["lower"] == n:
        out["outcome"] = "transfers"
        return out
    if tr["upper"] == n:
        out["outcome"] = "transfer_unresolved"
        return out

    # Direct transfer is certified infeasible (tr["upper"] < n).
    if target_min_lower > b:
        out["outcome"] = "failed_budget_insufficient"
        return out

    # Fast path: reuse an existing target feasible set of size <= b, pad to b, and replay.
    if target_feasible_drivers is not None and len(target_feasible_drivers) <= b:
        padded = sorted(set(int(v) for v in target_feasible_drivers))
        for v in range(n):
            if len(padded) == b:
                break
            if v not in padded:
                padded.append(v)
        padded = sorted(padded)
        try:
            ev = rank_eval(target_case, padded, cfg, Budget(seconds=search_seconds), "point", seed, full_only=True)
            if ev["lower"] == n:
                rank_replay(target_case, ev, Budget(seconds=verify_seconds))
                out["relocated_drivers"] = padded
                out["witness_source"] = "padded_target_feasible_replayed"
                out["outcome"] = "failed_placement_recoverable"
                return out
        except ResourceLimit:
            pass

    # Fallback: bounded same-budget search on target_case.
    try:
        alt = choose_budget(
            target_case, b, cfg, Budget(seconds=search_seconds),
            seed_for(seed, "relocate", b), "point", full_only=True,
        )["best"]
        if alt["lower"] == n:
            rank_replay(target_case, alt, Budget(seconds=verify_seconds))
            out["relocated_drivers"] = sorted(alt["drivers"])
            out["witness_source"] = "bounded_search_replayed"
            out["outcome"] = "failed_placement_recoverable"
            return out
    except ResourceLimit:
        pass

    out["outcome"] = "failed_recovery_unresolved"
    return out


def summarize_same_denominator(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize same-denominator transfer and conditional relocation recovery.
    Returns `None` for conditional recovery rates whenever the failed denominator is 0.
    """
    cnt = Counter(r["outcome"] for r in rows)
    total = len(rows)
    failed_total = (
        cnt["failed_budget_insufficient"]
        + cnt["failed_placement_recoverable"]
        + cnt["failed_recovery_unresolved"]
    )
    recoverable = cnt["failed_placement_recoverable"]
    unres_fail = cnt["failed_recovery_unresolved"]
    feas_denom = recoverable + unres_fail
    return {
        "total_source_optimal": total,
        "transfers": cnt["transfers"],
        "transfer_unresolved": cnt["transfer_unresolved"],
        "certified_failed_total": failed_total,
        "failed_budget_insufficient": cnt["failed_budget_insufficient"],
        "failed_placement_recoverable": recoverable,
        "failed_recovery_unresolved": unres_fail,
        "recovery_of_all_failed_lower_pct": (
            round(100.0 * recoverable / failed_total, 2) if failed_total > 0 else None
        ),
        "recovery_of_all_failed_upper_pct": (
            round(100.0 * (recoverable + unres_fail) / failed_total, 2) if failed_total > 0 else None
        ),
        "recovery_of_budget_feasible_failed_lower_pct": (
            round(100.0 * recoverable / feas_denom, 2) if feas_denom > 0 else None
        ),
        "recovery_of_budget_feasible_failed_upper_pct": 100.0 if feas_denom > 0 else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--minimum-transfer-csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.minimum_transfer_csv)
    is_opt = df["source_optimal"].astype(str).str.strip().str.lower().eq("true")
    sub = df[is_opt].copy()
    summary: Dict[str, Any] = {}
    for (s, t), g in sub.groupby(["source", "target"]):
        rows = []
        for r in g.itertuples():
            if r.status == "success":
                oc = "transfers"
            elif r.status == "failure":
                if getattr(r, "cause", "") == "budget_insufficient":
                    oc = "failed_budget_insufficient"
                elif getattr(r, "cause", "") == "configuration_mismatch":
                    oc = "failed_placement_recoverable"
                else:
                    oc = "failed_recovery_unresolved"
            else:
                oc = "transfer_unresolved"
            rows.append({"outcome": oc})
        summary[f"{s}->{t}"] = summarize_same_denominator(rows)

    if args.out is not None:
        write_json(args.out, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
