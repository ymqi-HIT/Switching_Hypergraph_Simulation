"""Canonical empirical episode master table shared by Fig. 5(a) and Fig. 5(b).

Guarantees:
1. For continuous/high-resolution event streams (e.g., Benson temporal hypergraphs),
   zero event-ID overlap across ALL (size n, block index) slots for each dataset.
2. For discrete-snapshot switching datasets (e.g., Witvliet connectome with 8 snapshots,
   DFA metabolic flux with 12 windows, SoCal power grid with 39 switching timestamps),
   each slot receives a contiguous multi-snapshot block spanning at least `min_windows`
   distinct snapshots, with stratified per-snapshot capping so every temporal window
   remains populated.
3. Tied timestamps are NEVER split across block boundaries.
4. Records actual [t_start, t_end], event count, and SHA-256 of ordered event IDs
   so Fig. 5(a) (`empirical_episode.py`) and Fig. 5(b) (`run_paired_episode_orientations.py`)
   consume bit-identical episode inputs.
"""
from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction as Q
from typing import Any, Dict, List, Sequence


def _group_by_timestamp(ordered_events: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    groups: List[List[Dict[str, Any]]] = []
    for ev in ordered_events:
        ts = Q(ev["timestamp"])
        if not groups or Q(groups[-1][0]["timestamp"]) != ts:
            groups.append([ev])
        else:
            groups[-1].append(ev)
    return groups


def _snap_group_index(cum_starts: Sequence[int], target_idx: int) -> int:
    lo, hi = 0, len(cum_starts)
    while lo < hi:
        mid = (lo + hi) // 2
        if cum_starts[mid] < target_idx:
            lo = mid + 1
        else:
            hi = mid
    return lo


def event_ids_sha256(events: Sequence[Dict[str, Any]]) -> str:
    payload = json.dumps([e["id"] for e in events], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def cap_events_by_snapshot(events: Sequence[Dict[str, Any]], cap: int) -> List[Dict[str, Any]]:
    """Stratified per-snapshot cap preserving chronological order and all active snapshots.

    When a discrete-snapshot episode has more induced events than `cap`, truncating
    `events[:cap]` would wipe out later snapshots. Instead, allocate the `cap` budget
    evenly across all distinct timestamps present in `events` (round-robin up to `cap`).
    """
    if len(events) <= cap or cap <= 0:
        return list(events[:max(0, cap)]) if cap <= 0 else list(events)
    groups = _group_by_timestamp(events)
    if len(groups) <= 1:
        return list(events[:cap])
    # Allocate counts evenly across snapshots, giving remainders to earlier snapshots
    # without exceeding any snapshot's available event count.
    take = [0] * len(groups)
    remaining = cap
    while remaining > 0:
        progressed = False
        for i, g in enumerate(groups):
            if take[i] < len(g) and remaining > 0:
                take[i] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    out: List[Dict[str, Any]] = []
    for g, k in zip(groups, take):
        if k > 0:
            out.extend(g[:k])
    return out


def build_disjoint_episode_blocks(
    ordered_events: Sequence[Dict[str, Any]],
    sizes: Sequence[int],
    n_blocks_per_size: int,
    max_raw_events_by_size: Dict[int, int],
    *,
    min_windows: int = 1,
) -> Dict[int, List[Dict[str, Any]]]:
    """Partition `ordered_events` into `len(sizes) * n_blocks_per_size` contiguous time blocks,
    preserving tied timestamps intact.

    When `min_windows > 1` and the dataset has fewer than `n_slots * min_windows` distinct
    timestamps (discrete-snapshot switching datasets), evenly spaced contiguous multi-snapshot
    blocks spanning at least `min_windows` distinct snapshots are constructed instead of
    collapsing blocks to a single timestamp.
    """
    total = len(ordered_events)
    n_slots = len(sizes) * n_blocks_per_size
    by_size: Dict[int, List[Dict[str, Any]]] = {int(n): [] for n in sizes}
    if total == 0 or n_slots == 0:
        return by_size

    groups = _group_by_timestamp(ordered_events)

    if min_windows > 1 and (len(groups) < n_slots * min_windows or len(groups) <= 64):
        n_groups = len(groups)
        span = min(n_groups, max(min_windows, n_groups // max(1, n_blocks_per_size)))
        max_start = max(0, n_groups - span)
        slot = 0
        for b_idx in range(n_blocks_per_size):
            if n_blocks_per_size > 1 and max_start > 0:
                g_start = int(round(b_idx * max_start / (n_blocks_per_size - 1)))
            else:
                g_start = 0
            g_end = min(n_groups, g_start + span)
            block_groups = groups[g_start:g_end]
            for n in sizes:
                n = int(n)
                f_start = g_start / max(1, n_groups)
                f_end = g_end / max(1, n_groups)
                collected: List[Dict[str, Any]] = [ev for g in block_groups for ev in g]
                by_size[n].append({
                    "block_index": b_idx,
                    "global_slot": slot,
                    "slot_start_frac": round(f_start, 6),
                    "slot_end_frac": round(f_end, 6),
                    "t_start": str(collected[0]["timestamp"]) if collected else None,
                    "t_end": str(collected[-1]["timestamp"]) if collected else None,
                    "event_count": len(collected),
                    "event_ids_sha256": event_ids_sha256(collected),
                    "snapshot_block_mode": True,
                    "distinct_timestamps": len(block_groups),
                    "events": collected,
                })
                slot += 1
        return by_size

    cum: List[int] = []
    acc = 0
    for g in groups:
        cum.append(acc)
        acc += len(g)

    seen_ids = set()
    prev_end_g = 0
    slot = 0
    for b_idx in range(n_blocks_per_size):
        for n in sizes:
            n = int(n)
            f_start = slot / n_slots
            f_end = (slot + 1) / n_slots
            g_start = max(prev_end_g, _snap_group_index(cum, int(math.floor(f_start * total))))
            g_next = (
                _snap_group_index(cum, int(math.floor(f_end * total)))
                if slot + 1 < n_slots else len(groups)
            )
            g_next = max(g_start, g_next)
            cap = int(max_raw_events_by_size[n])
            collected: List[Dict[str, Any]] = []
            g_cur = g_start
            while g_cur < g_next and len(collected) + len(groups[g_cur]) <= cap:
                collected.extend(groups[g_cur])
                g_cur += 1
            if not collected and g_start < g_next:
                collected.extend(groups[g_start])
                g_cur = g_start + 1
            prev_end_g = g_cur

            ids = {e["id"] for e in collected}
            if ids & seen_ids:
                raise AssertionError("Non-disjoint event IDs detected across episode blocks")
            seen_ids.update(ids)

            by_size[n].append({
                "block_index": b_idx,
                "global_slot": slot,
                "slot_start_frac": round(f_start, 6),
                "slot_end_frac": round(f_end, 6),
                "t_start": str(collected[0]["timestamp"]) if collected else None,
                "t_end": str(collected[-1]["timestamp"]) if collected else None,
                "event_count": len(collected),
                "event_ids_sha256": event_ids_sha256(collected),
                "events": collected,
            })
            slot += 1
    return by_size
