"""Replayable exact bounds for minimum ordered activation seeds.

An activation witness is an upper bound only for the activation problem.
The certified activation lower bound applies to both driver minima.
Numerical ILP proposals are optional. Every accepted lower bound has an
integer proof that can be replayed without SciPy.
"""
import importlib.util
import json
import os
import subprocess
import sys

from .model import Budget, ResourceLimit, dynamic_hash, require_piecewise_constant
from .v34_resources import remaining

_HAS_MILP = importlib.util.find_spec("scipy") is not None


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def _components(case, budget):
    require_piecewise_constant(case, "minimum ordered activation")
    parent = list(range(case["n"]))

    def root(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    windows = []
    for snapshot in case["snapshots"]:
        rules = []
        for edge in snapshot:
            budget.tick()
            tails = edge["tail"]
            heads = set(edge["head"]) - set(tails)
            if not heads:
                continue
            for v in (*tails, *heads):
                parent[root(v)] = root(tails[0])
            t = sum(1 << v for v in tails)
            h = sum(1 << v for v in heads)
            rules.append((t, h))
        windows.append(rules)
    groups = {}
    for v in range(case["n"]):
        group = groups.setdefault(root(v), [])
        group.append(v)
    components = []
    for vertices in groups.values():
        mask = sum(1 << v for v in vertices)
        local = [[(t, h) for t, h in rules if t & mask] for rules in windows]
        productive = 0
        for rules in local:
            for _, heads in rules:
                productive |= heads
        components.append((mask, mask ^ productive, local))
    return components


def _closure(seeds, windows, budget):
    active = seeds
    first = seeds
    for index, rules in enumerate(windows):
        changed = True
        while changed:
            before = active
            budget.tick(1 + len(rules))
            for tails, heads in rules:
                if tails & active == tails:
                    active |= heads
            changed = before != active
        if index == 0:
            first = active
    return first, active


def _extract_trap_cut(seeds, full, windows, budget):
    """Grow a non-activating seed mask into a maximal trap complement and return its minimal hitting cut."""
    first, reached = _closure(seeds, windows, budget)
    if reached == full:
        return 0
    failed = first | seeds
    for bit in _bits(full & ~failed):
        _, end = _closure(failed | bit, windows, budget)
        if end != full:
            failed |= bit
    return full & ~failed


def _vertices(mask):
    return [b.bit_length() - 1 for b in _bits(mask)]


def _milp_proposal(full, mandatory, cuts, budget):
    seconds = remaining(budget, 1.0)
    request = dict(vertices=_vertices(full), mandatory=_vertices(mandatory),
                   cuts=[_vertices(c) for c in cuts], seconds=seconds)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "e16.activation_milp"],
            input=json.dumps(request), text=True, capture_output=True, timeout=seconds, env=env,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    budget.tick()
    if proc.returncode:
        return None
    try:
        selected = json.loads(proc.stdout)
    except ValueError:
        return None
    if not isinstance(selected, list) or any(type(v) is not int or v not in request["vertices"] for v in selected):
        return None
    mask = sum(1 << v for v in set(selected))
    if mandatory & ~mask or any(not mask & cut for cut in cuts):
        return None
    return mask


def _packing_bound(cuts, budget):
    union = count = 0
    for cut in cuts:
        budget.tick()
        if not cut & union:
            union |= cut
            count += 1
    return count


def _hitting_excludes(mandatory, cuts, cardinality, budget):
    """Exact exclusion: there is no hitting set of at most cardinality."""
    todo = tuple(sorted(set(c for c in cuts if not c & mandatory), key=int.bit_count))
    stack = [(todo, cardinality - mandatory.bit_count())]
    seen = set()
    while stack:
        budget.tick()
        uncovered, left = stack.pop()
        if left < 0:
            continue
        if not uncovered:
            return False
        key = (uncovered, left)
        if key in seen or _packing_bound(uncovered, budget) > left:
            continue
        if len(seen) >= 100_000:
            seen.clear()
        seen.add(key)
        for bit in _bits(uncovered[0]):
            budget.tick(len(uncovered))
            stack.append((tuple(c for c in uncovered if not c & bit), left - 1))
    return True


def _ilp_activation_component(component, incumbent, budget, max_iters=80):
    """Keep completed proofs if the proposal phase runs out of resources."""
    full, mandatory, windows = component
    lower = max(1, mandatory.bit_count())
    cuts, proved_cuts = [], []
    candidate = mandatory
    try:
        for _ in range(max_iters):
            budget.tick()
            cut = _extract_trap_cut(candidate, full, windows, budget)
            if not cut:
                if candidate.bit_count() < incumbent.bit_count():
                    incumbent = candidate
                break
            if cut in cuts:
                raise AssertionError("a hitting-set candidate missed an existing cut")
            cuts.append(cut)
            active_cuts = sorted((c for c in cuts if not c & mandatory), key=int.bit_count)
            packing = mandatory.bit_count() + _packing_bound(active_cuts, budget)
            if packing > lower:
                lower, proved_cuts = packing, list(cuts)
            if lower >= incumbent.bit_count():
                break

            candidate = mandatory
            for c in active_cuts:
                budget.tick()
                if not c & candidate:
                    candidate |= c & -c
            if candidate.bit_count() > lower:
                proposal = _milp_proposal(full, mandatory, cuts, budget)
                if proposal is not None and proposal.bit_count() < candidate.bit_count():
                    candidate = proposal
                goal = min(candidate.bit_count(), incumbent.bit_count())
                if goal > lower:
                    # Reserve most of the remaining budget for ordered activation
                    # DFS even if proving the hitting-set optimum is difficult.
                    proof_budget = budget.branch(remaining(budget, 0.1))
                    try:
                        if _hitting_excludes(mandatory, cuts, goal - 1, proof_budget):
                            lower, proved_cuts = goal, list(cuts)
                    except ResourceLimit:
                        pass
    except ResourceLimit:
        pass
    if lower > incumbent.bit_count():
        raise AssertionError("certified hitting bound exceeds an activation witness")
    return lower, incumbent, proved_cuts


def _find_seeds(component, cardinality, budget, cached=None):
    """Return one feasible mask, or None after excluding the entire layer."""
    full, mandatory, windows = component
    if cardinality < max(1, mandatory.bit_count()):
        return None
    # The stack branches on the first member of a valid trap cut that is
    # selected. Earlier cut vertices are forbidden in the remaining branches.
    stack = [(mandatory, full ^ mandatory)]
    cached = {} if cached is None else cached

    def close(seeds):
        if seeds not in cached:
            value = _closure(seeds, windows, budget)
            # Bound memory for large proof searches. Cache eviction has no mathematical effect.
            if len(cached) >= 100000: cached.clear()
            cached[seeds] = value
        return cached[seeds]

    while stack:
        budget.tick()
        chosen, available = stack.pop()
        first, reached = close(chosen)
        if reached == full:
            return chosen
        remaining = cardinality - chosen.bit_count()
        if remaining <= 0 or close(chosen | available)[1] != full:
            continue
        # Adding vertices in the first closure as seeds cannot change any
        # window closure. Grow this failing superset to shrink the cut.
        failed = first
        for bit in _bits(available & ~failed):
            _, end = close(failed | bit)
            if end != full:
                failed |= bit
        cut = available & ~failed
        branches = []
        for bit in _bits(cut):
            available ^= bit
            branches.append((chosen | bit, available))
        stack.extend(reversed(branches))
    return None


def activation_bounds(case, budget=None, search_operations=120000, *, reuse_closures=False, use_ilp=True):
    """Compute replayable component bounds, preserving completed proofs on a local cap."""
    budget = budget or Budget()
    if not isinstance(use_ilp, bool):
        raise ValueError("use_ilp must be boolean")
    if type(search_operations) is not int or search_operations < 1:
        raise ValueError("invalid activation search cap")
    components = _components(case, budget)
    # Share one operation budget across all component searches. A local wall
    # limit stops additional searches while retaining proved component bounds.
    search = budget.branch(None)
    search.limit = search_operations
    exhausted = False
    rows = []
    for component in components:
        full, mandatory, windows = component
        lower = max(1, mandatory.bit_count())
        incumbent = full
        ilp_lower, ilp_cuts = lower, []
        if not exhausted:
            try:
                for bit in _bits(full ^ mandatory):
                    trial = incumbent ^ bit
                    if _closure(trial, windows, search)[1] == full:
                        incumbent = trial
                if use_ilp and _HAS_MILP and lower < incumbent.bit_count():
                    ilp_lower, incumbent, ilp_cuts = _ilp_activation_component(component, incumbent, search)
                    lower = ilp_lower
                cache = {} if reuse_closures else None
                while lower < incumbent.bit_count():
                    witness = _find_seeds(component, lower, search, cache)
                    if witness is not None:
                        incumbent = witness
                        break
                    lower += 1
            except ResourceLimit:
                exhausted = True
        row = {
            "vertices": [b.bit_length() - 1 for b in _bits(full)],
            "lower": lower,
            "seeds": [b.bit_length() - 1 for b in _bits(incumbent)],
        }
        if ilp_cuts:
            row["ilp_lower"] = ilp_lower
            row["ilp_cuts"] = [_vertices(cm) for cm in ilp_cuts]
        rows.append(row)
    return {"kind": "ordered_activation_seed_bounds", "case_sha256": dynamic_hash(case),
            "lower": sum(r["lower"] for r in rows), "upper": sum(len(r["seeds"]) for r in rows),
            "components": rows}


def replay_activation_bounds(case, record, budget=None):
    budget = budget or Budget()
    if record.get("kind") != "ordered_activation_seed_bounds" or record.get("case_sha256") != dynamic_hash(case):
        raise ValueError("activation bound dynamics mismatch")
    components = _components(case, budget)
    rows = record["components"]
    if len(rows) != len(components):
        raise ValueError("activation component count mismatch")
    for component, row in zip(components, rows):
        full, mandatory, windows = component
        if row["vertices"] != [b.bit_length() - 1 for b in _bits(full)]:
            raise ValueError("activation component identity mismatch")
        lower, seeds = row["lower"], row["seeds"]
        if (type(lower) is not int or not max(1, mandatory.bit_count()) <= lower <= len(seeds)
                or seeds != sorted(set(seeds)) or not set(seeds) <= set(row["vertices"])):
            raise ValueError("invalid activation component bound")
        mask = sum(1 << v for v in seeds)
        if _closure(mask, windows, budget)[1] != full:
            raise ValueError("invalid activation seed witness")
        base = max(1, mandatory.bit_count())
        proved = base
        if "ilp_lower" in row and "ilp_cuts" not in row:
            raise ValueError("missing activation cuts")
        if "ilp_cuts" in row:
            cut_masks = []
            for vertices in row["ilp_cuts"]:
                if (not vertices or any(type(v) is not int or v not in row["vertices"] for v in vertices)
                        or len(set(vertices)) != len(vertices)):
                    raise ValueError("invalid trap cut vertices")
                cm = sum(1 << v for v in vertices)
                if _closure(full ^ cm, windows, budget)[1] == full:
                    raise ValueError("invalid trap cut: complement activates component")
                cut_masks.append(cm)
            target = row.get("ilp_lower", lower)
            if type(target) is not int or not base <= target <= lower:
                raise ValueError("invalid cut-supported lower bound")
            if target == base or _hitting_excludes(mandatory, cut_masks, target - 1, budget):
                proved = target
            elif "ilp_lower" in row:
                raise ValueError("trap cuts do not certify the stated cut-supported bound")
            # Old records did not distinguish the cut bound from later DFS.
            # Valid legacy cuts may be weaker than the recorded lower bound.
        if lower > proved and _find_seeds(component, lower - 1, budget) is not None:
            raise ValueError("activation lower bound is too high")
    lower = sum(r["lower"] for r in rows)
    upper = sum(len(r["seeds"]) for r in rows)
    if record["lower"] != lower or record["upper"] != upper:
        raise ValueError("invalid aggregate activation bound")
    return lower
