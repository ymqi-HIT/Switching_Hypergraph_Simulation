"""Dong's finite Lie recursion at rest for autonomous polynomial windows.

The static and snapshot selectors use the same exact local predicate.  Their
driver sets are evaluated separately on the original ordered system.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from math import lcm
from random import Random

from e16.algebra import RationalColumnSpace, activation
from e16.model import Budget, ResourceLimit, require_piecewise_constant
from e16.story_networks import average

PRIME = 2_147_483_647


def active_drift(snapshot, active):
    """Restrict to the invariant coordinate plane generated from the input set."""
    columns = defaultdict(Counter)
    for edge in snapshot:
        if all(v in active for v in edge["tail"]):
            for v in edge["head"]:
                columns[tuple(edge["tail"])][v] += Fraction(edge["gain"])
    den = lcm(*(a.denominator for col in columns.values() for a in col.values()))
    integer = {
        (v, tail): int(a * den)
        for tail, col in columns.items() for v, a in col.items()
    }
    # A global nonzero constant rescaling of f rescales Lie words, preserving ranks.
    return integer, columns.values()


def adjoint_weights(n, drivers, drift):
    """Smallest control-leaf tree cost, clipped above the native word length.

    For these coordinate weights each generator has weighted vector-field
    degree at least -1. A word with at most n letters has degree at least -n.
    """
    weights = [1 if i in drivers else n + 1 for i in range(n)]
    for _ in range(n):
        changed = False
        for v, tail in drift:
            w = 1 + sum(weights[i] for i in tail)
            if w < weights[v]:
                weights[v] = w
                changed = True
        if not changed:
            break
    return tuple(weights)


def drift_bracket(field, drift_rows, drift_derivatives, degree, budget):
    """D(f)g - D(g)f, represented by sparse monomials with repeated indices."""
    out = defaultdict(int)
    for (i, mon), x in field.items():
        counts = Counter(mon)
        for v, rem, a in drift_derivatives.get(i, ()):
            if len(rem) + len(mon) <= degree:
                budget.tick()
                out[v, tuple(sorted(rem + mon))] += a * x
        for j, count in counts.items():
            rem = list(mon)
            rem.remove(j)
            rem = tuple(rem)
            for tail, a in drift_rows.get(j, ()):
                if len(tail) + len(rem) <= degree:
                    budget.tick()
                    out[i, tuple(sorted(tail + rem))] -= count * a * x
    return out


def lie_rank(n, drivers, drift, depth_limit, bound, budget, modulus=None, weights=None):
    # Each further adjoint removes at most one degree. Discarding degrees
    # above the remaining depth cannot change a constant at level <= depth_limit.
    limit = depth_limit
    weights = weights if weights is not None else adjoint_weights(n, drivers, drift)

    def relevant(key, remaining):
        v, tail = key
        return len(tail) <= remaining and sum(weights[i] for i in tail) - weights[v] < remaining

    rows, derivatives = defaultdict(list), defaultdict(list)
    for (v, mon), value in drift.items():
        rows[v].append((mon, value))
        for i, count in Counter(mon).items():
            m = list(mon)
            m.remove(i)
            derivatives[i].append((v, tuple(m), value * count))

    def reduce_number(value):
        return value % modulus if modulus else value

    def inverse(value):
        return pow(value, -1, modulus) if modulus else 1 / Fraction(value)

    def insert(vector, basis, key_order):
        vector = {k: q for k, a in vector.items() if (q := reduce_number(a))}
        while vector:
            budget.tick()
            key = max(vector, key=key_order)
            a = vector[key]
            if key not in basis:
                scale = inverse(a)
                vector = {k: reduce_number(q * scale) for k, q in vector.items()}
                basis[key] = vector
                return vector
            for k, q in basis[key].items():
                value = reduce_number(vector.get(k, 0) - a * q)
                if value:
                    vector[k] = value
                else:
                    vector.pop(k, None)
        return None

    def field_key(key):
        return (len(key[1]), key[0], key[1])

    # Each field is a constant linear combination of words of at most its
    # discovery depth. Reuse a basis projected to the next degree at each level.
    layer = [{(v, ()): 1} for v in sorted(drivers)]
    words = {next(iter(field)): field for field in layer}
    evaluations = {}
    for v in sorted(drivers):
        insert({v: 1}, evaluations, lambda i: i)
    for depth in range(1, limit + 1):
        if len(evaluations) == bound or not layer:
            break
        degree = limit - depth
        projected, displaced = {}, []
        for pivot, field in words.items():
            # The preceding level already discarded degrees above degree + 1.
            # Remove terms that cannot reach any constant in the residual word.
            subset = {k: v for k, v in field.items() if relevant(k, degree)}
            if pivot in subset:
                projected[pivot] = subset
            elif subset:
                displaced.append(subset)
        for subset in displaced:
            insert(subset, projected, field_key)
        words = projected
        new_layer = []
        for field in layer:
            candidate = drift_bracket(field, rows, derivatives, degree, budget)
            new = insert({k: q for k, q in candidate.items() if relevant(k, degree)}, words, field_key)
            if new:
                new_layer.append(new)
                insert({k[0]: a for k, a in new.items() if not k[1]}, evaluations, lambda i: i)
                if len(evaluations) == bound:
                    return bound
            # [g, e_i] is -partial_i g. Its sign does not affect the span.
            all_partials = defaultdict(dict)
            for (v, mon), a in field.items():
                if len(mon) <= degree + 1:
                    for i, count in Counter(mon).items():
                        if i in drivers:
                            tail = list(mon)
                            tail.remove(i)
                            all_partials[i][v, tuple(tail)] = count * a
            for derivative in all_partials.values():
                new = insert({k: q for k, q in derivative.items() if relevant(k, degree)}, words, field_key)
                if new:
                    new_layer.append(new)
                    insert({k[0]: a for k, a in new.items() if not k[1]}, evaluations, lambda i: i)
                    if len(evaluations) == bound:
                        return bound
        layer = new_layer
    return len(evaluations)


class DongRankAtRest:
    def __init__(self, case, budget):
        require_piecewise_constant(case, "DongRankAtRest")
        self.n = case["n"]
        self.snapshots = case["snapshots"]
        self.budget = budget

    def prepare(self, drivers):
        drivers = frozenset(drivers)
        cases = []
        for snap in self.snapshots:
            self.budget.tick()
            active, = activation({"snapshots": [snap]}, drivers, self.budget)
            if len(active) == len(drivers) or len(drivers) == self.n:
                cases.append(({}, len(drivers), ()))
                continue
            drift, cols = active_drift(snap, active)
            weights = adjoint_weights(self.n, drivers, drift)
            span = RationalColumnSpace(self.n, self.budget)
            span.add_columns({v: Fraction(1)} for v in sorted(drivers))
            # A coordinate with weight > n cannot occur as a constant in a
            # native word. Projecting the valid flux-span bound is therefore safe.
            bound = span.add_columns({v: a for v, a in col.items() if weights[v] <= self.n}
                                     for col in cols)
            cases.append((drift, bound, weights))
        return cases

    def _probe(self, drivers, drift, bound, weights):
        if bound == len(drivers):
            return bound
        from paper_suite.dong_series import pullback_rank
        if pullback_rank(self.n, drivers, drift, bound, self.budget, order=self.n - 1) == bound:
            return bound
        for depth in sorted({min(self.n - 1, k) for k in (2, 4, 7, 10)}):
            try:
                work = _ProbeBudget(self.budget, 35_000)
                if lie_rank(self.n, drivers, drift, depth, bound, work, PRIME, weights=weights) == bound:
                    return bound
            except ProbeLimit:
                break
        return None

    def ranks(self, drivers, prepared=None, probe_only=False, witnessed=None):
        drivers = frozenset(drivers)
        cases = self.prepare(drivers) if prepared is None else prepared
        ranks = []
        for index, (drift, bound, weights) in enumerate(cases):
            r = witnessed[index] if witnessed is not None else self._probe(drivers, drift, bound, weights)
            if r is None and not probe_only:
                r = lie_rank(self.n, drivers, drift, self.n - 1, bound, self.budget,
                             weights=weights)
            ranks.append(r)
        return ranks


class ProbeLimit(ResourceLimit):
    """Exhausted an optional positive-witness probe, never the exact calculation."""


class _ProbeBudget(Budget):
    def __init__(self, parent, operations):
        super().__init__(operations=operations)
        self.parent = parent

    def tick(self, count=1):
        self.parent.tick(count)
        self.operations += count
        if self.operations > self.limit:
            raise ProbeLimit()


def select_complete(case, method, budget, seed, checkpoint, resume=None, *, driver_budget=None):
    """Run the native stopping rule or take exactly the registered greedy steps."""
    n = case["n"]
    if method not in {"dong_origin", "dong_snapshot_extension"}:
        raise ValueError("unknown Dong baseline")
    if driver_budget is not None and (type(driver_budget) is not int or not 1 <= driver_budget <= n):
        raise ValueError("invalid fixed driver budget")
    model = average(case) if method == "dong_origin" else case
    evaluator = DongRankAtRest(model, budget)
    target = n * len(model["snapshots"])
    rng = Random(seed)
    state = resume or {"drivers": [], "history": [], "candidates": [], "native_rank": 0}
    drivers = list(state["drivers"])
    history = list(state["history"])
    for row in history:
        tied = [x["node"] for x in row["candidates"]
                if x["ranks"] is not None and sum(x["ranks"]) == row["native_rank"]]
        if rng.choice(tied) != row["selected"]:
            raise ValueError("invalid stored seed or greedy step")
    candidates = list(state["candidates"])
    if driver_budget is not None and len(drivers) > driver_budget:
        raise ValueError("resume exceeds the fixed driver budget")
    for _ in range(len(drivers), driver_budget if driver_budget is not None else n):
        if history and history[-1]["native_rank"] == target:
            if driver_budget is None:
                break
            # Adding a driver cannot reduce any already full snapshot rank.
            # All remaining nodes are exact ties under the native greedy rule.
            budget.tick()
            remaining = sorted(set(range(n)) - set(drivers))
            chosen = rng.choice(remaining)
            ranks = [n] * len(model["snapshots"])
            fixed = [dict(node=v, upper=target, ranks=ranks) for v in remaining]
            drivers = [*drivers, chosen]
            history = [*history, dict(selected=chosen, ranks=ranks, native_rank=target,
                                      candidates=fixed, proof="native_full_rank_monotonicity")]
            candidates = []
            checkpoint(dict(drivers=drivers, history=history, candidates=candidates, native_rank=target))
            continue
        known = {x["node"]: x for x in candidates}
        prepared = {}
        for v in sorted(set(range(n)) - set(drivers)):
            d = [*drivers, v]
            if v not in known or known[v]["ranks"] is None:
                prepared[v] = evaluator.prepare(d)
            if v not in known:
                bounds = [b for _, b, _ in prepared[v]]
                known[v] = dict(node=v, upper=sum(bounds), ranks=None)
        candidates = sorted(known.values(), key=lambda x: x["node"])
        best = max((sum(x["ranks"]) for x in candidates if x["ranks"] is not None), default=-1)

        def save_level():
            checkpoint({"drivers": drivers, "history": history, "candidates": candidates,
                        "native_rank": history[-1]["native_rank"] if history else 0})

        probed = {}
        for probe_only in (True, False):
            for row in sorted(candidates, key=lambda x: (-x["upper"], x["node"])):
                if row["ranks"] is not None or row["upper"] < best:
                    continue
                v = row["node"]
                ranks = evaluator.ranks([*drivers, v], prepared[v], probe_only,
                                        witnessed=probed.get(v))
                if probe_only:
                    probed[v] = ranks
                if all(r is not None for r in ranks):
                    row["ranks"] = ranks
                    best = max(best, sum(ranks))
                    save_level()
        if any(row["ranks"] is None and row["upper"] >= best for row in candidates):
            raise AssertionError("missing a competitive candidate")
        chosen = rng.choice([x["node"] for x in candidates
                             if x["ranks"] is not None and sum(x["ranks"]) == best])
        selected_ranks = known[chosen]["ranks"]
        drivers = [*drivers, chosen]
        history = [*history, {"selected": chosen, "ranks": selected_ranks,
                              "native_rank": best, "candidates": candidates}]
        candidates = []
        save_level()
    rank = history[-1]["native_rank"] if history else 0
    if driver_budget is None and rank != target:
        raise AssertionError("greedy selection should attain native full rank")
    return {"drivers": drivers, "history": history, "candidates": [], "native_rank": rank,
            "native_target": target, "point": "origin", "depth": n - 1, "native_complete": rank == target}
