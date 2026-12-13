"""Descriptors on frozen models, with identical references and window permutations."""
from fractions import Fraction
from itertools import permutations
from math import ceil, factorial
from random import Random

from e16.algebra import mandatory
from e16.design import reorder
from e16.model import Budget, ResourceLimit, seed_for
from e16.story_networks import average
from paper_suite.temporal_metrics import PrefixSpanMetric


def _is_dag(edges):
    adj, indeg = {}, {}
    for u, v in edges:
        if u == v:
            return False
        adj.setdefault(u, set())
        adj.setdefault(v, set())
        indeg.setdefault(u, 0)
        indeg.setdefault(v, 0)
        if v not in adj[u]:
            adj[u].add(v)
            indeg[v] += 1
    queue = [v for v, d in indeg.items() if d == 0]
    visited = 0
    while queue:
        u = queue.pop()
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    return visited == len(indeg)


def realized_topology(case):
    """Count cycles in each tail-to-head directed projection (pure Python)."""
    if case is None:
        return {"cyclic_windows": None, "multitail_edges": None, "topology": "unavailable"}
    cyclic = sum(not _is_dag((u, v) for e in window for u in e["tail"] for v in e["head"])
                 for window in case["snapshots"])
    multi = sum(len(e["tail"]) > 1 for window in case["snapshots"] for e in window)
    return {"cyclic_windows": cyclic, "multitail_edges": multi,
            "topology": "cyclic" if cyclic else "acyclic"}


class OrderFeatures:
    """Compute append-one prefix-span contributions and permutation contrasts."""

    def __init__(self, case, seed, seconds, permutation_samples):
        self.case = case
        self.seed = seed
        self.budget = Budget(seconds=seconds)
        self.forward = tuple(range(len(case["snapshots"])))
        self.reverse = tuple(reversed(self.forward))
        # Use all labeled permutations for the four-window design. The optional
        # sample count only applies when supplied and strictly below the population.
        count = factorial(len(self.forward))
        if permutation_samples == 0 and len(self.forward) > 4:
            raise ValueError("use an explicit permutation sample for more than four windows")
        if permutation_samples == 0 or count <= permutation_samples:
            self.orders = list(permutations(self.forward))
        else:
            rng = Random(seed_for(seed, "paired_toap_order_v1"))
            sampled = set()
            while len(sampled) < permutation_samples:
                sampled.add(tuple(rng.sample(self.forward, len(self.forward))))
            self.orders = sorted(sampled)
        self.exhaustive = len(self.orders) == count
        self.metrics = {}
        self.must = mandatory(case)
        self.optional = sorted(set(range(case["n"])) - self.must)

    def metric(self, mode):
        if mode not in self.metrics:
            if mode == "static":
                model = average(self.case)
            elif mode == self.forward:
                model = self.case
            else:
                model = reorder(self.case, list(mode))
            # Keep memory bounded over the permutation population. This changes
            # only reuse of exact arithmetic, never the computed contributions.
            self.metrics[mode] = PrefixSpanMetric(model, self.budget, cache_size=64)
        return self.metrics[mode]

    def pair(self, reference, v, w):
        def diff(mode):
            m = self.metric(mode)
            return tuple(a - b for a, b in zip(m.parts(reference, v), m.parts(reference, w)))

        actual = {m: diff(key) for m, key in (("static", "static"),
                                             ("forward", self.forward), ("reverse", self.reverse))}
        known = {self.forward: actual["forward"], self.reverse: actual["reverse"]}
        result = {mode: dict(zip(("thac", "direct", "unlock"), map(str, values)))
                  for mode, values in actual.items()}
        try:
            mean = sum((known[order][0] if order in known else diff(order)[0] for order in self.orders),
                       Fraction()) / len(self.orders)
        except ResourceLimit:
            return result
        for mode in ("forward", "reverse"):
            result[mode]["toap"] = str(actual[mode][0] - mean)
        return result

    def node_thac(self, draws):
        if type(draws) is not int or draws < 1:
            raise ValueError("THAC draws must be a positive integer")
        if not self.optional:
            return []
        k = min(ceil(Fraction(len(self.optional), 4)), len(self.optional) - 1)
        rng = Random(seed_for(self.seed, "paired_node_thac_v1"))
        orders = [rng.sample(self.optional, len(self.optional)) for _ in range(draws)]
        result = []
        for node in self.optional:
            refs = [self.must | set([x for x in order if x != node][:k]) for order in orders]
            values = {}
            for label, mode in (("static", "static"), ("forward", self.forward), ("reverse", self.reverse)):
                m = self.metric(mode)
                values[f"thac_{label}"] = str(sum((m.parts(d, node)[0] for d in refs), Fraction()) / draws)
            result.append(dict(node=node, reference_draws=draws, reference_size=len(self.must) + k, **values))
        return result

    def thac_draws(self, draws, mode=None):
        """Yield complete paired draws of THAC on the same coupled reference design.

        Using the identical RNG stream (`paired_node_thac_v1`) and coupled permutations
        for `mode=self.forward` (switching Lambda_sw) and `mode="static"` (time-averaged
        Lambda_avg) holds the reference sets fixed across the two selectors.
        """
        if type(draws) is not int or draws < 1:
            raise ValueError("THAC draws must be a positive integer")
        if not self.optional:
            return
        k = min(ceil(Fraction(len(self.optional), 4)), len(self.optional) - 1)
        rng = Random(seed_for(self.seed, "paired_node_thac_v1"))
        metric = self.metric(self.forward if mode is None else mode)
        for _ in range(draws):
            self.budget.tick()
            order = rng.sample(self.optional, len(self.optional))
            chosen = set(order[:k])
            base = self.must | chosen
            exchange = base | {order[k]}
            base_score, exchange_score = metric.value(base), metric.value(exchange)
            scores = {}
            for node in self.optional:
                self.budget.tick()
                if node in chosen:
                    scores[node] = exchange_score - metric.value(exchange - {node})
                else:
                    scores[node] = metric.value(base | {node}) - base_score
            yield scores

    def forward_thac_draws(self, draws):
        """Yield complete paired draws of forward (switching) THAC."""
        yield from self.thac_draws(draws, mode=self.forward)

    def static_thac_draws(self, draws):
        """Yield complete paired draws of time-averaged THAC (Lambda_avg)."""
        yield from self.thac_draws(draws, mode="static")
