"""Node descriptors on the frozen, duration-weighted switching hypergraph."""
from collections import Counter
from fractions import Fraction

import numpy as np
from scipy.sparse import csr_matrix

from e16.algebra import activation

STATIC_DEGREE = "union_hyperdegree"
FEATURES = (
    STATIC_DEGREE, "union_tail_degree", "union_head_degree", "union_net_degree", "temporal_hyperdegree",
    "hyperdegree_sd", "active_fraction", "hyperdegree_size2", "hyperdegree_size3",
    "hyperdegree_size4plus", "higher_order_share", "tail_exposure", "head_exposure",
    "single_tail_exposure", "multi_tail_exposure", "net_exposure",
    "tail_head_lag", "incident_turnover", "incident_persistence",
    "temporal_broadcast", "temporal_receive", "temporal_broadcast_net", "temporal_broadcast_ratio",
)
CLOSENESS = "temporal_closeness"
ACTIVATION_FEATURES = ("activation_closeness", "activation_reachability")


def activation_descriptors(case, budget):
    """Singleton all-tail closure through ordered, positive-duration windows.

    Weight new activations at the end of window k by t_1/t_k, where t_k is
    cumulative elapsed dwell. Both scores exclude the seed and lie in [0, 1].
    """
    n = case["n"]
    if n == 1:
        return [dict.fromkeys(ACTIVATION_FEATURES, 0.0)]
    dwells = list(map(Fraction, case["durations"]))
    elapsed = Fraction(0)
    weights = []
    for dwell in dwells:
        elapsed += dwell
        weights.append(dwells[0] / elapsed)
    rows = []
    for v in range(n):
        budget.tick()
        reached = 1
        closeness = Fraction(0)
        for weight, active in zip(weights, activation(case, {v}, budget)):
            closeness += weight * (len(active) - reached)
            reached = len(active)
        rows.append(dict(activation_closeness=round(float(closeness / (n - 1)), 12),
                         activation_reachability=round((reached - 1) / (n - 1), 12)))
    return rows


def _broadcast_receive(n, windows):
    """Row and column sums of the chronological product of (I + alpha A_k).

    A_k = tail_incidence @ head_incidence.T counts projected pairs with
    multiplicity. Factorized multiplication avoids materializing cliques.
    """
    def incidence(edges, role):
        vertices, occurrences = [], []
        for j, edge in enumerate(edges):
            vertices.extend(edge[role])
            occurrences.extend([j] * len(edge[role]))
        return csr_matrix((np.ones(len(vertices)), (vertices, occurrences)), shape=(n, len(edges)))

    ones = np.ones(n)
    factors = [(incidence(edges, "tail"), incidence(edges, "head")) for edges in windows]
    scale = 1.0
    for tail, head in factors:
        scale = max(scale, float(max(tail @ (head.T @ ones))), float(max(head @ (tail.T @ ones))))
    alpha = 0.5 / scale
    broadcast, receive = ones.copy(), ones.copy()
    for tail, head in reversed(factors):
        broadcast += alpha * (tail @ (head.T @ broadcast))
    for tail, head in factors:
        receive += alpha * (head @ (tail.T @ receive))
    return broadcast, receive


def _strict_closeness(n, windows):
    """Undirected strict paths, with at most one hyperedge per window."""
    closeness = [0.0] * n
    if n < 2:
        return closeness
    node_bits = [1 << v for v in range(n)]
    masks = [[sum(node_bits[v] for v in group) for group in groups] for groups in windows]
    for v, bit in enumerate(node_bits):
        reached = bit
        for k, window in enumerate(masks, 1):
            after = reached
            for edge in window:
                if reached & edge:
                    after |= edge
            closeness[v] += (after ^ reached).bit_count() / k
            reached = after
            if reached.bit_count() == n:
                break
        closeness[v] /= n - 1
    return closeness


def node_descriptors(case, *, closeness=False):
    n = case["n"]
    windows = case["snapshots"]
    l = len(windows)
    times = list(map(Fraction, case["durations"]))
    total_time = sum(times)
    weights = np.array([float(t / total_time) for t in times])
    midpoints = np.cumsum(weights) - weights / 2
    hyperdegree = np.zeros((l, n))
    sizes = np.zeros((3, l, n))
    tail = np.zeros((l, n))
    single_tail = np.zeros((l, n))
    multi_tail = np.zeros((l, n))
    head = np.zeros((l, n))
    union_tail, union_head = [set() for _ in range(n)], [set() for _ in range(n)]
    counts = [Counter() for _ in range(n)]
    previous = [set() for _ in range(n)]
    turnover = [[] for _ in range(n)]
    group_windows = []
    for k, edges in enumerate(windows):
        groups = set()
        current = [set() for _ in range(n)]
        for e in edges:
            t, h = tuple(e["tail"]), tuple(e["head"])
            group = tuple(sorted(set(t) | set(h)))
            groups.add(group)
            members = list(group)
            hyperdegree[k, members] += 1
            if len(group) >= 2:
                sizes[min(len(group), 4) - 2, k, members] += 1
            tail[k, list(t)] += 1
            outgoing = single_tail if len(t) == 1 else multi_tail
            outgoing[k, list(t)] += 1
            head[k, list(h)] += 1
            for v in t:
                union_tail[v].add((t, h))
            for v in h:
                union_head[v].add((t, h))
        for group in groups:
            for v in group:
                current[v].add(group)
        for v in range(n):
            counts[v].update(current[v])
            if k and (previous[v] or current[v]):
                turnover[v].append(1 - len(previous[v] & current[v]) / len(previous[v] | current[v]))
        previous = current
        if closeness:
            group_windows.append(groups)

    degree = weights @ hyperdegree
    by_size = sizes.transpose(0, 2, 1) @ weights
    sd = np.sqrt(weights @ (hyperdegree - degree) ** 2)
    active = weights @ (hyperdegree > 0)
    tail_mean, head_mean = weights @ tail, weights @ head
    single_mean, multi_mean = weights @ single_tail, weights @ multi_tail
    tail_time = (weights * midpoints) @ tail
    head_time = (weights * midpoints) @ head
    broadcast, receive = _broadcast_receive(n, windows)
    rows = []
    for v in range(n):
        rows.append(dict(
            union_hyperdegree=len(counts[v]), union_tail_degree=len(union_tail[v]),
            union_head_degree=len(union_head[v]), union_net_degree=len(union_tail[v]) - len(union_head[v]),
            temporal_hyperdegree=degree[v],
            hyperdegree_sd=sd[v], active_fraction=active[v],
            hyperdegree_size2=by_size[0, v], hyperdegree_size3=by_size[1, v],
            hyperdegree_size4plus=by_size[2, v],
            higher_order_share=(sum(by_size[1:, v]) / degree[v] if degree[v] else None),
            tail_exposure=tail_mean[v], head_exposure=head_mean[v],
            single_tail_exposure=single_mean[v], multi_tail_exposure=multi_mean[v],
            net_exposure=tail_mean[v] - head_mean[v],
            tail_head_lag=(head_time[v] / head_mean[v] - tail_time[v] / tail_mean[v]
                           if tail_mean[v] and head_mean[v] else None),
            incident_turnover=(sum(turnover[v]) / len(turnover[v]) if turnover[v] else None),
            incident_persistence=(sum(c > 1 for c in counts[v].values()) / len(counts[v])
                                  if counts[v] else None),
            temporal_broadcast=broadcast[v], temporal_receive=receive[v],
            temporal_broadcast_net=broadcast[v] - receive[v], temporal_broadcast_ratio=broadcast[v] / receive[v],
        ))
    if closeness:
        for row, value in zip(rows, _strict_closeness(n, group_windows)):
            row[CLOSENESS] = value
    # Numerical accumulation can differ for mathematically tied descriptors.
    # Canonicalizing precision keeps equivalent rankings and cutoffs tied.
    return [{k: round(float(x), 12) if isinstance(x, np.floating) else x for k, x in row.items()}
            for row in rows]
