"""Positive modular witnesses for Dong's finite adjoint sequence."""
from random import Random

import numpy as np

PRIME = 65521


def pullback_rank(n, drivers, drift, bound, budget, order=None):
    """Span of adjoints of f + B u at zero, for a few constant input directions.

    For constant u, the pullback of a coordinate input field along the flow
    of f+B u is K(t)e_i, with K=(D_x flow)^{-1}. Each Taylor coefficient
    through n-1 is a combination of words in Dong's recursion. Thus this
    prime-modulus calculation only provides lower rank witnesses.
    """
    vertices = sorted(set(drivers) | {v for v, _ in drift} |
                      {v for _, w in drift for v in w})
    idx = {v: i for i, v in enumerate(vertices)}
    m = len(idx)
    drivers = [idx[v] for v in sorted(drivers)]
    if any(not mon for _, mon in drift):
        raise ValueError("the at-rest probe requires a zero drift at the origin")
    if not drivers:
        return 0
    if order is not None and order < 0:
        raise ValueError("negative probe depth")
    order = min(n - 1 if order is None else order, n - 1, PRIME - 1)
    # Guard the int64 convolutions and indexed sums before any dense arithmetic.
    if max(m, order + 1, 2 * len(drift)) * (PRIME - 1)**2 >= 2**63:
        return len(drivers)

    linear = np.zeros((m, m), dtype=np.int64)
    quad = []
    high = []
    for (v, mon), a in drift.items():
        if len(mon) == 1:
            linear[idx[v], idx[mon[0]]] = a % PRIME
        elif len(mon) == 2:
            quad.append((idx[v], idx[mon[0]], idx[mon[1]], a % PRIME))
        else:
            high.append((idx[v], tuple(idx[x] for x in mon), a % PRIME))
    if quad:
        head, t1, t2, weight = np.array(quad, dtype=np.int64).T
    pivots = {}

    def insert(v):
        v = v.copy()
        for i, col in pivots.items():
            if v[i]:
                v = (v - v[i] * col) % PRIME
        nz = np.flatnonzero(v)
        if len(nz):
            i = int(nz[0])
            pivots[i] = v * pow(int(v[i]), -1, PRIME) % PRIME

    rng = Random(41)
    for trial in range(2):
        x = np.zeros((order + 1, m), dtype=np.int64)
        jac = np.zeros((order, m, m), dtype=np.int64)
        inverse = np.zeros((order + 1, m, m), dtype=np.int64)
        inverse[0] = np.eye(m, dtype=np.int64)
        for v in drivers:
            insert(inverse[0, :, v])
        if len(pivots) == bound:
            return bound
        inputs = [1 if trial == 0 else rng.randrange(1, PRIME) for _ in drivers]
        for k in range(order):
            budget.tick(m)
            rate = linear @ x[k] % PRIME
            if k == 0:
                rate[drivers] = inputs
                jac[k] = linear
            else:
                if quad:
                    y = (x[:k+1, t1] * x[k::-1, t2]).sum(axis=0) % PRIME
                    np.add.at(rate, head, y * weight)
                    np.add.at(jac[k], (head, t1), weight * x[k, t2])
                    np.add.at(jac[k], (head, t2), weight * x[k, t1])
                if high and k >= 2:
                    series = {(): np.array([1], dtype=np.int64)}

                    def polynomial(tail):
                        if tail not in series:
                            budget.tick()
                            series[tail] = np.convolve(polynomial(tail[:-1]), x[:k+1, tail[-1]])[:k+1] % PRIME
                        return series[tail]

                    def coefficient(tail):
                        poly = polynomial(tail)
                        return int(poly[k]) if k < len(poly) else 0

                    for v, tail, a in high:
                        if len(tail) > k + 1:
                            continue
                        rate[v] = (int(rate[v]) + a * coefficient(tail)) % PRIME
                        for j, i in enumerate(tail):
                            value = a * coefficient(tail[:j] + tail[j+1:])
                            jac[k, v, i] = (int(jac[k, v, i]) + value) % PRIME
                jac[k] %= PRIME
            div = pow(k + 1, -1, PRIME)
            x[k+1] = (rate % PRIME) * div % PRIME
            # Divide the matrix products modulo p before summing them.
            step = ((inverse[:k+1] @ jac[k::-1]) % PRIME).sum(axis=0) % PRIME
            inverse[k+1] = (-step * div) % PRIME
            for v in drivers:
                insert(inverse[k+1, :, v])
            if len(pivots) == bound:
                return bound
    return len(pivots)
