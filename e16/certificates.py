"""Sufficient rank verifications aligned with Manuscript v17."""
from __future__ import annotations
import itertools
import os
import time
from contextlib import contextmanager
from fractions import Fraction as Q
import numpy as np
import scipy.linalg as la
import sympy as sp
from .model import Budget, ResourceLimit, dynamic_hash, amplitudes, require_piecewise_constant
from .verified_interval import Iv, expm_and_int_iv, neumann_worst
from . import exact_endpoint as ep
from .nonlinear import enclose_endpoint


def pulse_diagnostics(matrix, lengths):
    """Numerical diagnostics only; never used as a rank certificate or energy optimum."""
    try:
        M = np.asarray(matrix, float)
        if M.shape[1] != len(lengths):
            raise ValueError("pulse normalization shape mismatch")
        normalized = M / np.sqrt(np.asarray([float(Q(t)) for t in lengths]))[None, :]
        values = la.svdvals(normalized)
        if not np.all(np.isfinite(values)):
            raise ValueError("nonfinite diagnostic")
        return {"singular_values": values.tolist(),
                "sigma_min_full_row_space": float(values[-1]) if M.shape[1] >= M.shape[0] and len(values) else 0.,
                "normalization": "unit_L2_norm_piecewise_constant_input_basis",
                "state_units": "case_coordinates", "scope": "finite_template_midpoint_diagnostic_only"}
    except (OverflowError, ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
        return {"unavailable": str(e), "scope": "diagnostic_failure_does_not_invalidate_exact_certificate"}


def _scale_columns_pow2(lo, hi, exps):
    """Outward-rounded column scaling by exact powers of two 2**(-exps[j])."""
    lo_arr = np.asarray(lo, float)
    hi_arr = np.asarray(hi, float)
    if lo_arr.ndim != 2 or hi_arr.shape != lo_arr.shape:
        raise ValueError("column scaling requires 2D interval matrices")
    if not isinstance(exps, (list, tuple)) or len(exps) != lo_arr.shape[1] or any(type(e) is not int for e in exps):
        raise ValueError("column_scale_exponents must be an integer sequence matching column count")
    if any(abs(e) > 1020 for e in exps):
        raise ValueError("column scale exponent out of binary64 range")
    shift = np.asarray([-e for e in exps], dtype=np.int64)[None, :]
    s_lo = np.ldexp(lo_arr, shift)
    s_hi = np.ldexp(hi_arr, shift)
    if not (np.all(np.isfinite(s_lo)) and np.all(np.isfinite(s_hi))):
        raise OverflowError("nonfinite column-scaled interval")
    tiny = np.finfo(float).tiny
    sub_lo = (lo_arr != 0.0) & (np.abs(s_lo) < tiny)
    sub_hi = (hi_arr != 0.0) & (np.abs(s_hi) < tiny)
    if np.any(sub_lo):
        s_lo = np.where(sub_lo, np.nextafter(s_lo, -np.inf), s_lo)
    if np.any(sub_hi):
        s_hi = np.where(sub_hi, np.nextafter(s_hi, np.inf), s_hi)
    return s_lo, s_hi


def select_minor(lo, hi, budget=None):
    budget = budget or Budget()
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    if lo.shape != hi.shape or lo.ndim != 2:
        raise ValueError("matrix box required")
    if not lo.size:
        return {"rank_lower": 0}
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ResourceLimit("nonfinite_candidate_matrix")
    col_max = np.maximum(np.max(np.abs(lo), axis=0), np.max(np.abs(hi), axis=0))
    exps = [max(-900, min(900, int(np.frexp(float(m))[1]))) if m > 0.0 else 0 for m in col_max]
    s_lo, s_hi = _scale_columns_pow2(lo, hi, exps)
    mid = s_lo / 2 + s_hi / 2
    if not np.all(np.isfinite(mid)):
        raise ResourceLimit("nonfinite_candidate_matrix")
    _, _, columns = la.qr(mid, mode="economic", pivoting=True)
    for r in range(min(mid.shape), 0, -1):
        budget.tick()
        cols = list(map(int, columns[:r]))
        _, _, rows = la.qr(mid[:, cols].T, mode="economic", pivoting=True)
        rows = list(map(int, rows[:r]))
        M = mid[np.ix_(rows, cols)]
        try:
            R = np.linalg.inv(M)
        except np.linalg.LinAlgError:
            continue
        a = s_lo[np.ix_(rows, cols)]
        b = s_hi[np.ix_(rows, cols)]
        residual = neumann_worst(R, a, b)
        if residual < 1:
            return {"rank_lower": r, "rows": rows, "columns": cols, "matrix_lo": a.tolist(),
                    "matrix_hi": b.tolist(), "preconditioner": R.tolist(),
                    "column_scale_exponents": [exps[c] for c in cols],
                    "neumann_upper": residual, "rounding": "outward_binary64_rump_higham"}
    return {"rank_lower": 0, "reason": "no_verified_nonsingular_minor"}


from functools import lru_cache

@lru_cache(maxsize=32)
def _cached_exponential(matrix, h):
    # Exact rational matrix and dwell as key; interval boxes are only read by callers.
    return expm_and_int_iv(np.asarray(matrix, dtype=object), h)


def pulse_matrix(matrices, durations, active_cols, pieces, budget=None):
    """Build outward-rounded pulse-response matrix C_pulse on the given state block."""
    budget = budget or Budget()
    d_row = len(matrices[0]) if matrices else 0
    m = len(active_cols)
    count = len(matrices) * pieces * m
    lo = np.zeros((d_row, count))
    hi = np.zeros((d_row, count))
    if d_row == 0 or m == 0:
        return Iv(lo, hi)
    col = 0
    for A, t in zip(matrices, durations):
        h = Q(t) / pieces
        budget.tick()
        E, I = _cached_exponential(tuple(tuple(row) for row in A),h)
        budget.tick()
        for _ in range(pieces):
            budget.tick()
            if col:
                prev_lo, prev_hi = lo[:, :col], hi[:, :col]
                col_max = np.maximum(np.max(np.abs(prev_lo), axis=0), np.max(np.abs(prev_hi), axis=0))
                if np.any(col_max > 2.0 ** 256):
                    shifts = [max(0, min(900, int(np.frexp(float(v))[1]))) if v > 2.0 ** 256 else 0 for v in col_max]
                    prev_lo, prev_hi = _scale_columns_pow2(prev_lo, prev_hi, shifts)
                previous = E.mul(Iv(prev_lo, prev_hi))
                lo[:, :col], hi[:, :col] = previous.lo, previous.hi
            lo[:, col:col + m] = I.lo[:, active_cols]
            hi[:, col:col + m] = I.hi[:, active_cols]
            col += m
    return Iv(lo, hi)


def _clamp_coefficients(R_tuple, clamp_values):
    if clamp_values is None:
        c_map = {v: Q(1) for v in R_tuple}
    elif isinstance(clamp_values, dict):
        c_map = {int(k): Q(str(v)) for k, v in clamp_values.items()}
        if len(c_map) != len(clamp_values) or set(c_map) != set(R_tuple):
            raise ValueError("clamp_values keys must match R")
    else:
        if len(clamp_values) != len(R_tuple):
            raise ValueError("clamp_values length must match R")
        c_map = {v: Q(str(val)) for v, val in zip(R_tuple, clamp_values)}
    if any(val == 0 for val in c_map.values()):
        raise ValueError("clamp_values must be nonzero")
    return c_map


def _merge_snapshots(case):
    """Exact Fraction summation of duplicate (tail, head) hyperedges per snapshot."""
    merged = []
    for snap in case["snapshots"]:
        acc = {}
        for e in snap:
            key = (tuple(e["tail"]), tuple(e["head"]))
            acc[key] = acc.get(key, Q(0)) + Q(e["gain"])
        merged.append(tuple((frozenset(t), h, g) for (t, h), g in acc.items()))
    return tuple(merged)


def reference_matrices(case, R=(), suffix=0, feedback=False, clamp_values=None, *, _merged=None):
    require_piecewise_constant(case, "certificates.reference_matrices")
    n = case["n"]
    D = set(case["drivers"])
    R_tuple = tuple(R)
    R_set = set(R_tuple)
    if type(suffix) is not int or not 0 <= suffix < len(case["snapshots"]):
        raise ValueError("invalid suffix")
    if any(type(v) is not int for v in R_tuple) or len(R_set) != len(R_tuple):
        raise ValueError("clamped nodes must be distinct integer coordinates")
    if not R_set <= D:
        raise ValueError("clamped nodes must be driven")
    c_map = _clamp_coefficients(R_tuple, clamp_values)
    snaps = _merge_snapshots(case) if _merged is None else _merged
    for snap in snaps[suffix:]:
        for tail, head, _ in snap:
            if tail <= R_set and not set(head) <= D:
                raise ValueError("unsafe_clamping_reference")
    matrices = []
    for snap in snaps[suffix:]:
        A = [[Q(0)] * n for _ in range(n)]
        for tail, head, gain in snap:
            outside = tail - R_set
            if not outside:
                for i in head:
                    if feedback and i in D:
                        continue
                    for j in tail:
                        prod = gain
                        for u in tail:
                            if u != j:
                                prod *= c_map[u]
                        A[i][j] += prod
            elif len(outside) == 1:
                j = next(iter(outside))
                prod = gain
                for u in tail & R_set:
                    prod *= c_map[u]
                for i in head:
                    if feedback and i in D:
                        continue
                    A[i][j] += prod
        matrices.append(A)
    return matrices


def _reduce_to_Z(matrices, n, drivers, R):
    """Extract the |Z| x |Z| reduced block (A_k^{D_0}, B_Z) on Z = V minus D_0 (v17 Appendix A)."""
    R_set = set(R)
    Z = [v for v in range(n) if v not in R_set]
    z_idx = {v: i for i, v in enumerate(Z)}
    active_cols = [z_idx[v] for v in drivers if v not in R_set]
    reduced = [[[A[i][j] for j in Z] for i in Z] for A in matrices]
    return reduced, Z, active_cols


def within_window_kalman_rank(matrices, active_cols, budget=None):
    """Exact rational max_k rank K_k (or max_{k>=k_0} rank K_k^{D_0}) via sparse elimination."""
    from .algebra import RationalColumnSpace
    budget = budget or Budget()
    if not matrices or not active_cols:
        return 0, None
    d_row = len(matrices[0])
    if d_row == 0:
        return 0, None
    best_rank = len(active_cols)
    best_win = 0
    for k, A_list in enumerate(matrices):
        budget.tick()
        entries = {(i, j): sp.Rational(A_list[i][j].numerator, A_list[i][j].denominator)
                   for i in range(d_row) for j in range(d_row) if A_list[i][j] != 0}
        if not entries:
            continue
        A = sp.SparseMatrix(d_row, d_row, entries)
        frontier = sp.SparseMatrix(d_row, len(active_cols), {(c, j): 1 for j, c in enumerate(active_cols)})
        space = RationalColumnSpace(d_row, budget)
        old = set()
        rank = space.add(frontier)
        for _ in range(d_row - 1):
            if rank >= d_row:
                break
            budget.tick()
            new_cols = [col for pivot, col in space.basis.items() if pivot not in old]
            if not new_cols:
                break
            old = set(space.basis)
            fresh = sp.SparseMatrix(d_row, len(new_cols),
                                    {(i, j): v for j, col in enumerate(new_cols) for i, v in col.items()})
            frontier = A * fresh
            if not frontier.nnz():
                break
            enlarged = space.add(frontier)
            if enlarged == rank:
                break
            rank = enlarged
        if rank > best_rank:
            best_rank = rank
            best_win = k
            if best_rank == d_row:
                break
    return best_rank, best_win


def certify_within_window_kalman(case, budget=None, R=(), suffix=0, clamp_values=None, *, _matrices=None):
    """Exact rational within-window Kalman lower bound (v17 eqs. (17), (19) & Appendix A)."""
    require_piecewise_constant(case, "certificates.certify_within_window_kalman")
    budget = budget or Budget()
    R = tuple(R)
    matrices = _matrices if _matrices is not None else reference_matrices(case, R, suffix, bool(R), clamp_values=clamp_values)
    if R:
        reduced, Z, active_cols = _reduce_to_Z(matrices, case["n"], case["drivers"], R)
        r_z, best_win = within_window_kalman_rank(reduced, active_cols, budget)
        total_rank = len(R) + r_z
    else:
        r_z, best_win = within_window_kalman_rank(matrices, case["drivers"], budget)
        total_rank = r_z
    cert = {
        "kind": "within_window_kalman",
        "case_sha256": dynamic_hash(case),
        "rank_lower": total_rank,
        "R": list(R),
        "suffix": suffix,
        "best_window_offset": best_win,
        "full_state_n": case["n"],
        "scope": "fixed_duration_dimension_lower_bound",
    }
    if clamp_values is not None:
        values = _clamp_coefficients(R, clamp_values)
        cert["clamp_values"] = [str(values[v]) for v in R]
    return cert


def certify_linear_reference(case, pieces, budget=None, R=(), suffix=0, clamp_values=None, *, _matrices=None):
    require_piecewise_constant(case, "certificates.certify_linear_reference")
    budget = budget or Budget()
    durations = list(case["durations"][suffix:])
    R = tuple(R)
    matrices = _matrices if _matrices is not None else reference_matrices(case, R, suffix, bool(R), clamp_values=clamp_values)
    epsilon = Q(0)
    if R:
        epsilon = Q(durations[0]) / (pieces + 1)
        durations[0] = str(Q(durations[0]) - epsilon)
        reduced, Z, active_cols = _reduce_to_Z(matrices, case["n"], case["drivers"], R)
        C = pulse_matrix(reduced, durations, active_cols, pieces, budget)
        cert = select_minor(C.lo, C.hi, budget)
        cert["rank_lower_Z"] = cert["rank_lower"]
        cert["rank_lower"] = len(R) + cert["rank_lower_Z"]
        cert["reduced_Z"] = True
        cert["Z_nodes"] = Z
        diag_len = [Q(t) / pieces for t in durations for _ in range(pieces) for _ in active_cols]
    else:
        C = pulse_matrix(matrices, durations, case["drivers"], pieces, budget)
        cert = select_minor(C.lo, C.hi, budget)
        cert["reduced_Z"] = False
        diag_len = [Q(t) / pieces for t in durations for _ in range(pieces) for _ in case["drivers"]]
    cert.update(kind="suffix_clamping" if R else "zero_reference",
                case_sha256=dynamic_hash(case), R=list(R), suffix=suffix, pieces=pieces,
                ramp_epsilon=str(epsilon), full_state_n=case["n"],
                active_durations=list(map(str, durations)), scope="fixed_duration_dimension_lower_bound")
    if clamp_values is not None:
        values = _clamp_coefficients(R, clamp_values)
        cert["clamp_values"] = [str(values[v]) for v in R]
    if C.lo.size:
        cert["diagnostics"] = pulse_diagnostics(C.lo / 2 + C.hi / 2, diag_len)
        if R:
            cert["diagnostics"]["input_scope"] = "feedback_transformed_variational_input_not_physical_minimum_energy"
    return cert


def certify_dag(case, witness, limits, budget=None):
    require_piecewise_constant(case, "certificates.certify_dag")
    budget = budget or Budget()
    budget.tick()
    statistics = {}
    arithmetic = ep.Budget(**limits, deadline=budget)
    x, J, operations = ep._flow(case, witness, statistics=statistics, arithmetic=arithmetic)
    r, rows, cols, det = ep.rank_and_minor(J, arithmetic)
    operations=arithmetic.operations
    budget.tick(operations)
    statistics.update(rational_operations=operations, observed_coefficient_bits=arithmetic.observed_coefficient_bits)
    linear = all(len(e["tail"]) == 1 for s in case["snapshots"] for e in s)
    uniform = all(len(w) >= case["n"] and len({Q(s["length"]) for s in w}) == 1 for w in witness)
    result = {"kind": "exact_dag_endpoint", "case_sha256": dynamic_hash(case), "rank_lower": r,
              "dimension_exact": linear and uniform, "witness": witness,
              "terminal_state": [str(v) for v in x], "terminal_jacobian": [[str(v) for v in row] for row in J],
              "rows": rows, "columns": cols, "minor_determinant": str(det), "operations": operations,
              "limits": limits, "scope": "fixed_duration_exact_dimension" if linear and uniform else
              "fixed_duration_dimension_lower_bound"}
    result["diagnostics"] = pulse_diagnostics(J, [s["length"] for w in witness for s in w for _ in case["drivers"]])
    result["arithmetic_statistics"] = statistics
    return result


def static_linear_zero(case, budget):
    """Exact single-window special case of the zero-equilibrium bound."""
    from .algebra import RationalColumnSpace
    if len(case["snapshots"]) != 1:
        raise ValueError("static certificate requires one window")
    n, drivers = case["n"], case["drivers"]
    A = sp.MutableSparseMatrix.zeros(n, n)
    for edge in case["snapshots"][0]:
        if len(edge["tail"]) != 1 or "gain_polynomial" in edge:
            raise ValueError("static linear coefficients required")
        for head in edge["head"]:
            A[head, edge["tail"][0]] += sp.Rational(edge["gain"])
    power = sp.SparseMatrix(n, len(drivers), {(d, j): 1 for j, d in enumerate(drivers)})
    space = RationalColumnSpace(n,budget)
    rank = space.add(power)
    level = 0
    while level < n - 1 and rank < n:
        budget.tick()
        power = A * power
        level += 1
        if not power.nnz():
            break
        enlarged = space.add(power)
        if enlarged == rank:
            break
        rank = enlarged
    return dict(kind="static_linear_zero", case_sha256=dynamic_hash(case),
                rank_lower=rank, dimension_exact=True, last_power=level,
                scope="fixed_duration_exact_dimension")


def is_static_quadratic(case):
    return (len(case["snapshots"]) == 1 and bool(case["snapshots"][0])
            and all(len(e["tail"]) == 2 and "gain_polynomial" not in e
                    for e in case["snapshots"][0]))


def static_quadratic_span(case, budget):
    """Exact constant-field closure for one homogeneous quadratic snapshot.

    The double bracket with constant fields u and v is the constant
    Hessian direction D²f(u,v). At convergence the resulting span is
    invariant under f and the inputs. Together these give equality of
    the fixed-time accessible dimension and the span dimension.
    """
    from .algebra import RationalColumnSpace
    if not is_static_quadratic(case):
        raise ValueError("static homogeneous quadratic dynamics required")
    n = case["n"]
    edges = [(e["tail"], e["head"], sp.Rational(e["gain"])) for e in case["snapshots"][0]]
    space = RationalColumnSpace(n, budget)
    space.add_columns({d: sp.Integer(1)} for d in case["drivers"])
    processed = 0
    while processed < space.rank < n:
        basis = tuple(space.basis.values())

        def directions():
            for i in range(processed, len(basis)):
                u = basis[i]
                for v in basis[:i + 1]:
                    column = {}
                    for (a, b), heads, gain in edges:
                        budget.tick()
                        flux = gain * (u.get(a, 0) * v.get(b, 0) + u.get(b, 0) * v.get(a, 0))
                        if flux:
                            for h in heads:
                                column[h] = column.get(h, 0) + flux
                    yield {h: value for h, value in column.items() if value}

        space.add_columns(directions())
        processed = len(basis)
    return dict(kind="static_quadratic_span", case_sha256=dynamic_hash(case),
                rank_lower=space.rank, dimension_exact=True,
                scope="fixed_duration_exact_dimension")


def certify_general(case, witness, options, budget=None):
    require_piecewise_constant(case, "certificates.certify_general")
    box = enclose_endpoint(case, witness, budget=budget, **options)
    cert = select_minor(box["jacobian_lo"], box["jacobian_hi"], budget)
    cert.update(kind="validated_full_nonlinear_endpoint", case_sha256=dynamic_hash(case),
                witness=witness, integrator=options, endpoint=box,
                scope="fixed_duration_dimension_lower_bound", full_state_n=case["n"])
    midpoint = np.asarray(box["jacobian_lo"]) / 2 + np.asarray(box["jacobian_hi"]) / 2
    cert["diagnostics"] = pulse_diagnostics(midpoint, [s["length"] for w in witness for s in w for _ in case["drivers"]])
    return cert


def evaluate_lower(case, config, budget=None, on_certificate=None, target_upper=None):
    require_piecewise_constant(case, "certificates.evaluate_lower")
    budget = budget or Budget()
    n = case["n"]
    D = case["drivers"]
    lower = len(D)
    certs = [{"kind": "direct_coordinate_inputs", "rank_lower": lower,
              "case_sha256": dynamic_hash(case), "scope": "fixed_duration_dimension_lower_bound"}]
    failures = []
    finished = False
    target = n if target_upper is None else target_upper

    def record(c):
        nonlocal lower, finished
        certs.append(c)
        lower = max(lower, c["rank_lower"])
        finished = finished or c.get("dimension_exact", False) or lower >= target
        if on_certificate:
            on_certificate(lower, c)

    traced = bool(os.environ.get('E16_V37_LEDGER'))
    case_hash = dynamic_hash(case) if traced else None

    @contextmanager
    def measure(name):
        if not traced:
            yield None
            return
        from .v37_search import event
        started = time.monotonic()
        before = lower
        first_failure = len(failures)
        details = {}
        try:
            yield details
        except ResourceLimit as exc:
            details.update(status='resource_limit', error=str(exc))
            raise
        finally:
            new_failures = failures[first_failure:]
            status = details.pop('status', 'rank_gained' if lower > before else
                                 'inconclusive' if new_failures else 'no_rank_gain')
            event('certificate_module', method=name, case_sha256=case_hash, drivers=list(D),
                  rank_before=before, rank_after=lower, target=target, status=status,
                  failures=new_failures, elapsed_seconds=time.monotonic()-started, **details)

    merged_snaps = _merge_snapshots(case)

    def zero(local):
        if config.get("exact_static_quadratic", False) and is_static_quadratic(case):
            record(static_quadratic_span(case, local))
            return
        if (config.get("exact_static_linear", False) and len(case["snapshots"]) == 1 and
                all(len(e["tail"]) == 1 for e in case["snapshots"][0])):
            record(static_linear_zero(case, local))
            return
        if not any(len(t) == 1 for snap in merged_snaps for t, _, _ in snap):
            return
        zero_mats = reference_matrices(case, (), 0, False, _merged=merged_snaps)
        # Exact rational within-window Kalman lower bound (v17 eq. (17) & Appendix A).
        record(certify_within_window_kalman(case, local, _matrices=zero_mats))
        if lower == n or finished:
            return
        for pieces in config["pieces"]:
            local.tick()
            record(certify_linear_reference(case, pieces, local, _matrices=zero_mats))
            if lower == n or finished:
                return

    def trials(piece_counts):
        for scale in config["amplitude_scales"]:
            for pattern in config["patterns"]:
                for pieces in piece_counts:
                    for label, w in amplitudes(case, pieces, [pattern], config["seed"], [scale]):
                        yield label, w

    def dag(local):
        for s in case["snapshots"]:
            ep.snapshot_order(s, n)
        ps = sorted(set(config["pieces"] + ([n] if all(len(e["tail"]) == 1 for s in case["snapshots"] for e in s) else [])))
        if config.get("modular_dag_first",False):
            from .proof_extensions import dag_modular
            for pattern,w in trials(ps[:2]):
                local.tick()
                try: record(dag_modular(case,w,local,min(1024,config["exact_limits"]["max_degree"])))
                except (ResourceLimit,ValueError,OverflowError): break
                if finished:return
            return
        for pattern, w in trials(ps):
            local.tick()
            try:
                c = certify_dag(case, w, config["exact_limits"], local)
                c["pattern"] = pattern
                record(c)
            except ep.EndpointResourceLimit as e:
                failures.append({"module": "dag", "status": "resource_exit", "error": str(e)})
            if lower == n or finished:
                return

    def clamp(local):
        # Only skip a configuration after completing the same reduced rational
        # dynamics, durations, input coordinates and clamped-coordinate count.
        # Bounded dictionary: forgetting a key just causes recomputation.
        from collections import OrderedDict
        completed = OrderedDict()
        value_profiles = [None]
        if config.get("clamp_nonuniform", False):
            value_profiles.append("nonuniform")
        if config.get("clamp_additional_profiles", False):
            value_profiles.extend(("descending", "signed"))
        smart_order = bool(config.get("clamp_smart_order", False))
        D_set = set(D)
        max_r = min(len(D) - 1, config.get("clamp_max_size", 4))
        for profile in value_profiles:
            for suffix in range(len(case["snapshots"])):
                raw_R = (R for r in range(1, max_r + 1) for R in itertools.combinations(D, r))
                def prioritized():
                    # Bounded lookahead, not a global sort; every safe candidate
                    # remains eligible in an unlimited run. Tick during scoring.
                    while True:
                        batch = []
                        for R in itertools.islice(raw_R, 64):
                            local.tick()
                            R_set = set(R)
                            safe, unlocks = True, 0
                            for snap in merged_snaps[suffix:]:
                                for tail, head, _ in snap:
                                    local.tick()
                                    if tail <= R_set and not set(head) <= D_set:
                                        safe = False
                                        break
                                    if len(tail) >= 2 and len(tail - R_set) == 1 and not set(head) <= D_set:
                                        unlocks += 1
                                if not safe: break
                            batch.append((-unlocks, len(R), R, safe))
                        if not batch: return
                        for _, _, R, safe in sorted(batch):
                            if safe: yield R
                ordered_R = prioritized() if smart_order else raw_R
                for R in ordered_R:
                    r = len(R)
                    if True:
                        local.tick()
                        if profile == "nonuniform":
                            cvals = [str(i + 2) for i in range(r)]
                        elif profile == "descending":
                            cvals = [str(Q(1, i + 2)) for i in range(r)]
                        elif profile == "signed":
                            cvals = [str((-1)**i * (i + 2)) for i in range(r)]
                        else:
                            cvals = None
                        try:
                            matrices=reference_matrices(case,R,suffix,True,clamp_values=cvals,_merged=merged_snaps)
                            reduced,Z,cols=_reduce_to_Z(matrices,n,D,R)
                            key=(len(R),len(Z),tuple(cols),tuple(case["durations"][suffix:]),
                                 tuple(tuple((i,j,q) for i,row in enumerate(A) for j,q in enumerate(row) if q) for A in reduced))
                            if key in completed:
                                completed.move_to_end(key);continue
                            # Exact within-window Kalman rank on reduced Z block first (v17 eq. (19)).
                            record(certify_within_window_kalman(case, local, R, suffix, clamp_values=cvals,_matrices=matrices))
                            if lower == n or finished:
                                return
                            for pieces in config["pieces"]:
                                record(certify_linear_reference(case, pieces, local, R, suffix, clamp_values=cvals,_matrices=matrices))
                                if finished:
                                    return
                            completed[key]=True
                            if len(completed)>64:completed.popitem(last=False)
                        except ValueError as e:
                            if str(e) != "unsafe_clamping_reference":
                                raise
                            continue
                        if lower == n or finished:
                            return

    def nonlinear(local):
        for pattern, w in trials(config["pieces"]):
            for steps in config["nonlinear_steps"]:
                local.tick()
                options = {"steps_per_segment": steps, "max_steps": config["nonlinear_max_steps"],
                           "picard_iterations": config["picard_iterations"], "save_tubes": False}
                try:
                    c = certify_general(case, w, options, local)
                    c["pattern"] = pattern
                    record(c)
                except (ResourceLimit, OverflowError, FloatingPointError) as e:
                    failures.append({"module": "nonlinear", "status": "witness_unresolved", "error": str(e)})
                    local.tick()
                if lower == n or finished:
                    return

    if config.get("positive_flux_incumbent",False) and len(D)==n-1:
        from .algebra import mandatory
        if not (set(range(n))-set(D)) & mandatory(case):
            record({"kind":"one_undriven_positive_flux","rank_lower":n,"case_sha256":dynamic_hash(case),
                    "scope":"fixed_duration_dimension_lower_bound"})
    if config.get('v34_static_modular') and len(case['snapshots'])==1 and all(len(e['tail'])==1 for e in case['snapshots'][0]) and not finished:
        from .v34_linear import certify as modular_static
        try:record(modular_static(case,budget.branch(2)))
        except (ResourceLimit,ValueError,OverflowError):pass
        if finished:return {'rho_lower':lower,'certificates':certs,'failures':failures}
    if config.get("switching_linear_space",False) and len(case["snapshots"])>1 and all(len(e["tail"])==1 for s in case["snapshots"] for e in s):
        if config.get('v32_high_order',{}).get('feedback_jet') and not finished:
            from .v33_linear import modular
            with measure('switching_linear_modular'):
                try:
                    z=modular(case,budget.branch(2))
                    if z:record(z)
                except (ResourceLimit,ValueError,OverflowError) as exc:
                    if traced:
                        failures.append(dict(module='switching_linear_modular',status='unresolved',error=str(exc)))
        if finished:return {'rho_lower':lower,'certificates':certs,'failures':failures}
        from .switching_linear import certify
        with measure('switching_linear_exact_or_interval'):
            try:record(certify(case,budget))
            except (ResourceLimit,OverflowError,FloatingPointError,np.linalg.LinAlgError) as exc:
                if traced:
                    failures.append(dict(module='switching_linear_exact_or_interval',status='unresolved',error=str(exc)))
        # A linear problem never enters nonlinear or large symbolic pulse paths.
        return {"rho_lower":lower,"certificates":certs,"failures":failures}
    if config.get("actuated_flux_span",False) and lower < target and not finished:
        from .actuated_flux import certify
        record(certify(case,budget))
    if config.get('v34_mixed_zero') and lower<target and not finished and any(len(e['tail'])>1 for snap in case['snapshots'] for e in snap):
        from .v34_mixed import certify as mixed_zero
        try:
            z=mixed_zero(case,budget.branch(1))
            if z and z['rank_lower']>lower:record(z)
        except (ResourceLimit,ValueError,OverflowError):pass
    # V32: fixed-duration jets before costly clamp/nonlinear fallback.
    if config.get("v32_high_order") and lower < target and not finished:
        if config.get("exact_static_quadratic",False) and is_static_quadratic(case):
            record(static_quadratic_span(case,budget))
        elif not all(len(e['tail'])==1 for snap in case['snapshots'] for e in snap):
            from .v32_sensitivity import certificates as high_order
            with measure('high_order_portfolio'):
                high_order(case,config,budget,record,lambda:finished,lambda:lower)
            if any(c.get('kind') in ('fixed_amplitude_jet','feedback_amplitude_jet') and 0<n-c['rank_lower']<=config['v32_high_order'].get('completion_hint',0) for c in certs):
                return {'rho_lower':lower,'certificates':certs,'failures':failures}
    if config.get("strong_lie_fast",False) and lower < target and not finished:
        from .proof_extensions import strong_lie
        try:
            z=strong_lie(case,budget.branch(config.get("strong_lie_seconds",1)),max_depth=5,max_fields=128,max_terms=4000)
            if z:record(z)
        except ResourceLimit:pass
    functions = {"zero": zero, "dag": dag, "clamp": clamp, "nonlinear": nonlinear}
    if lower >= target or finished:
        return {"rho_lower": lower, "certificates": certs, "failures": []}
    for module in config["modules"]:
        budget.tick()
        if module not in functions:
            raise ValueError("unknown certificate module " + module)
        local = budget.branch(config["module_seconds"][module])
        with measure(module) as details:
            try:
                functions[module](local)
            except ep.UnsupportedSnapshot as e:
                failures.append({"module": module, "status": "not_applicable", "error": str(e)})
                if details is not None:
                    details['status']='not_applicable'
            except (ResourceLimit, OverflowError, FloatingPointError, np.linalg.LinAlgError) as e:
                failures.append({"module": module, "status": "unresolved", "error": str(e)})
                if details is not None:
                    details['status']='resource_limit' if isinstance(e,ResourceLimit) else 'numeric_failure'
                budget.tick()
        if lower == n or finished:
            break
    return {"rho_lower": lower, "certificates": certs, "failures": failures}


def verify(case, cert, budget=None):
    require_piecewise_constant(case, "certificates.verify")
    budget = budget or Budget()
    if cert["case_sha256"] != dynamic_hash(case):
        raise ValueError("certificate fingerprint mismatch")
    kind = cert["kind"]
    if kind not in ("exact_dag_endpoint", "static_linear_zero", "static_quadratic_span", "switching_linear_space", "actuated_flux_span", "ordered_invariant_motifs", "static_quadratic_motifs") and cert.get("dimension_exact", False):
        raise ValueError("this certificate proves only a lower bound")
    if type(cert["rank_lower"]) is not int or not 0 <= cert["rank_lower"] <= case["n"]:
        raise ValueError("invalid dimension")
    if kind == 'jet_coordinate_completion':
        # The analytic minor projects onto pivot_rows. New direct variations
        # at the terminal time span the missing coordinate complement.
        from .model import with_drivers
        src=cert['source_drivers'];base=cert['source_jet']
        if src!=sorted(set(src)) or not set(src)<=set(case['drivers']) or base.get('kind') not in ('fixed_amplitude_jet','feedback_amplitude_jet','feedback_linear_modular','mixed_zero_linear_modular') or (base.get('kind') not in ('feedback_linear_modular','mixed_zero_linear_modular') and base.get('rank_strategy')!='row_precision'):raise ValueError('invalid coordinate completion source')
        verify(with_drivers(case,src),base,budget)
        rows=base['pivot_rows'];n=case['n']
        if len(set(rows))!=base['rank_lower'] or not set(rows)<=set(range(n)) or not (set(range(n))-set(rows))<=set(case['drivers']) or cert['rank_lower']!=n:raise ValueError('invalid coordinate completion complement')
        return True
    if kind == 'feedback_validated_rank':
        from .v33_feedback import replay_validated
        return replay_validated(case,cert,budget)
    if kind == 'mixed_zero_linear_modular':
        from .v34_mixed import certify
        if certify(case,budget)!=cert:raise ValueError('mixed zero linearization mismatch')
        return True
    if kind == 'static_linear_modular':
        from .v34_linear import certify
        if certify(case,budget)!=cert:raise ValueError('static modular Kalman mismatch')
        return True
    if kind == 'feedback_linear_modular':
        from .v33_linear import modular
        if modular(case,budget)!=cert:raise ValueError('modular linear mismatch')
        return True
    if kind == 'feedback_amplitude_jet':
        from .v33_feedback import replay
        return replay(case,cert,budget)
    if kind in ('ordered_invariant_motifs','static_quadratic_motifs'):
        from .v33_invariants import rank
        if rank(case,budget)!=cert:raise ValueError('ordered invariant mismatch')
        return True
    if kind == "fixed_linear_lift_jet":
        from .linear_lift_jet import replay
        return replay(case,cert,budget)
    if kind == "fixed_amplitude_jet":
        from .fixed_amplitude import amplitude_jet
        actual=amplitude_jet(case,cert['witness'],cert['order'],budget,cert['max_degree'],cert.get('profile_orders'),cert.get('rank_strategy'))
        if actual!=cert:raise ValueError('fixed amplitude jet replay mismatch')
        return True
    if kind in ("modular_dag_endpoint", "strong_lie_rest"):
        from .proof_extensions import replay
        return replay(case,cert,budget)
    if kind == 'actuator_superset':
        from .model import with_drivers
        from .verification import verify_evaluation
        D=cert['source_drivers']
        if D!=sorted(set(D)) or not set(D)<set(case['drivers']):raise ValueError('not a strict actuator superset')
        source=with_drivers(case,D)
        verify_evaluation(source,cert['source_evaluation'],budget)
        if cert['source_evaluation']['rho_lower']!=case['n'] or cert['rank_lower']!=case['n']:raise ValueError('superset source is not full rank')
        return True
    if kind == "actuated_flux_span":
        from .actuated_flux import certify
        if certify(case,budget)!=cert:raise ValueError("actuated flux replay mismatch")
        return True
    if kind == "switching_linear_space":
        from .switching_linear import certify
        if certify(case,budget)!=cert:raise ValueError("switching linear replay mismatch")
        return True
    if kind == "static_linear_zero":
        if static_linear_zero(case, budget or Budget()) != cert:
            raise ValueError("exact static Kalman certificate differs on replay")
        return True
    if kind == "static_quadratic_span":
        if static_quadratic_span(case, budget) != cert:
            raise ValueError("exact static quadratic certificate differs on replay")
        return True
    if kind in ("within_window_kalman", "zero_reference", "suffix_clamping"):
        if not isinstance(cert.get("R"), (list, tuple)) or any(type(v) is not int for v in cert["R"]):
            raise ValueError("R must be a sequence of integer coordinates")
    if kind == "within_window_kalman":
        replay = certify_within_window_kalman(case, budget, cert.get("R", ()), cert.get("suffix", 0),
                                              clamp_values=cert.get("clamp_values"))
        if replay["rank_lower"] < cert["rank_lower"]:
            raise ValueError("within-window Kalman rank differs on replay")
        return True
    if kind == "one_undriven_positive_flux":
        from .algebra import mandatory
        missing = set(range(case["n"])) - set(case["drivers"])
        if len(missing) != 1 or missing & mandatory(case) or cert["rank_lower"] != case["n"]:
            raise ValueError("invalid single undriven coordinate witness")
        return True
    if kind == "direct_coordinate_inputs":
        if cert["rank_lower"] != len(case["drivers"]):
            raise ValueError("invalid direct input rank")
        return True
    if kind == "exact_dag_endpoint":
        replay = certify_dag(case, cert["witness"], cert["limits"], budget)
        keys = ("terminal_state", "terminal_jacobian", "rank_lower", "dimension_exact")
        if any(replay[k] != cert[k] for k in keys):
            raise ValueError("exact endpoint replay mismatch")
        matrix = [[Q(v) for v in row] for row in replay["terminal_jacobian"]]
        r = replay["rank_lower"]
        for indices, bound in ((cert["rows"], len(matrix)), (cert["columns"], len(matrix[0]))):
            if (len(indices) != r or len(set(indices)) != r or
                    any(type(i) is not int or not 0 <= i < bound for i in indices)):
                raise ValueError("invalid exact minor indices")
        det = ep.rational_minor(matrix, cert["rows"], cert["columns"], ep.Budget(**cert["limits"]))
        if Q(cert["minor_determinant"]) != det or (cert["rank_lower"] > 0 and det == 0):
            raise ValueError("invalid exact minor")
        return True
    if kind in ("zero_reference", "suffix_clamping"):
        if type(cert["suffix"]) is not int or not 0 <= cert["suffix"] < len(case["snapshots"]):
            raise ValueError("invalid suffix")
        if type(cert["pieces"]) is not int or cert["pieces"] < 1:
            raise ValueError("invalid pulse grid")
        if (kind == "suffix_clamping") != bool(cert["R"]):
            raise ValueError("certificate kind disagrees with clamped nodes")
        expected = Q(case["durations"][cert["suffix"]]) / (cert["pieces"] + 1) if cert["R"] else Q(0)
        if Q(cert["ramp_epsilon"]) != expected:
            raise ValueError("ramp duration mismatch")
        matrices = reference_matrices(case, cert["R"], cert["suffix"], bool(cert["R"]),
                                      clamp_values=cert.get("clamp_values"))
        duration = list(case["durations"][cert["suffix"]:])
        if cert["R"]:
            duration[0] = str(Q(duration[0]) - Q(cert["ramp_epsilon"]))
        if cert.get("active_durations") != list(map(str, duration)):
            raise ValueError("pulse durations disagree with the certified suffix")
        if cert.get("reduced_Z", False):
            reduced, Z, active_cols = _reduce_to_Z(matrices, case["n"], case["drivers"], cert["R"])
            r = cert["rank_lower"] - len(cert["R"])
            if not 0 <= r <= len(Z) or cert.get("rank_lower_Z") != r or cert.get("Z_nodes") != Z:
                raise ValueError("inconsistent reduced-block rank or coordinates")
            C = pulse_matrix(reduced, duration, active_cols, cert["pieces"], budget)
        else:
            C = pulse_matrix(matrices, duration, case["drivers"], cert["pieces"], budget)
            r = cert["rank_lower"]
        lo, hi = C.lo, C.hi
    elif kind == "scaled_projected_taylor":
        from .guided_witness import enclosure
        if cert['rank_lower']!=case['n']:raise ValueError('scaled projected certificate must be full rank')
        box=enclosure(case,cert['witness'],cert['scale_exponents'],cert['pulse_columns'],cert['integrator'],budget)
        lo=np.asarray(box['jacobian_lo']);hi=np.asarray(box['jacobian_hi']);r=cert['rank_lower']
    elif kind in ("validated_full_nonlinear_endpoint", "validated_taylor_endpoint"):
        if kind == "validated_taylor_endpoint":
            from .validated_taylor import enclose
        else:
            enclose=enclose_endpoint
        box = enclose(case, cert["witness"], budget=budget, **cert["integrator"])
        lo = np.asarray(box["jacobian_lo"])
        hi = np.asarray(box["jacobian_hi"])
        r = cert["rank_lower"]
    else:
        raise ValueError("unsupported certificate kind")
    if r == 0:
        return True
    rows, cols = cert.get("rows"), cert.get("columns")
    if not all(isinstance(ids, (list, tuple)) and all(type(i) is int for i in ids) for ids in (rows, cols)):
        raise ValueError("minor indices must be integer sequences")
    if len(rows) != r or len(cols) != r or len(set(rows)) != r or len(set(cols)) != r:
        raise ValueError("duplicate minor index")
    if any(type(v) is not int or not 0 <= v < lo.shape[0] for v in rows):
        raise ValueError("invalid minor rows")
    if any(type(v) is not int or not 0 <= v < lo.shape[1] for v in cols):
        raise ValueError("invalid minor columns")
    a = lo[np.ix_(rows, cols)]
    b = hi[np.ix_(rows, cols)]
    if "column_scale_exponents" in cert:
        a, b = _scale_columns_pow2(a, b, cert["column_scale_exponents"])
    preconditioner = np.asarray(cert.get("preconditioner"))
    if preconditioner.dtype.kind not in "ifu" or not np.all(np.isfinite(preconditioner)):
        raise ValueError("positive-rank certificate needs a finite real preconditioner")
    value = neumann_worst(preconditioner, a, b)
    if not value < 1:
        raise ValueError("replayed interval minor failed")
    return True
