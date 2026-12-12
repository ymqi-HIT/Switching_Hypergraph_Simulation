"""Replayable necessary driver constraints for piecewise-constant hypergraphs.

For a cut S, every terminally accessible driver set must meet S. The
producer searches for cuts, while replay checks the supplied identities
and then independently proves the registered budget infeasible.
"""
from collections import OrderedDict, defaultdict
from fractions import Fraction

from .activation_minimum import _bits, _closure, _extract_trap_cut, _hitting_excludes, _packing_bound
from .algebra import mandatory
from .model import dynamic_hash, require_piecewise_constant, validate

SCOPES = {"point", "generic_fixed", "generic"}
_cache = OrderedDict()


def _mask(nodes):
    return sum(1 << v for v in set(nodes))


def _nodes(mask):
    return [v.bit_length() - 1 for v in _bits(mask)]


def _validated_mask(nodes, n):
    if (not isinstance(nodes, list) or any(type(v) is not int or not 0 <= v < n for v in nodes)
            or nodes != sorted(set(nodes))):
        raise ValueError("invalid cut vertex list")
    return _mask(nodes)


def _product(a, b):
    p = defaultdict(Fraction)
    for i, x in a.items():
        for j, y in b.items():
            p[tuple(sorted(i + j))] += x * y
    return p


def _constant_ratio(rows, source, target, exponent, budget):
    terms = []
    for snapshot in rows:
        budget.tick()
        x, y = snapshot[source], snapshot[target]
        if exponent and any(source in tail for tail in x):
            return False
        shifted = {tuple(sorted((*tail, source))) if exponent else tail: a for tail, a in x.items()}
        if shifted.keys() != y.keys():
            return False
        terms.extend((a, y[tail]) for tail, a in shifted.items())
    if not terms:
        return False
    a0, b0 = terms[0]
    # All nonzero coefficient polynomials here are positive on the declared
    # domain, so the anchor ratio is defined everywhere on that domain.
    for a, b in terms:
        budget.tick(len(a0) * len(b) + len(b0) * len(a))
        if _product(a0, b) != _product(b0, a):
            return False
    return True


class CutModel:
    def __init__(self, case, scope, budget):
        if scope not in SCOPES:
            raise ValueError("invalid cut scope")
        self.case = validate(case)
        require_piecewise_constant(self.case, "terminal obstruction cuts")
        self.n = self.case["n"]
        self.scope = scope
        self.identity = dynamic_hash({**self.case, "drivers": []})
        self.full = (1 << self.n) - 1
        self.required = _mask(mandatory(self.case))
        self.windows = []
        self.rows = []
        for window in self.case["snapshots"]:
            rules = []
            rows = [defaultdict(lambda: defaultdict(Fraction)) for _ in range(self.n)]
            for e in window:
                budget.tick()
                rules.append((_mask(e["tail"]), _mask(e["head"])))
                free = scope != "point" and e["free"]
                index = (e["parameter"],) if free else ()
                weight = Fraction(e.get("gain_factor", "1") if free else e["gain"])
                for v in e["head"]:
                    rows[v][tuple(e["tail"])][index] += weight
            self.windows.append(rules)
            self.rows.append(rows)

    def discover(self, budget):
        cuts = {}
        for start in range(1, len(self.windows)):
            suffix = [rule for window in self.windows[start:] for rule in window]
            for y in range(self.n):
                mask = 1 << y
                while True:
                    budget.tick(1 + len(suffix))
                    before = mask
                    for tails, heads in suffix:
                        if heads & mask:
                            mask |= tails
                    if before == mask:
                        break
                if mask in cuts or mask & self.required:
                    continue
                if not _closure(self.full ^ mask, self.windows[:start], budget)[1] & (1 << y):
                    cuts[mask] = dict(kind="zero_entry", nodes=_nodes(mask), prefix_windows=start, zero_node=y)
        for source in range(self.n):
            if self.required & (1 << source):
                continue
            for target in range(self.n):
                budget.tick()
                if source == target:
                    continue
                mask = (1 << source) | (1 << target)
                if mask in cuts or mask & self.required:
                    continue
                for exponent in (0, 1):
                    if _constant_ratio(self.rows, source, target, exponent, budget):
                        cuts[mask] = dict(kind="differential_lock", nodes=_nodes(mask),
                                          source=source, target=target, power=exponent)
                        break
        return cuts

    def replay_cut(self, cut, budget):
        if not isinstance(cut, dict):
            raise ValueError("invalid cut record")
        mask = _validated_mask(cut.get("nodes"), self.n)
        if not mask:
            raise ValueError("empty driver cut")
        kind = cut.get("kind")
        if kind == "activation":
            if _closure(self.full ^ mask, self.windows, budget)[1] == self.full:
                raise ValueError("invalid ordered activation cut")
        elif kind == "zero_entry":
            start = cut.get("prefix_windows")
            y = cut.get("zero_node")
            if (type(start) is not int or not 1 <= start < len(self.windows)
                    or type(y) is not int or not 0 <= y < self.n or not mask & (1 << y)):
                raise ValueError("invalid zero-entry cut boundary")
            for window in self.windows[start:]:
                for tails, heads in window:
                    budget.tick()
                    if heads & mask and tails & ~mask:
                        raise ValueError("suffix is not autonomous")
            if _closure(self.full ^ mask, self.windows[:start], budget)[1] & (1 << y):
                raise ValueError("prefix state is not certified zero")
        elif kind == "differential_lock":
            x, y, power = (cut.get(k) for k in ("source", "target", "power"))
            if (any(type(k) is not int for k in (x, y, power)) or not 0 <= x < self.n
                    or not 0 <= y < self.n or x == y or power not in (0, 1)
                    or mask != _mask([x, y])):
                raise ValueError("invalid differential-lock cut")
            if not _constant_ratio(self.rows, x, y, power, budget):
                raise ValueError("differential identity fails in the declared scope")
        else:
            raise ValueError("unknown terminal cut")
        return mask

    def receipt(self, **fields):
        return dict(case_sha256=self.identity, scope=self.scope, **fields)

    def check_identity(self, record):
        if (not isinstance(record, dict) or record.get("case_sha256") != self.identity
                or record.get("scope") != self.scope):
            raise ValueError("terminal cut case or scope mismatch")


def prepared_cuts(case, scope, budget):
    budget.tick()
    key = (dynamic_hash({**case, "drivers": []}), scope)
    if key not in _cache:
        model = CutModel(case, scope, budget)
        _cache[key] = model, model.discover(budget)
        if len(_cache) > 32:
            _cache.popitem(last=False)
    _cache.move_to_end(key)
    return _cache[key]


def rank_exclusion(case, drivers, scope, budget):
    model, cuts = prepared_cuts(case, scope, budget)
    selected = _validated_mask(sorted(drivers), model.n)
    for mask, cut in cuts.items():
        if not mask & selected:
            return dict(lower=len(drivers), upper=model.n - 1, drivers=sorted(drivers), scope=scope,
                        proofs=[], upper_proof="terminal_cut",
                        terminal_cut=model.receipt(cut=dict(cut)))
    return None


def replay_rank_exclusion(case, drivers, scope, record, budget):
    model = CutModel(case, scope, budget)
    model.check_identity(record)
    mask = model.replay_cut(record.get("cut"), budget)
    if mask & _validated_mask(sorted(drivers), model.n):
        raise ValueError("the candidate hits the cut")
    return model.n - 1


def _compact(cuts):
    reduced = []
    for mask in sorted(cuts, key=lambda m: (m.bit_count(), m)):
        if not any(other & mask == other for other in reduced):
            reduced.append(mask)
    return tuple(reduced)


def _hitting_candidate(required, allowed, cuts, quota, budget):
    remaining = _compact({m & allowed for m in cuts if not m & required})
    stack = [(required, remaining, quota - required.bit_count())]
    seen = set()
    while stack:
        budget.tick()
        drivers, missing, left = stack.pop()
        if not missing:
            return drivers
        if left == 0 or (missing, left) in seen or _packing_bound(missing, budget) > left:
            continue
        if len(seen) >= 100_000:
            seen.clear()
        seen.add((missing, left))
        for bit in sorted(_bits(missing[0]), key=lambda b: (sum(bool(m & b) for m in missing), -b)):
            budget.tick(len(missing))
            stack.append((drivers | bit, tuple(m for m in missing if not m & bit), left - 1))
    return None


def cut_budget(case, scope, quota, budget, *, activation_record=None, required=None, allowed=None):
    """Return (infeasibility receipt, proposal). A proposal only passes the cuts."""
    model, known = prepared_cuts(case, scope, budget)
    required = model.required if required is None else _mask(required)
    allowed = model.full if allowed is None else _mask(allowed)
    if required & ~allowed or required.bit_count() > quota:
        raise ValueError("invalid terminal cut query domain")
    cuts = {mask: dict(cut) for mask, cut in known.items() if not mask & required}
    if not cuts:
        return None, None
    for component in (activation_record or {}).get("components", []):
        for nodes in component.get("ilp_cuts", []):
            mask = _validated_mask(nodes, model.n)
            if mask and not mask & required and _closure(model.full ^ mask, model.windows, budget)[1] != model.full:
                cuts.setdefault(mask, dict(kind="activation", nodes=nodes.copy()))
    while True:
        retained = _compact(cuts)
        proposed = _hitting_candidate(required, allowed, retained, quota, budget)
        if proposed is None:
            return model.receipt(max_drivers=quota, required=_nodes(required), allowed=_nodes(allowed),
                                 cuts=[cuts[m] for m in retained]), None
        failed_cut = _extract_trap_cut(proposed, model.full, model.windows, budget)
        if not failed_cut:
            return None, _nodes(proposed)
        cuts[failed_cut] = dict(kind="activation", nodes=_nodes(failed_cut))


def replay_cut_budget(case, scope, record, budget, *, required=None, allowed=None):
    model = CutModel(case, scope, budget)
    model.check_identity(record)
    must = model.required if required is None else _mask(required)
    permitted = model.full if allowed is None else _mask(allowed)
    if (_validated_mask(record.get("required"), model.n) != must
            or _validated_mask(record.get("allowed"), model.n) != permitted or must & ~permitted):
        raise ValueError("terminal cut query domain mismatch")
    quota = record.get("max_drivers")
    cuts = record.get("cuts")
    if type(quota) is not int or not must.bit_count() <= quota <= permitted.bit_count() or not isinstance(cuts, list) or not cuts:
        raise ValueError("invalid exclusion budget or missing cuts")
    masks = [model.replay_cut(cut, budget) & permitted for cut in cuts]
    if not _hitting_excludes(must, masks, quota, budget):
        raise ValueError("terminal cuts do not exclude the registered budget")
    return quota
