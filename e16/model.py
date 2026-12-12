"""Exact broadcast polynomial model, serialization and resource accounting."""
from __future__ import annotations
import copy
import hashlib
import itertools
import json
import os
import platform
import random
import sys
import time
from fractions import Fraction as Q
from pathlib import Path

# Trusted local scientific artifacts; exact decimal Fraction serialization is unchanged.
# Per-task OS limits and exact arithmetic limits are the resource boundary.
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)

SCHEMA = "paper_e1_e6_full_state_v2"

class ResourceLimit(RuntimeError):
    """A computational limit, never evidence of inaccessibility."""

class Budget:
    def __init__(self, seconds=None, operations=None):
        self.start = time.monotonic()
        self.seconds, self.limit, self.operations = seconds, operations, 0
    def tick(self, count=1):
        self.operations += count
        if self.seconds is not None and time.monotonic()-self.start >= self.seconds:
            raise ResourceLimit("cooperative_wall_time")
        if self.limit is not None and self.operations > self.limit:
            raise ResourceLimit("operation_budget")
    def branch(self, seconds):
        return BranchBudget(self,seconds)

class BranchBudget(Budget):
    def __init__(self,parent,seconds):
        super().__init__(seconds=seconds)
        self.parent=parent
    def tick(self,count=1):
        self.parent.tick(count)
        super().tick(count)

def rational(value):
    if isinstance(value, (float, bool)):
        raise TypeError("case numbers must be exact integers or rational/decimal strings")
    return Q(value)

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      default=lambda x: str(x) if isinstance(x, Q) else _reject(x), allow_nan=False)

def _reject(obj):
    raise TypeError(type(obj).__name__)

def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()

def seed_for(*parts):
    return int(digest(parts)[:16], 16)

def resolve_path(value):
    p=Path(value)
    if p.is_absolute():
        for prefix in ("E16_STUDY", "E16_RAW"):
            old=os.environ.get(prefix+"_FROM");new=os.environ.get(prefix+"_TO")
            if old and new:
                try:return Path(new)/p.relative_to(Path(old))
                except ValueError:pass
    return p


def logical_path(value):
    p=Path(value)
    old=os.environ.get("E16_STUDY_FROM");new=os.environ.get("E16_STUDY_TO")
    if old and new:
        try:return str(Path(old)/p.relative_to(Path(new)))
        except ValueError:pass
    return str(p)

JSON_WRITE_SECONDS = 0.0

def write_json(path, obj):
    global JSON_WRITE_SECONDS
    started=time.monotonic()
    path = resolve_path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    try:
        with temp.open("w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, default=str, allow_nan=False)
            f.write("\n"); f.flush(); os.fsync(f.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
        JSON_WRITE_SECONDS+=time.monotonic()-started

def read_json(path):
    with resolve_path(path).open(encoding="utf-8") as f:
        return json.load(f)

def validate(case):
    c = copy.deepcopy(case)
    n = c["n"]
    if type(n) is not int or n < 1: raise ValueError("positive integer n required")
    if not isinstance(c["snapshots"], list) or not c["snapshots"]:
        raise ValueError("nonempty snapshot list required")
    gains = {};free_flags={}
    for k, snap in enumerate(c["snapshots"]):
        for j, e in enumerate(snap):
            for role in ("tail", "head"):
                ids = e[role]
                if not ids or len(ids) != len(set(ids)):
                    raise ValueError("empty or duplicate tail/head indices")
                if any(type(v) is not int or v < 0 or v >= n for v in ids):
                    raise ValueError("invalid vertex")
                e[role] = sorted(ids)
            e["parameter"] = str(e.get("parameter", f"w_{k}_{j}"))
            e["free"]=e.get("free",True)
            if type(e["free"]) is not bool:raise ValueError("parameter freedom must be boolean")
            q = rational(e["gain"])
            if q <= 0: raise ValueError("positive gain required")
            # gain is the realized occurrence coefficient; a known positive
            # rational multiplier preserves shared free parameter identities.
            factor = rational(e.get("gain_factor", "1"))
            if factor <= 0 or (not e["free"] and factor != 1):
                raise ValueError("gain_factor requires a positive free-parameter multiplier")
            if "gain_factor" in e: e["gain_factor"] = str(factor)
            base_gain = q / factor
            if e["parameter"] in gains and gains[e["parameter"]] != base_gain:
                raise ValueError("inconsistent shared parameter values")
            if e["parameter"] in free_flags and free_flags[e["parameter"]]!=e["free"]:
                raise ValueError("inconsistent parameter freedom for a shared label")
            free_flags[e["parameter"]]=e["free"]
            gains[e["parameter"]] = base_gain; e["gain"] = str(q)
            if "gain_polynomial" in e:
                gp = e["gain_polynomial"]
                if not isinstance(gp, list) or not gp:
                    raise ValueError("gain_polynomial must be a nonempty list of exact rationals")
                e["gain_polynomial"] = [str(rational(v)) for v in gp]
    durations = c["durations"]
    if len(durations) != len(c["snapshots"]) or any(rational(t) <= 0 for t in durations):
        raise ValueError("one positive rational duration per snapshot required")
    c["durations"] = [str(rational(t)) for t in durations]
    D = c.get("drivers", [])
    if len(D) != len(set(D)) or any(type(v) is not int or not 0 <= v < n for v in D):
        raise ValueError("invalid driver set")
    c["drivers"] = sorted(D)
    c["schema"] = SCHEMA
    return c

def has_smooth_gains(case):
    """Return True if any edge carries a time-varying gain_polynomial."""
    return any("gain_polynomial" in e for snap in case["snapshots"] for e in snap)


def require_piecewise_constant(case, context="piecewise-constant solver"):
    """Guard piecewise-constant solvers, oracles, certificates and verifiers against smooth gains."""
    if has_smooth_gains(case):
        raise ValueError(
            f"{context} does not support time-varying gain_polynomial edges; "
            "only Dong local rank/placement supports smooth time-varying coefficients"
        )


def with_drivers(case, drivers):
    return validate({**case,"drivers":sorted(drivers)})

def dynamic_hash(case):
    return digest({k: case[k] for k in ("n","node_ids","snapshots","durations","drivers") if k in case})

def fixed_dynamics_hash(case):
    """Exact fixed-point vector fields; ignores parameter labels but NOT gains/time/state IDs.
    Valid only for piecewise constant broadcast fields (smooth gains rejected).
    """
    snapshots=[]
    for snap in case['snapshots']:
        cols={}
        for e in snap:
            if 'gain_polynomial' in e:raise ValueError('fixed dynamics identity excludes smooth gains')
            for h in e['head']:
                key=(tuple(e['tail']),h);cols[key]=cols.get(key,Q(0))+Q(e['gain'])
        snapshots.append([[list(t),h,str(q)] for (t,h),q in sorted(cols.items()) if q])
    return digest(dict(n=case['n'],node_ids=case.get('node_ids'),durations=case['durations'],fields=snapshots))

def subsets(items, minimum=0, maximum=None):
    items = tuple(sorted(items))
    for r in range(minimum, len(items)+1 if maximum is None else maximum+1):
        yield from itertools.combinations(items, r)

def amplitudes(case, pieces, patterns, seed, scales=("1",)):
    """Prespecified finite witnesses only; no completeness claim."""
    m, L = len(case["drivers"]), len(case["snapshots"])
    rng = random.Random(seed)
    for pattern in patterns:
        witness = []
        for k, t in enumerate(case["durations"]):
            window = []
            for s in range(pieces):
                a = []
                for d in range(m):
                    if pattern == "ones": v = "1"
                    elif pattern == "alternating": v = str(1 if (k+s+d) % 2 == 0 else -1)
                    elif pattern == "asymmetric": v = str(int((k+s+d) % (m+1) != 0))
                    elif pattern == "rational_random":
                        v = str(Q(rng.choice([-2, -1, 0, 1, 2]), rng.choice([1, 2, 3])))
                    else: raise ValueError("unknown input pattern: "+pattern)
                    a.append(v)
                window.append({"length": str(Q(t)/pieces), "amplitudes": a})
            witness.append(window)
        for scale in scales:
            factor=rational(scale)
            if factor<=0:raise ValueError("positive witness scaling required")
            scaled=copy.deepcopy(witness)
            for window in scaled:
                for segment in window:
                    segment["amplitudes"]=[str(factor*Q(a)) for a in segment["amplitudes"]]
            yield pattern+"_scale_"+str(factor),scaled

def identity_metadata():
    from importlib import metadata
    versions={}
    for name in ("numpy","scipy","sympy","matplotlib"):
        try:versions[name]=metadata.version(name)
        except metadata.PackageNotFoundError:versions[name]="not_installed"
    return {"python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "dependencies":versions,"source_sha256":code_fingerprint()["sha256"],
            "thread_policy": {k: os.environ.get(k) for k in
                              ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")},
            "schema": SCHEMA}

def code_fingerprint():
    root=Path(__file__).resolve().parents[1]
    paths=[*sorted(root.glob("*.py")),*sorted((root/"e16").glob("*.py"))]
    # Source bytes only; the full config and data are independently frozen per study.
    hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return {"files":hashes,"sha256":digest(hashes)}



def parent_evidence_available(envelope):
    """Execution admission only; mathematical evidence still requires replay."""
    return envelope.get('status') in {'completed','resource_unresolved','timeout_unresolved','memory_unresolved'} and isinstance(envelope.get('result'),dict) and bool(envelope['result'])
