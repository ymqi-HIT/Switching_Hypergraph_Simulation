"""Resource-bounded optional symbolic computation. No negative inference on timeout."""
import json,subprocess,sys,time
from .model import Budget,ResourceLimit

def remaining(budget,cap=None):
    t=float('inf') if cap is None else float(cap)
    b=budget
    while b is not None:
        if b.seconds is not None:t=min(t,b.seconds-(time.monotonic()-b.start))
        b=getattr(b,'parent',None)
    budget.tick()
    if t<=0:raise ResourceLimit('no remaining wall budget')
    return t

def symbolic_static(case,budget,seconds=3):
    # Separate process is necessary: SymPy/C-level work can ignore Python ticks.
    sec=remaining(budget,seconds)
    try:
        p=subprocess.run([sys.executable,'-m','e16.v34_resources','static'],input=json.dumps(case),text=True,capture_output=True,timeout=sec,check=False)
    except subprocess.TimeoutExpired as e:raise ResourceLimit('static symbolic hard deadline') from e
    if p.returncode!=0:raise ResourceLimit('static symbolic subprocess unresolved')
    try:r=json.loads(p.stdout)
    except ValueError as e:raise ResourceLimit('static symbolic invalid output') from e
    if type(r) is not int or not 0<=r<=case['n']:raise ValueError('invalid symbolic rank')
    budget.tick();return r

if __name__=='__main__':
    from .oracles import static_linear_family
    case=json.load(sys.stdin)
    print(json.dumps(static_linear_family(case,Budget())['generic_rank']))
