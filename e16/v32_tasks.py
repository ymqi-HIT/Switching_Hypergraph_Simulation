"""Central task dependency contract, shared by runner, producer and verifier."""
from .model import read_json,digest

def dependencies(t):
    return sorted(set([t[k] for k in ('parent','target_parent','point_parent') if k in t]+list(t.get('selection_parents',{}).values())+list(t.get('transfer_parents',{}).values())))

def dependency_hashes(root,t):
    return {j:digest(read_json(root/'jobs'/j/'result.json')) for j in dependencies(t)}

def phase(t):
    if (t['kind']=='budget_pair' and t.get('transfer_parents')) or (t['kind']=='family' and t.get('point_parent')):return 2
    return int(bool(dependencies(t)))


def lineage_current(root,ident,memo=None,stack=None):
    """Check all ancestor result hashes, not merely the immediate dependency."""
    memo={} if memo is None else memo;stack=set() if stack is None else stack
    if ident in memo:return memo[ident]
    if ident in stack:return False
    try:
        r=read_json(root/'jobs'/ident/'result.json');stack.add(ident)
        ok=all(digest(read_json(root/'jobs'/j/'result.json'))==h and lineage_current(root,j,memo,stack) for j,h in r.get('dependencies',{}).items())
    except (OSError,ValueError,KeyError,TypeError):ok=False
    finally:stack.discard(ident)
    memo[ident]=ok;return ok
