"""Exact rank for disconnected static source-integrator-quadratic blocks.
Recognized from equations, not oracle names, node order, or numeric truth.

For a'=u, b'=alpha*a, z'=beta*a*b+gamma*z, alpha,beta>0:
with gamma>0, g=e_a, h=[g,f]=alpha*e_b+beta*b*e_z,
[h,f]=beta*gamma*b*e_z and [h,[h,f]]=alpha*beta*gamma*e_z
(up to bracket convention). The strong-accessibility distribution at rest
has full dimension, hence fixed-duration accessibility from rest. For gamma=0
and only a driven, z=beta*b^2/(2*alpha), and (a,b) have full rank.
With b or z additionally driven, direct-input and linear/flux directions
supply the missing coordinate. Without a driven, a remains zero, and all
undriven coordinates remain zero. Isolated components add their dimensions.
These facts hold for every allowed positive parameter and every positive dwell.
"""
from .model import require_piecewise_constant,dynamic_hash

def blocks(case,budget):
    require_piecewise_constant(case,'static quadratic feedback motif')
    if len(case['snapshots'])!=1:return None
    n=case['n'];par=list(range(n))
    def find(i):
        while par[i]!=i:i=par[i]
        return i
    for e in case['snapshots'][0]:
        budget.tick();vs=e['tail']+e['head']
        for v in vs:par[find(v)]=find(vs[0])
    groups={};edges={}
    for v in range(n):groups.setdefault(find(v),[]).append(v)
    for e in case['snapshots'][0]:edges.setdefault(find(e['tail'][0]),[]).append(e)
    bs=[];iso=[]
    for k,vs in groups.items():
        es=edges.get(k,[])
        if len(vs)==1 and not es:iso+=vs;continue
        if len(vs)!=3 or len(es) not in (2,3) or any(len(e['head'])!=1 for e in es):return None
        nonlinear=[e for e in es if len(e['tail'])==2]
        if len(nonlinear)!=1:return None
        q=nonlinear[0];z=q['head'][0];ts=set(q['tail'])
        if z in ts:return None
        lines=[e for e in es if len(e['tail'])==1 and e['tail'][0]!=e['head'][0]]
        if len(lines)!=1:return None
        a=lines[0]['tail'][0];b=lines[0]['head'][0]
        if {a,b}!=ts:return None
        others=[e for e in es if e is not q and e is not lines[0]]
        if any(e['tail']!=[z] or e['head']!=[z] for e in others):return None
        bs.append([a,b,z,int(bool(others))])
    if not bs:return None
    return sorted(bs),sorted(iso)

def minimum(case,budget):
    m=blocks(case,budget)
    if m is None:return None
    bs,iso=m;D=sorted(iso+[v for a,b,z,g in bs for v in ([a] if g else [a,z])])
    return dict(static_quadratic_blocks=bs,isolated=iso,lower=len(D),drivers=D)

def rank(case,budget):
    m=blocks(case,budget)
    if m is None:return None
    bs,iso=m;D=set(case['drivers']);r=len(D)
    for a,b,z,g in bs:
        if a in D:r+=(3-len(D&{a,b,z})) if g or b in D or z in D else 1
    return dict(kind='static_quadratic_motifs',case_sha256=dynamic_hash(case),rank_lower=r,dimension_exact=True,blocks=bs,isolated=iso,scope='fixed_duration_exact_dimension')
