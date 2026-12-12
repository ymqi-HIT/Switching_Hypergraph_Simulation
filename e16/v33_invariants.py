"""Recognize disconnected ordered quadratic/cubic invariant motifs by equations.
No metadata, node-order or oracle dependency. Positive gains, arbitrary dwells.
"""
from .model import require_piecewise_constant,dynamic_hash

def motifs(c,budget):
    require_piecewise_constant(c,'ordered invariant motifs')
    if len(c['snapshots'])!=2:return None
    n=c['n'];parent=list(range(n))
    def root(v):
        while parent[v]!=v:v=parent[v]
        return v
    for s in c['snapshots']:
        for e in s:
            budget.tick();v=e['tail'][0]
            for w in e['tail']+e['head']:parent[root(w)]=root(v)
    groups={}
    for v in range(n):groups.setdefault(root(v),[]).append(v)
    by=[{} for _ in range(2)]
    for k,s in enumerate(c['snapshots']):
        for e in s:by[k].setdefault(root(e['tail'][0]),[]).append(e)
    blocks=[];isolated=[]
    for key,vs in groups.items():
        a,b=by[0].get(key,[]),by[1].get(key,[])
        if len(vs)==1 and not a and not b:isolated+=vs;continue
        if len(vs)!=4 or len(a)!=1 or len(b)!=2:return None
        q=[e for e in b if len(e['tail'])==2 and len(e['head'])==1]
        h=[e for e in b if len(e['tail'])==3 and len(e['head'])==1]
        if len(q)!=1 or len(h)!=1:return None
        src=set(q[0]['tail']);z=q[0]['head'][0];w=h[0]['head'][0]
        if len(src|{z,w})!=4 or set(h[0]['tail'])!=src|{z} or a[0]['tail']!=h[0]['tail'] or a[0]['head']!=[w]:return None
        blocks.append(sorted(src)+[z,w])
    if not blocks:return None
    return sorted(blocks),sorted(isolated)

def minimum(c,budget):
    m=motifs(c,budget)
    if m is None:
        from .v34_motifs import minimum as static_min
        return static_min(c,budget)
    blocks,iso=m
    return dict(blocks=blocks,isolated=iso,lower=3*len(blocks)+len(iso),drivers=sorted(iso+[v for a,b,z,w in blocks for v in (a,b,w)]))

def rank(c,budget):
    m=motifs(c,budget)
    if m is None:
        from .v34_motifs import rank as static_rank
        return static_rank(c,budget)
    blocks,iso=m;D=set(c['drivers']);r=len(D)
    for a,b,z,w in blocks:
        if {a,b}<=D:r+=1 if not {z,w}&D else len({z,w}-D)
    return dict(kind='ordered_invariant_motifs',case_sha256=dynamic_hash(c),rank_lower=r,dimension_exact=True,blocks=blocks,isolated=iso,scope='fixed_duration_exact_dimension')
