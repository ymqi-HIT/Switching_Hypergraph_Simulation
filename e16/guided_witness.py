"""Numerical proposal, then independent interval proof at ORIGINAL durations.

The proposal has no evidential status. Exact diagonal coordinates and selected
pulse derivatives do not discard any state, drift term, or required input;
the other pulse amplitudes are held at their witness values.
"""
import copy
import math
import random
from fractions import Fraction as Q
import numpy as np
from .model import Budget, ResourceLimit, dynamic_hash, require_piecewise_constant, validate


def propose(case,witness,budget):
    from scipy.integrate import solve_ivp
    from scipy.linalg import qr
    n=case['n'];D=case['drivers'];m=len(D);q=sum(map(len,witness))*m
    if q<n:return None
    z=np.zeros((n,1+q));seg=0;scales=np.zeros(n)
    for snap,window in zip(case['snapshots'],witness):
        edges=[(e['tail'],e['head'],float(Q(e['gain']))) for e in snap]
        for spec in window:
            a=np.array([float(Q(x)) for x in spec['amplitudes']]);h=float(Q(spec['length']));j0=seg*m
            def f(_,flat):
                budget.tick();v=flat.reshape(n,1+q);x=v[:,0];J=v[:,1:];F=np.zeros_like(v);F[D,0]=a
                for j,d in enumerate(D):F[d,1+j0+j]=1
                for tail,head,g in edges:
                    term=g*math.prod(x[t] for t in tail);grad=sum((g*math.prod(x[s] for s in tail if s!=t)*J[t] for t in tail),np.zeros(q))
                    for i in head:F[i,0]+=term;F[i,1:]+=grad
                if not np.all(np.isfinite(F)):raise ResourceLimit('nonfinite numerical proposal')
                return F.ravel()
            if not math.isfinite(h) or h<=0:raise ResourceLimit('numerical time representation unavailable')
            sol=solve_ivp(f,(0,h),z.ravel(),method='DOP853',rtol=1e-10,atol=1e-13)
            if not sol.success or not np.all(np.isfinite(sol.y)):return None
            scales=np.maximum(scales,np.max(np.abs(sol.y.reshape(n,1+q,-1)[:,0,:]),axis=1))
            z=sol.y[:,-1].reshape(n,1+q);seg+=1
    J=z[:,1:];row=np.max(np.abs(J),axis=1)
    if np.any(row==0):return None
    # Row normalization is only a proposal heuristic; rank is never inferred
    # from SVD or QR. Prefer columns with independent normalized directions.
    a=J/row[:,None];col=np.max(np.abs(a),axis=0);nz=col>0
    if np.count_nonzero(nz)<n:return None
    normal=a[:,nz]/col[nz]
    try:
        _,_,perm=qr(normal,mode='economic',pivoting=True)
        ids=np.flatnonzero(nz)[perm[:n]].tolist();score=float(np.linalg.svd(normal[:,perm[:n]],compute_uv=False)[-1])
    except np.linalg.LinAlgError:raise ResourceLimit('numerical proposal QR/SVD failed')
    if not math.isfinite(score):return None
    typical=max(float(np.max(np.abs([float(Q(a)) for win in witness for s in win for a in s['amplitudes']]))),2.0**-40)
    mag=np.maximum(scales,row*typical);exps=[max(-40,min(40,int(math.frexp(float(x))[1]))) if x>0 else 0 for x in mag]
    return dict(columns=ids,scale_exponents=exps,proposal_score=score)


def perturb_amplitudes(witness, seed, step):
    """One deterministic rational search direction with unchanged pulse times."""
    rng = random.Random(seed)
    changed = copy.deepcopy(witness)
    amplitudes = [abs(Q(a)) for w in witness for seg in w for a in seg['amplitudes']]
    scale = max(amplitudes, default=Q(0)) or Q(1, 16)
    radius = scale / 2**(step + 2)
    for window in changed:
        for segment in window:
            segment['amplitudes'] = [
                str(Q(a) + rng.choice((-1, 1)) * radius) for a in segment['amplitudes']
            ]
    return changed


def transformed(case,witness,exps):
    require_piecewise_constant(case,'scaled_taylor');n=case['n']
    if not isinstance(exps,list) or len(exps)!=n or any(type(x) is not int or abs(x)>60 for x in exps):raise ValueError('invalid exact diagonal scale')
    S=[Q(2)**x for x in exps];c=copy.deepcopy(case);snaps=[]
    for k,snap in enumerate(case['snapshots']):
        out=[]
        for j,e in enumerate(snap):
            gain=Q(e['gain'])*math.prod(S[v] for v in e['tail'])
            for h in e['head']:
                out.append(dict(tail=e['tail'],head=[h],gain=str(gain/S[h]),parameter=f'scale_{k}_{j}_{h}',free=False))
        snaps.append(out)
    c['snapshots']=snaps;c=validate(c)
    w=copy.deepcopy(witness)
    for win in w:
        for s in win:
            if len(s['amplitudes'])!=len(case['drivers']):raise ValueError('amplitude mismatch')
            s['amplitudes']=[str(Q(a)/S[d]) for d,a in zip(case['drivers'],s['amplitudes'])]
    return c,w


def enclosure(case,witness,exps,columns,options,budget):
    from .validated_taylor import enclose
    if len(columns)!=case['n']:raise ValueError('full-rank minor must select n pulse directions')
    c,w=transformed(case,witness,exps)
    return enclose(c,w,columns=columns,budget=budget,**options)


def certify(case,witness,proposal,options,budget):
    from .certificates import select_minor
    exps=proposal['scale_exponents'];columns=proposal['columns'];b=enclosure(case,witness,exps,columns,options,budget)
    cert=select_minor(b['jacobian_lo'],b['jacobian_hi'],budget)
    return dict(cert,kind='scaled_projected_taylor',case_sha256=dynamic_hash(case),witness=witness,scale_exponents=exps,pulse_columns=columns,integrator=options,scope='fixed_duration_dimension_lower_bound')
