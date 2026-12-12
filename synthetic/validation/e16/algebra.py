"""Exact necessary bounds and complete duration-existence ideal closure.

All state variables and every original edge are retained. Groebner computation
is exact; a resource exit is unresolved. Its predicate is NOT fixed-duration rank.
"""
from __future__ import annotations
from collections import defaultdict
import itertools
import sympy as sp
from .model import Budget, rational, dynamic_hash, require_piecewise_constant

def fields(case, symbolic=False, time_dependent=False):
    if not time_dependent:
        require_piecewise_constant(case, "algebra.fields(time_dependent=False)")
    n = case["n"]; x = sp.symbols("x0:"+str(n)); t = sp.Symbol("t")
    labels = sorted({e["parameter"] for snap in case["snapshots"] for e in snap if e.get("free",True)}) if symbolic else []
    theta = dict(zip(labels, sp.symbols("theta0:"+str(len(labels)))))
    out = []
    for snap in case["snapshots"]:
        f = [sp.Integer(0)]*n
        for e in snap:
            q = sp.Rational(e.get("gain_factor", "1"))*theta[e["parameter"]] if symbolic and e.get("free",True) else sp.Rational(str(e["gain"]))
            if time_dependent and "gain_polynomial" in e:
                q *= sum(sp.Rational(str(v))*t**j for j,v in enumerate(e["gain_polynomial"]))
            p = q*sp.prod(x[v] for v in e["tail"])
            for h in e["head"]: f[h] += p
        out.append(sp.Matrix(f))
    return x, theta, out, t

def activation(case, D, budget=None):
    budget = budget or Budget()
    # Tail counters are recomputed per snapshot; previously active vertices persist.
    S = set(D)
    states = []
    for snap in case["snapshots"]:
        waiting = defaultdict(list)
        counts = []
        ready = []
        for j, edge in enumerate(snap):
            budget.tick()
            missing = [v for v in edge["tail"] if v not in S]
            counts.append(len(missing))
            for v in missing:
                waiting[v].append(j)
            if not missing:
                ready.append(j)
        while ready:
            edge = snap[ready.pop()]
            for v in edge["head"]:
                if v in S:
                    continue
                S.add(v)
                for j in waiting.pop(v, ()):
                    budget.tick()
                    counts[j] -= 1
                    if counts[j] == 0:
                        ready.append(j)
        states.append(S.copy())
    return states

def mandatory(case):
    removable = {v for snap in case["snapshots"] for e in snap
                 for v in e["head"] if v not in e["tail"]}
    return set(range(case["n"]))-removable

def incidence(case, D=(), active=True, family="point", budget=None, states=None):
    require_piecewise_constant(case, "algebra.incidence")
    budget = budget or Budget()
    D=set(D); rows=[v for v in range(case["n"]) if v not in D]
    idx={v:i for i,v in enumerate(rows)}
    if active and states is None: states=activation(case,D,budget)
    syms={}
    if family=="declared":
        labels=sorted({e["parameter"] for snap in case["snapshots"] for e in snap if e.get("free",True)})
        syms=dict(zip(labels, sp.symbols("p0:"+str(len(labels)))))
    groups=[]
    for k,snap in enumerate(case["snapshots"]):
        columns={}
        for j,e in enumerate(snap):
            budget.tick()
            if states is not None and not set(e["tail"])<=states[k]: continue
            col=columns.setdefault(tuple(e["tail"]),{})
            for h in e["head"]:
                if h not in idx: continue
                if family=="point": q=sp.Rational(e["gain"])
                elif family=="declared": q=sp.Rational(e.get("gain_factor", "1"))*syms[e["parameter"]] if e.get("free",True) else sp.Rational(e["gain"])
                elif family=="occurrence": q=sp.Symbol(f"o_{k}_{j}")
                elif family=="independent_heads": q=sp.Symbol(f"h_{k}_{j}_{h}")
                elif family=="interaction":
                    q=sp.Symbol("i_"+str(tuple(e["tail"]))+"_"+str(tuple(e["head"])))
                else: raise ValueError(family)
                col[idx[h]]=col.get(idx[h],sp.Integer(0))+q
        groups.extend(columns.values())
    M=sp.SparseMatrix(len(rows),len(groups),{(i,j):v for j,col in enumerate(groups) for i,v in col.items()})
    return M,rows

class RationalColumnSpace:
    """Exact sparse rational elimination, reusable across successive block columns."""
    def __init__(self, rows, budget=None):
        self.rows=rows;self.budget=budget or Budget();self.basis={}

    @property
    def rank(self):return len(self.basis)

    def copy(self):
        other=RationalColumnSpace(self.rows,self.budget)
        other.basis=self.basis.copy()  # existing normalized vectors are never mutated
        return other

    def matrix(self):
        return sp.SparseMatrix(self.rows,self.rank,{(i,j):v for j,col in enumerate(self.basis.values()) for i,v in col.items()})

    def add(self,M):
        if M.rows!=self.rows:raise ValueError("column-space row count mismatch")
        columns={}
        for (i,j),v in M.todok().items():columns.setdefault(j,{})[i]=v
        return self.add_columns(columns.get(j,{}) for j in range(M.cols))

    def add_columns(self,columns):
        for column in columns:
            self.budget.tick();col=dict(column)
            while col:
                self.budget.tick();pivot=min(col);value=col[pivot]
                if pivot not in self.basis:
                    self.basis[pivot]={i:v/value for i,v in col.items()};break
                for i,v in self.basis[pivot].items():
                    new=col.get(i,sp.Integer(0))-value*v
                    if new==0:col.pop(i,None)
                    else:col[i]=new
            if self.rank==self.rows:break
        return self.rank


def rank_exact(M,budget=None):
    """Exact sparse rational column elimination; no numerical tolerance."""
    return RationalColumnSpace(M.rows,budget).add(M)

def prepare_point_columns(case,budget=None):
    require_piecewise_constant(case, "algebra.prepare_point_columns")
    budget=budget or Budget(); prepared=[]
    for snap in case["snapshots"]:
        columns={}
        for edge in snap:
            budget.tick(); col=columns.setdefault(tuple(edge["tail"]),{})
            q=sp.Rational(edge["gain"])
            for h in edge["head"]:col[h]=col.get(h,sp.Integer(0))+q
        prepared.append(tuple((frozenset(t),col) for t,col in columns.items()))
    return tuple(prepared)


def screen(case, D=None, budget=None, timings=None, prepared=None, *, states=None):
    require_piecewise_constant(case, "algebra.screen")
    from time import perf_counter
    budget=budget or Budget(); D=case["drivers"] if D is None else sorted(D)
    start=perf_counter() if timings is not None else None
    if states is None:states=activation(case,D,budget)
    if timings is not None:
        after_activation=perf_counter()
    if prepared is None:
        M,_=incidence(case,D,True,"point",budget,states)
        active_columns=M.cols
        if timings is not None:after_assembly=perf_counter()
        r=rank_exact(M,budget)
    else:
        Dset=set(D);rows={v:i for i,v in enumerate(v for v in range(case['n']) if v not in Dset)}
        columns=[]
        for cols,state in zip(prepared,states):
            for tail,col in cols:
                budget.tick()
                if tail<=state:columns.append({rows[h]:q for h,q in col.items() if h in rows})
        active_columns=len(columns)
        if timings is not None:after_assembly=perf_counter()
        r=RationalColumnSpace(len(rows),budget).add_columns(columns)
    if timings is not None:
        timings.update(activation=after_activation-start, incidence=after_assembly-after_activation,
                       rational_rank=perf_counter()-after_assembly)
    upper=min(len(states[-1]),len(D)+r,case["n"])
    return {"rho_upper":upper,"activation":[sorted(s) for s in states],"active_incidence_rank":r,
            "active_columns":active_columns,"scope":"fixed_realization_all_admissible_controls"}

def scc_sources(case):
    n=case["n"]; adj=[set() for _ in range(n)];rev=[set() for _ in range(n)]
    for snap in case["snapshots"]:
        for e in snap:
            for u in e["tail"]:
                for v in e["head"]:
                    if u!=v: adj[u].add(v);rev[v].add(u)
    seen=set();order=[]
    for root in range(n):
        if root in seen:continue
        stack=[(root,False)]
        while stack:
            v,exit_flag=stack.pop()
            if exit_flag:order.append(v);continue
            if v in seen:continue
            seen.add(v);stack.append((v,True))
            stack.extend((w,False) for w in sorted(adj[v],reverse=True) if w not in seen)
    comps=[];which={}
    for root in reversed(order):
        if root in which:continue
        c=set();todo=[root];which[root]=len(comps)
        while todo:
            v=todo.pop();c.add(v)
            for w in rev[v]:
                if w not in which:which[w]=len(comps);todo.append(w)
        comps.append(c)
    entering={which[v] for u in range(n) for v in adj[u] if which[u]!=which[v]}
    return [c for i,c in enumerate(comps) if i not in entering]

def driver_topology_lower(case,budget=None):
    require_piecewise_constant(case, "algebra.driver_topology_lower")
    budget=budget or Budget(); n=case["n"];Dsrc=mandatory(case)
    states=activation(case,Dsrc,budget)
    delta=int(len(states[-1])<n)
    sources=scc_sources(case);seed=0;covered=set()
    details=[]
    which={v:i for i,W in enumerate(sources) for v in W}
    arities=[len(W) for W in sources]
    for snap in case["snapshots"]:
        for edge in snap:
            budget.tick()
            for v in set(edge["head"])-set(edge["tail"]):
                if v in which:arities[which[v]]=min(arities[which[v]],len(edge["tail"]))
    for W,r in zip(sources,arities):
        need=max(r,len(Dsrc&W))
        seed+=need;covered|=W;details.append({"nodes":sorted(W),"r_seed":r,"need":need})
    seed+=len(Dsrc-covered)
    return {"m_lower":max(1,len(Dsrc)+delta,seed),"mandatory":sorted(Dsrc),"chronological_obstruction":delta,
            "c_seed":seed,"source_sccs":details}

def driver_lower(case,budget=None):
    require_piecewise_constant(case, "algebra.driver_lower")
    budget=budget or Budget();base=driver_topology_lower(case,budget)
    M,_=incidence(case,base['mandatory'],False,'point',budget);rank=rank_exact(M,budget)
    return dict(base,m_lower=max(base['m_lower'],case['n']-rank),nonmandatory_full_column_rank=rank)

def common_invariants(case,D,degree,budget=None):
    """Exact common polynomial first integrals; finite degree is an upper-certificate search."""
    require_piecewise_constant(case, "algebra.common_invariants")
    budget=budget or Budget()
    if degree==1:
        M,rows=incidence(case,D,False,"point",budget)
        rank=rank_exact(M,budget)
        return {"rho_upper":len(D)+rank,"degree_searched":1,
                "linear_independent_constraints":len(rows)-rank,
                "scope":"exact_common_linear_first_integrals_via_left_kernel_dimension"}
    x,_,fs,_=fields(case)
    Z=[v for v in range(case["n"]) if v not in set(D)]
    monomials=[]
    for d in range(1,degree+1):
        for combo in itertools.combinations_with_replacement(Z,d):
            budget.tick();monomials.append(sp.prod(x[v] for v in combo))
    if not monomials:return {"rho_upper":case["n"],"polynomials":[],"degree_searched":degree}
    constraints=[]
    for f in fs:
        polys=[sp.Poly(sum(sp.diff(p,x[i])*f[i] for i in range(case["n"])),*x)
               for p in monomials]
        support=sorted(set().union(*(set(p.monoms()) for p in polys)))
        constraints.extend([[p.coeff_monomial(m) for p in polys] for m in support])
        budget.tick(len(monomials))
    A=sp.Matrix(constraints) if constraints else sp.zeros(0,len(monomials))
    basis=A.nullspace()
    inv=[sp.expand(sum(c*p for c,p in zip(vec,monomials))) for vec in basis]
    linear=[p for p in inv if sp.Poly(p,*x).total_degree()==1]
    linear_rank=int(sp.Matrix([[sp.diff(p,v) for v in x] for p in linear]).rank()) if linear else 0
    upper=case["n"]-max(linear_rank,int(bool(inv)))
    return {"rho_upper":upper,"polynomials":[str(p) for p in inv],
            "linear_independent_constraints":linear_rank,"degree_searched":degree,
            "scope":"common_first_integrals_all_windows_all_inputs"}

def duration_ideal(case, symbolic=False,budget=None,checkpoint=None):
    """Full theorem implementation on x,Y (n+n*n), no state elimination.

    Closure is complete only when every Lie derivative reduces to zero.
    Intermediate nonzero evaluation is a valid positive duration-existence witness.
    """
    require_piecewise_constant(case, "algebra.duration_ideal")
    budget=budget or Budget();n=case["n"];D=case["drivers"]
    x,params,fs,_=fields(case,symbolic)
    ys=sp.symbols("y0:"+str(n*n));Y=sp.Matrix(n,n,ys);z=tuple(x)+tuple(ys)
    variables=z+tuple(params.values()) if symbolic else z
    if checkpoint:checkpoint({"predicate":"structural_family" if symbolic else "duration_existence",
                              "answer":None,"closure_complete":False,"augmented_states":len(z),
                              "determinant_constructed":False,"trace":[]})
    base=sp.expand(Y.det(method="domain-ge"))
    budget.tick()
    generators=[base];trace=[]
    if checkpoint:checkpoint({"predicate":"structural_family" if symbolic else "duration_existence",
                              "answer":None,"closure_complete":False,"augmented_states":len(z),
                              "determinant_constructed":True,"trace":[]})
    zero={v:0 for v in z}
    for k in reversed(range(len(fs))):
        f=fs[k];drift=sp.Matrix.vstack(f,sp.Matrix(n*n,1,list(f.jacobian(x)*Y)))
        vectors=[drift]
        for d in D:
            v=sp.zeros(len(z),1);v[d]=1;vectors.append(v)
        for d in D:
            for j in range(n):
                v=sp.zeros(len(z),1);v[n+d*n+j]=1;vectors.append(v)
        G=sp.groebner(generators,*variables,order="grevlex",domain=sp.QQ)
        rounds=0
        while True:
            budget.tick();new=[]
            for g in G.polys:
                expr=g.as_expr();grad=[sp.diff(expr,v) for v in z]
                for vector in vectors:
                    budget.tick()
                    derivative=sp.expand(sum(a*b for a,b in zip(grad,vector)))
                    rem=G.reduce(derivative)[1]
                    if rem!=0:new.append(rem)
            rounds+=1
            if not new:break
            G=sp.groebner([g.as_expr() for g in G.polys]+new,*variables,
                         order="grevlex",domain=sp.QQ)
            if k==0:
                for g in G.polys:
                    v=sp.expand(g.as_expr().subs(zero))
                    if v!=0:
                        return {"predicate":"duration_existence" if not symbolic else "structural_family",
                                "answer":True,"case_sha256":dynamic_hash(case),
                                "witness":str(g.as_expr()),"evaluation":str(v),
                                "closure_complete":False,"rounds":rounds,
                                "specified_duration_answer":None}
        generators=[g.as_expr() for g in G.polys]
        trace.append({"window":k,"rounds":rounds,"generators":[str(g) for g in generators]})
        if checkpoint:checkpoint({"predicate":"structural_family" if symbolic else "duration_existence",
                                  "answer":None,"closure_complete":False,"trace":trace,
                                  "specified_duration_answer":None})
    values=[sp.expand(g.subs(zero)) for g in generators]
    return {"predicate":"structural_family" if symbolic else "duration_existence",
            "answer":any(v!=0 for v in values),"closure_complete":True,"trace":trace,
            "evaluations":[str(v) for v in values],"specified_duration_answer":None,
            "case_sha256":dynamic_hash(case)}

