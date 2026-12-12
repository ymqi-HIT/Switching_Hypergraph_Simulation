"""High-order interval Taylor enclosure of the complete state and sensitivities.

No truncation is a proof by itself: every step uses Picard existence and a
full interval Taylor remainder evaluated over the enclosing trajectory tube.
All interval arithmetic is outward rounded using the existing Box primitive.
"""
from fractions import Fraction as Q
import numpy as np
from .model import Budget, ResourceLimit, require_piecewise_constant
from .nonlinear import Box, inflate, join, rhs
from .verified_interval import check_binary64, scalar_bounds


def coefficients(case,edges,initial,amp,D,segment,q,order,budget,column_map=None):
    n=case['n'];shape=initial.lo.shape;C=[initial]
    gains=[(e['tail'],e['head'],Box.exact(Q(e['gain']))) for e in edges]
    def zeros(s):return Box(np.zeros(s),np.zeros(s))
    def dual(a,b):
        x=a.take(0);y=b.take(0);v=x.mul(y);g=a.take(slice(1,None)).mul(y).add(x.mul(b.take(slice(1,None))))
        return Box(np.concatenate(([v.lo.item()],g.lo)),np.concatenate(([v.hi.item()],g.hi)))
    for d in range(order):
        budget.tick();F=zeros(shape)
        if d==0:
            for j,v in enumerate(D):
                F.lo[v,0],F.hi[v,0]=scalar_bounds(Q(amp[j]))
                col=segment*len(D)+j
                target=col if column_map is None else column_map.get(col)
                if target is not None:F.lo[v,1+target]=F.hi[v,1+target]=1
        for tail,head,gain in gains:
            budget.tick();prod=[Box.exact(np.array([1]+[0]*q,dtype=int))]
            for v in tail:
                new=[]
                for j in range(d+1):
                    # All powers through degree d; omitted higher powers cannot
                    # contribute to a lower Taylor coefficient.
                    acc=zeros(q+1)
                    for k in range(min(j,len(prod)-1)+1):
                        budget.tick();acc=acc.add(dual(prod[k],C[j-k].take(v)))
                    new.append(acc)
                prod=new
            value=prod[d].mul(gain)
            for h in head:
                f=F.take(h).add(value);F.lo[h]=f.lo;F.hi[h]=f.hi
        C.append(F.scale(Q(1,d+1)))
    return C


def enclose(case,witness,*,order=5,steps_per_segment=4,max_steps=4096,picard_iterations=24,budget=None,columns=None):
    require_piecewise_constant(case,'validated_taylor.enclose');check_binary64();budget=budget or Budget()
    if type(order) is not int or not 3<=order<=8 or any(type(v) is not int or v<1 for v in (steps_per_segment,max_steps,picard_iterations)):raise ValueError('invalid Taylor settings')
    n=case['n'];D=case['drivers'];total=sum(map(len,witness))*len(D)
    if columns is not None and (not isinstance(columns,list) or not columns or len(set(columns))!=len(columns) or any(type(i) is not int or not 0<=i<total for i in columns)):raise ValueError('invalid pulse-column projection')
    q=total if columns is None else len(columns);column_map=None if columns is None else {j:i for i,j in enumerate(columns)}
    z=Box.exact(np.zeros((n,q+1),dtype=int));segment=accepted=0
    def deriv(edges,z,amp,segment):
        return rhs(case,edges,z,amp,D,segment,q,budget,column_map)
    if len(witness)!=len(case['snapshots']):raise ValueError('witness window count mismatch')
    for k,window in enumerate(witness):
        if not window or sum((Q(s['length']) for s in window),Q(0))!=Q(case['durations'][k]):raise ValueError('witness duration mismatch')
        for spec in window:
            length=Q(spec['length']);amp=spec['amplitudes']
            if length<=0 or len(amp)!=len(D):raise ValueError('invalid segment')
            elapsed=Q(0);step=length/steps_per_segment;edges=case['snapshots'][k]
            while elapsed<length:
                budget.tick()
                if accepted>=max_steps:raise ResourceLimit('Taylor step cap')
                h=min(step,length-elapsed);f0=deriv(edges,z,amp,segment);tube=inflate(join(z,z.add(f0.scale(h))))
                for _ in range(picard_iterations):
                    budget.tick();fbox=deriv(edges,tube,amp,segment);image=z.add(fbox.mul(Box(0,scalar_bounds(h)[1])))
                    if tube.strict_contains(image):break
                    tube=inflate(join(tube,image))
                else:
                    step=h/2
                    if step.denominator.bit_length()>4096:raise ResourceLimit('Taylor step underflow')
                    continue
                low=coefficients(case,edges,z,amp,D,segment,q,order-1,budget,column_map);remainder=coefficients(case,edges,tube,amp,D,segment,q,order,budget,column_map)[-1]
                nxt=low[-1]
                for term in reversed(low[:-1]):nxt=term.add(nxt.scale(h))
                nxt=nxt.add(remainder.scale(h**order));euler=z.add(fbox.scale(h))
                z=Box(np.maximum(nxt.lo,euler.lo),np.minimum(nxt.hi,euler.hi));elapsed+=h;accepted+=1
            segment+=1
    return dict(jacobian_lo=z.lo[:,1:].tolist(),jacobian_hi=z.hi[:,1:].tolist(),state_lo=z.lo[:,0].tolist(),state_hi=z.hi[:,0].tolist(),accepted_steps=accepted)


def certify(case,witness,options,budget):
    from .certificates import select_minor
    from .model import dynamic_hash
    box=enclose(case,witness,budget=budget,**options);cert=select_minor(box['jacobian_lo'],box['jacobian_hi'],budget)
    return dict(cert,kind='validated_taylor_endpoint',case_sha256=dynamic_hash(case),witness=witness,integrator=options,scope='fixed_duration_dimension_lower_bound')
