"""Validated full-state polynomial state/sensitivity integration.

Interval Picard inclusion proves existence on EVERY accepted step; a second
order integral Taylor enclosure includes its full remainder via the a-priori
tube. No feedback edge, node, monomial, or sensitivity column is discarded.
"""
from __future__ import annotations
from fractions import Fraction as Q
import numpy as np
from .model import ResourceLimit, Budget, require_piecewise_constant
from .verified_interval import scalar_bounds

class Box:
    def __init__(self,lo,hi=None):
        self.lo=np.asarray(lo,dtype=float)
        self.hi=np.asarray(self.lo if hi is None else hi,dtype=float)
        if self.lo.shape!=self.hi.shape or np.any(self.lo>self.hi):
            raise ValueError("invalid box")
        if not np.all(np.isfinite(self.lo)) or not np.all(np.isfinite(self.hi)):
            raise ResourceLimit("nonfinite_interval_enclosure")
    @classmethod
    def exact(cls,a):
        a=np.asarray(a,dtype=object);lo=np.empty(a.shape);hi=np.empty(a.shape)
        for index in np.ndindex(a.shape):lo[index],hi[index]=scalar_bounds(a[index])
        return cls(lo,hi)
    def add(self,b):
        return Box(np.nextafter(self.lo+b.lo,-np.inf),np.nextafter(self.hi+b.hi,np.inf))
    def mul(self,b):
        p=[a*c for a in (self.lo,self.hi) for c in (b.lo,b.hi)]
        return Box(np.nextafter(np.minimum.reduce(p),-np.inf),
                   np.nextafter(np.maximum.reduce(p),np.inf))
    def scale(self,q):
        return self.mul(Box.exact(q))
    def take(self,index):
        return Box(self.lo[index],self.hi[index])
    def strict_contains(self,b):
        return bool(np.all(self.lo<b.lo) and np.all(self.hi>b.hi))

def inflate(a):
    width=np.nextafter(a.hi-a.lo,np.inf)
    magnitude=np.maximum(np.abs(a.lo),np.abs(a.hi))
    r=np.nextafter(width/4+np.maximum(1,magnitude)*2.0**-30,np.inf)
    return Box(np.nextafter(a.lo-r,-np.inf),np.nextafter(a.hi+r,np.inf))

def join(a,b):
    return Box(np.minimum(a.lo,b.lo),np.maximum(a.hi,b.hi))

def rhs(case,edges,z,amplitude,drivers,segment,ncols,budget,column_map=None):
    n=case["n"];m=len(drivers)
    lo=np.zeros(z.lo.shape);hi=np.zeros(z.hi.shape)
    out=Box(lo,hi);x=z.take((slice(None),0));Y=z.take((slice(None),slice(1,None)))
    for j,d in enumerate(drivers):
        out.lo[d,0],out.hi[d,0]=scalar_bounds(Q(amplitude[j]))
        col=segment*m+j;target=col if column_map is None else column_map.get(col)
        if target is not None:out.lo[d,1+target]=1;out.hi[d,1+target]=1
    for e in edges:
        budget.tick()
        tail=e["tail"];gain=Q(e["gain"]);p=Box.exact(gain)
        for t in tail:
            budget.tick();p=p.mul(x.take(t))
        dp=Box(np.zeros(ncols),np.zeros(ncols))
        for t in tail:
            budget.tick();product=Box.exact(gain)
            for s in tail:
                if s!=t:product=product.mul(x.take(s))
            dp=dp.add(product.mul(Y.take(t)))
        for h in e["head"]:
            out.lo[h,0]=np.nextafter(out.lo[h,0]+p.lo,-np.inf)
            out.hi[h,0]=np.nextafter(out.hi[h,0]+p.hi,np.inf)
            out.lo[h,1:]=np.nextafter(out.lo[h,1:]+dp.lo,-np.inf)
            out.hi[h,1:]=np.nextafter(out.hi[h,1:]+dp.hi,np.inf)
    return Box(out.lo,out.hi)

def second_derivative(case,edges,tube,F,budget):
    n=case["n"];q=tube.lo.shape[1]-1
    x=tube.take((slice(None),0));Y=tube.take((slice(None),slice(1,None)))
    Fx=F.take((slice(None),0));FY=F.take((slice(None),slice(1,None)))
    out=Box(np.zeros(tube.lo.shape),np.zeros(tube.hi.shape))
    for e in edges:
        budget.tick();tail=e["tail"];g=Q(e["gain"])
        ax=Box.exact(0);ay=Box(np.zeros(q),np.zeros(q))
        for t in tail:
            budget.tick();p=Box.exact(g)
            for s in tail:
                if s!=t:p=p.mul(x.take(s))
            ax=ax.add(p.mul(Fx.take(t)));ay=ay.add(p.mul(FY.take(t)))
            for s in tail:
                if s==t:continue
                h=Box.exact(g)
                for v in tail:
                    if v!=t and v!=s:h=h.mul(x.take(v))
                ay=ay.add(h.mul(Fx.take(s)).mul(Y.take(t)))
        for h in e["head"]:
            out.lo[h,0]=np.nextafter(out.lo[h,0]+ax.lo,-np.inf)
            out.hi[h,0]=np.nextafter(out.hi[h,0]+ax.hi,np.inf)
            out.lo[h,1:]=np.nextafter(out.lo[h,1:]+ay.lo,-np.inf)
            out.hi[h,1:]=np.nextafter(out.hi[h,1:]+ay.hi,np.inf)
    return Box(out.lo,out.hi)

def enclose_endpoint(case,witness,steps_per_segment=32,max_steps=100000,
                     picard_iterations=32,budget=None,save_tubes=False):
    require_piecewise_constant(case, "nonlinear.enclose_endpoint")
    budget=budget or Budget();n=case["n"];D=case["drivers"]
    if len(witness)!=len(case["snapshots"]):raise ValueError("one witness window per snapshot required")
    if any(type(v) is not int or v<1 for v in (steps_per_segment,max_steps,picard_iterations)):
        raise ValueError("positive integer validated integration settings required")
    q=sum(len(w) for w in witness)*len(D);z=Box.exact(np.zeros((n,q+1),dtype=int))
    segment=0;accepted=0;proof=[]
    for k,window in enumerate(witness):
        if not window or sum((Q(s["length"]) for s in window),Q(0))!=Q(case["durations"][k]):
            raise ValueError("witness durations do not match")
        for spec in window:
            length=Q(spec["length"]);a=spec["amplitudes"]
            if length<=0 or len(a)!=len(D):raise ValueError("invalid witness")
            elapsed=Q(0);step=length/steps_per_segment
            while elapsed<length:
                budget.tick()
                if accepted>=max_steps:raise ResourceLimit("validated_ode_step_budget")
                h=min(step,length-elapsed)
                f0=rhs(case,case["snapshots"][k],z,a,D,segment,q,budget)
                tube=inflate(join(z,z.add(f0.scale(h))))
                valid=False
                for iteration in range(picard_iterations):
                    budget.tick()
                    fbox=rhs(case,case["snapshots"][k],tube,a,D,segment,q,budget)
                    # [0,h] is a scalar interval enclosing every time in this step.
                    tbox=Box(0,scalar_bounds(h)[1])
                    image=z.add(fbox.mul(tbox))
                    if tube.strict_contains(image):
                        valid=True;break
                    tube=inflate(join(tube,image))
                if not valid:
                    step=h/2
                    if step.denominator.bit_length()>4096:
                        raise ResourceLimit("validated_ode_step_underflow")
                    continue
                fbox=rhs(case,case["snapshots"][k],tube,a,D,segment,q,budget)
                second=second_derivative(case,case["snapshots"][k],tube,fbox,budget)
                nxt=z.add(f0.scale(h)).add(second.scale(h*h/2))
                # Both enclosures are valid: intersecting them cannot discard a solution.
                euler=z.add(fbox.scale(h))
                nxt=Box(np.maximum(nxt.lo,euler.lo),np.minimum(nxt.hi,euler.hi))
                if save_tubes:
                    proof.append({"window":k,"segment":segment,"offset":str(elapsed),"step":str(h),
                                  "tube_lo":tube.lo.tolist(),"tube_hi":tube.hi.tolist(),
                                  "picard_iterations":iteration+1})
                z=nxt;elapsed+=h;accepted+=1
            segment+=1
    return {"state_lo":z.lo[:,0].tolist(),"state_hi":z.hi[:,0].tolist(),
            "jacobian_lo":z.lo[:,1:].tolist(),"jacobian_hi":z.hi[:,1:].tolist(),
            "accepted_steps":accepted,"picard_tubes":proof,
            "proof":"strict_interval_Picard_inclusion_and_second_order_integral_Taylor_remainder",
            "steps_per_segment":steps_per_segment,"max_steps":max_steps,
            "picard_iterations":picard_iterations}

