"""Time-aware degree profiles and budget-conditioned marginal features."""
from collections import defaultdict
from fractions import Fraction as Q
import random,math
from .model import seed_for
from .algebra import activation,mandatory,incidence,rank_exact,prepare_point_columns,screen
from .scale_features import topology
from .story_networks import average


def node_features(c,budget):
    n=c['n'];L=len(c['snapshots']);ts=list(map(Q,c['durations']));T=sum(ts);centers=[];a=Q(0)
    for t in ts:centers.append((a+t/2)/T);a+=t
    h=[[0]*L for _ in range(n)];tail=[[0]*L for _ in range(n)];multi=[[0]*L for _ in range(n)];union=set()
    for k,s in enumerate(c['snapshots']):
        for e in s:
            budget.tick();union.add((tuple(e['tail']),tuple(e['head'])))
            for v in e['tail']:tail[v][k]+=1;multi[v][k]+=len(e['tail'])>1
            for v in set(e['head'])-set(e['tail']):h[v][k]+=1
    def center(z):
        weights=[v*t for v,t in zip(z,ts)];return sum(w*t for w,t in zip(weights,centers))/sum(weights) if sum(weights) else None
    rows=[];must=mandatory(c)
    for v in range(n):
        a,b=center(h[v]),center(tail[v]);rows.append(dict(node=v,mandatory=v in must,head_profile=h[v],tail_profile=tail[v],head=sum(h[v]),tail=sum(tail[v]),union_head=sum(v in H and v not in A for A,H in union),union_tail=sum(v in A for A,H in union),head_weighted=str(sum(k*t for k,t in zip(h[v],ts))/T),tail_weighted=str(sum(k*t for k,t in zip(tail[v],ts))/T),head_center=str(a) if a is not None else None,tail_center=str(b) if b is not None else None,lag=str(a-b) if a is not None and b is not None else None,multi_tail=sum(multi[v]),late_pairs=sum(tail[v][i]*h[v][j] for i in range(L) for j in range(i+1,L)),total_pairs=sum(h[v])*sum(tail[v])))
    return rows


def features(models,cfg,budget,seed,checkpoint):
    n=models['original']['n'];A=models['static'];out={'nodes':{},'network':{},'references':[],'marginals':[]}
    for m,c in models.items():
        out['nodes'][m]=node_features(c,budget);out['network'][m]=topology(c,budget);checkpoint(out)
    prep={m:prepare_point_columns(c,budget) for m,c in models.items()};rng=random.Random(seed)
    # Uniform ALL-node sets with identical node subsets in every comparison.
    for b in sorted({max(1,min(n-1,math.ceil(Q(x)*n))) for x in cfg['budget_fractions']}):
        for j in range(cfg['reference_draws']):
            D=sorted(rng.sample(range(n),b));ref={}
            for m,c in models.items():
                budget.tick();a=activation(c,D,budget);s=screen(c,D,budget,prepared=prep[m],states=a)
                ref[m]=dict(activation=len(a[-1]),rank=s['rho_upper'],incidence=s['active_incidence_rank'])
                if m=='original':
                    M,_=incidence(c,D,True,'point',budget,[activation(A,D,budget)[-1]]*len(c['snapshots']));ref[m]['unrestricted_rank']=rank_exact(M,budget)
            out['references'].append(dict(b=b,draw=j,drivers=D,models=ref))
            # fixed, predeclared number of draws for ALL eligible nodes (no effect-based pruning)
            if j<cfg['marginal_draws']:
                for v in range(n):
                    if v in D:continue
                    row=dict(b=b,draw=j,node=v,models={})
                    for m,c in models.items():
                        a=activation(c,D+[v],budget);s=screen(c,D+[v],budget,prepared=prep[m],states=a)
                        row['models'][m]=dict(activation=len(a[-1])-ref[m]['activation'],rank=s['rho_upper']-ref[m]['rank'])
                    out['marginals'].append(row)
            checkpoint(out)
    return out
