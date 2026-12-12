"""Network generation and paired interventions, never reductions of an input case."""
from __future__ import annotations
import copy
import itertools
import math
import random
from fractions import Fraction as Q
from collections import Counter
from .model import validate, seed_for, Budget
from .algebra import mandatory,scc_sources,incidence,rank_exact

def make_edge(T,H,label,gain="1",**metadata):
    return dict(tail=sorted(T),head=sorted(H),parameter=label,gain=str(gain),**metadata)

def generate(n,L,density,tail_sizes,head_sizes,family,seed,total_duration="4",
             overlap_probability=0.2,recurrence_probability=0.25):
    if n<5 or n>100:raise ValueError("main synthetic design requires 5<=n<=100")
    if family not in ("random","hub","modular","broadcast","dag"):raise ValueError("unknown generator family")
    rng=random.Random(seed);snaps=[];previous=[]
    order=list(range(n));rng.shuffle(order)
    module={v:int(4*j/n) for j,v in enumerate(order)}
    for k in range(L):
        edges=[]
        for j in range(math.ceil(Q(str(density))*n)):
            pairs=[(q,h) for q in tail_sizes for h in head_sizes if 1<=q<=n and 1<=h<=n
                   and (family!="dag" or q+h<=n)]
            if not pairs:raise ValueError("requested cardinalities cannot occur in this generator")
            q,h=rng.choice(pairs)
            pool=list(range(n))
            if family=="modular" and rng.random()<0.8:
                chosen=rng.randrange(4);pool=[v for v in pool if module[v]==chosen]
                if len(pool)<max(q,h):pool=list(range(n))
            if family=="hub":
                # A declared generator distribution, not removal of low-degree vertices.
                def sample_weighted(count,available):
                    ans=[]
                    for _ in range(count):
                        weights=[1/(1+order.index(v)) for v in available]
                        v=rng.choices(available,weights=weights,k=1)[0]
                        ans.append(v);available.remove(v)
                    return ans
                T=sample_weighted(q,pool.copy())
            else:T=rng.sample(pool,q)
            if family=="dag":
                # Each snapshot has its own full-node order; cross-window cycles remain possible.
                if j==0:rng.shuffle(order)
                split=rng.randrange(q,n-h+1)
                before=order[:split];after=order[split:]
                T=rng.sample(before,q);H=rng.sample(after,h)
            else:
                candidates=pool if rng.random()<overlap_probability else [v for v in pool if v not in T]
                if len(candidates)<h:candidates=pool
                H=rng.sample(candidates,h)
            if family=="broadcast" and j%3 and edges:
                H=list(edges[-1]["head"])
            if previous and rng.random()<recurrence_probability:
                old=rng.choice(previous);T,H=old["tail"],old["head"]
            if family=="dag":
                pos={v:i for i,v in enumerate(order)}
                if any(pos[t]>=pos[h] for t in T for h in H):
                    split=rng.randrange(q,n-h+1)
                    T=rng.sample(order[:split],q)
                    H=rng.sample(order[split:],h)
            edges.append(make_edge(T,H,f"w_{k}_{j}",physical_id=str((tuple(T),tuple(H)))))
        snaps.append(edges);previous=edges
    observed=[e for snap in snaps for e in snap]
    earlier=set();recurrent=0
    for snap in snaps:
        keys=[(tuple(e["tail"]),tuple(e["head"])) for e in snap]
        recurrent+=sum(k in earlier for k in keys);earlier.update(keys)
    actual={"occurrences":len(observed),"tail_size_histogram":dict(Counter(str(len(e["tail"])) for e in observed)),
            "head_size_histogram":dict(Counter(str(len(e["head"])) for e in observed)),
            "overlapping_occurrences":sum(bool(set(e["tail"])&set(e["head"])) for e in observed),
            "repeated_from_earlier_windows":recurrent}
    return validate({"n":n,"snapshots":snaps,"durations":[str(Q(total_duration)/L)]*L,"drivers":[],
                     "metadata":{"source":"synthetic","family":family,"seed":seed,"density":str(density),
                                 "requested_tail_sizes":tail_sizes,"requested_head_sizes":head_sizes,
                                 "overlap_probability":overlap_probability,"recurrence_probability":recurrence_probability,
                                 "overlap_sampling":"full_pool_with_probability_p; otherwise_disjoint_if_feasible; forced_full_pool_if_cardinalities_require_overlap",
                                 "requested_cardinalities_never_truncated":True,"generator_realization":actual}})

def weight_family(case,family,seed):
    c=copy.deepcopy(case);rng=random.Random(seed);values={}
    for k,snap in enumerate(c["snapshots"]):
        out=[]
        for j,e in enumerate(snap):
            e.pop("gain_factor", None)
            base=f"o_{k}_{j}"
            if family=="unit":label=base;value="1"
            elif family=="independent":label=base;value=str(rng.choice([Q(1,2),Q(1),Q(2),Q(3)]))
            elif family=="shared_interaction":
                label="p_"+str((tuple(e["tail"]),tuple(e["head"])))
                if label not in values:values[label]=str(rng.choice([Q(1,2),Q(1),Q(2),Q(3)]))
                value=values[label]
            elif family=="tied_all":label="shared_all";value="1"
            elif family=="independent_heads":
                for h in e["head"]:
                    x=copy.deepcopy(e);x["head"]=[h];x["parameter"]=base+"_head_"+str(h)
                    x["free"]=True
                    x["gain"]=str(rng.choice([Q(1,2),Q(1),Q(2),Q(3)]));out.append(x)
                continue
            else:raise ValueError(family)
            e["parameter"],e["gain"]=label,value;e["free"]=family!="unit";out.append(e)
        c["snapshots"][k]=out
    c.setdefault("metadata",{})["weight_family"]=family
    return validate(c)

def split_equivalent(case):
    c=copy.deepcopy(case)
    c["snapshots"]=[[dict(e,head=[h]) for e in snap for h in e["head"]] for snap in c["snapshots"]]
    return validate(c)

def refine_identical(case,factor=2):
    c=copy.deepcopy(case);s=[];dur=[]
    for snap,t in zip(c["snapshots"],c["durations"]):
        for _ in range(factor):s.append(copy.deepcopy(snap));dur.append(str(Q(t)/factor))
    c["snapshots"],c["durations"]=s,dur
    return validate(c)

def reorder(case,order,attach_durations=True):
    if sorted(order)!=list(range(len(case["snapshots"]))):raise ValueError("not a permutation")
    c=copy.deepcopy(case);c["snapshots"]=[copy.deepcopy(case["snapshots"][i]) for i in order]
    if attach_durations:c["durations"]=[case["durations"][i] for i in order]
    c.setdefault("metadata",{})["permutation"]=list(order)
    c["metadata"]["duration_attachment"]="snapshot" if attach_durations else "time_slot"
    event_ids = case.get("metadata", {}).get("window_event_ids")
    if event_ids is not None:
        c["metadata"]["window_event_ids"] = [event_ids[i].copy() for i in order]
    return validate(c)

def order_list(L,count,seed,exhaustive=False):
    if exhaustive:
        yield from itertools.permutations(range(L));return
    target=min(count,math.factorial(L));seen=set();rng=random.Random(seed)
    initial=[tuple(range(L)),tuple(reversed(range(L)))]
    for order in initial:
        if len(seen)>=target:return
        if order not in seen:seen.add(order);yield order
    while len(seen)<target:
        order=list(range(L));rng.shuffle(order);order=tuple(order)
        if order not in seen:seen.add(order);yield order

def duration_profile(case,index,count):
    c=copy.deepcopy(case);L=len(c["snapshots"]);T=sum(map(Q,c["durations"]),Q(0))
    if L==1:return c
    # Positive rational profile, all other windows share remaining time.
    first=T*Q(index+1,count+1)
    c["durations"]=[str(first)]+[str((T-first)/(L-1))]*(L-1)
    return validate(c)

def aggregate(case,kind):
    c=copy.deepcopy(case);T=sum(map(Q,c["durations"]),Q(0));snaps=c["snapshots"]
    if kind=="average":
        from .story_networks import average
        return average(case)
    elif kind in ("union","intersection"):
        sets=[{(tuple(e["tail"]),tuple(e["head"])) for e in s} for s in snaps]
        keys=set.union(*sets) if kind=="union" else set.intersection(*sets)
        edges=[make_edge(t,h,"agg_"+str(j)) for j,(t,h) in enumerate(sorted(keys))]
    elif kind=="pairwise":
        edges=[]
        for k,snap in enumerate(snaps):
            for j,e in enumerate(snap):
                for t in e["tail"]:
                    for h in e["head"]:
                        edges.append(make_edge([t],[h],f"pw_{k}_{j}_{t}_{h}",
                                               Q(e["gain"])*Q(c["durations"][k])/T))
    else:raise ValueError(kind)
    c["snapshots"]=[edges];c["durations"]=[str(T)]
    c.setdefault("metadata",{})["aggregation"]=kind
    c["metadata"]["comparison_scope"]="different_vector_field_model"
    return validate(c)

def rewire(case,kind,seed,swaps,budget=None,*,swaps_per_occurrence=None):
    budget=budget or Budget();c=copy.deepcopy(case);rng=random.Random(seed)
    accepted=attempted=0;n=c["n"]
    if kind=="uniform":
        for snap in c["snapshots"]:
            for e in snap:
                t,h=len(e["tail"]),len(e["head"])
                shared=len(set(e["tail"])&set(e["head"]))
                nodes=rng.sample(range(n),t+h-shared)
                e["tail"]=sorted(nodes[:t])
                e["head"]=sorted(nodes[:shared]+nodes[t:])
        changed=sum(a["tail"]!=b["tail"] or a["head"]!=b["head"] for ss,tt in zip(case["snapshots"],c["snapshots"]) for a,b in zip(ss,tt))
        count=sum(len(s) for s in c["snapshots"])
        return validate(c),{"kind":kind,"preserves":"per_edge_tail_head_and_overlap_sizes","changed_occurrence_fraction":changed/count if count else None}
    if kind!="degree":raise ValueError(kind)
    for snap in c["snapshots"]:
        if len(snap)<2:continue
        attempts=swaps if swaps_per_occurrence is None else int(swaps_per_occurrence)*len(snap)
        for _ in range(attempts):
            budget.tick();attempted+=1
            a,b=rng.sample(range(len(snap)),2);role=rng.choice(["tail","head"])
            u=rng.choice(snap[a][role]);v=rng.choice(snap[b][role])
            if u==v or v in snap[a][role] or u in snap[b][role]:continue
            other="head" if role=="tail" else "tail"
            if (u in snap[a][other])!=(v in snap[a][other]) or (u in snap[b][other])!=(v in snap[b][other]):
                continue
            snap[a][role]=sorted((set(snap[a][role])-{u})|{v})
            snap[b][role]=sorted((set(snap[b][role])-{v})|{u});accepted+=1
    different = sum(a["tail"] != b["tail"] or a["head"] != b["head"]
                    for original, rewired in zip(case["snapshots"], c["snapshots"])
                    for a, b in zip(original, rewired))
    count = sum(len(snap) for snap in c["snapshots"])
    return validate(c),{"kind":kind,"attempted":attempted,"accepted":accepted,
                        "changed_occurrence_fraction":different/count if count else None,
                        "preserves":"per_snapshot_role_degrees_and_per_edge_role_and_overlap_sizes",
                        "connectivity_preserved":False,"independent_sample_claim":False}

def features(case,budget=None):
    n=case["n"];tail=[0]*n;head=[0]*n;weighted_tail=[Q(0)]*n;weighted_head=[Q(0)]*n
    sizes=[];head_sizes=[];physical=Counter()
    for snap,t in zip(case["snapshots"],case["durations"]):
        for e in snap:
            sizes.append(len(e["tail"]));head_sizes.append(len(e["head"]))
            physical[(tuple(e["tail"]),tuple(e["head"]))]+=1
            for v in e["tail"]:tail[v]+=1;weighted_tail[v]+=Q(t)*Q(e["gain"])
            for v in e["head"]:head[v]+=1;weighted_head[v]+=Q(t)*Q(e["gain"])
    from .exact_endpoint import snapshot_order,UnsupportedSnapshot
    depths=[]
    for snap in case["snapshots"]:
        try:
            order=snapshot_order(snap,n);depth=[0]*n;pred=[set() for _ in range(n)]
            for e in snap:
                for h in e["head"]:pred[h].update(e["tail"])
            for v in order:depth[v]=max((depth[u]+1 for u in pred[v]),default=0)
            depths.append(max(depth,default=0))
        except UnsupportedSnapshot:depths.append(None)
    overlap=sum(bool(set(e["tail"])&set(e["head"])) for snap in case["snapshots"] for e in snap)
    previous=set();cross=0
    for snap in case["snapshots"]:
        keys=[(tuple(e["tail"]),tuple(e["head"])) for e in snap]
        cross+=sum(key in previous for key in keys);previous.update(keys)
    labels=Counter(e["parameter"] for snap in case["snapshots"] for e in snap if e.get("free",True))
    C,_=incidence(case,(),False,"point",budget)
    return {"n":n,"L":len(case["snapshots"]),"occurrences":sum(physical.values()),
            "distinct_interactions":len(physical),"mandatory":sorted(mandatory(case)),
            "source_scc_count":len(scc_sources(case)),"unfiltered_incidence_rank":rank_exact(C,budget),
            "tail_degree":tail,"head_degree":head,"tail_exposure":list(map(str,weighted_tail)),
            "head_exposure":list(map(str,weighted_head)),
            "tail_sizes":sizes,"head_sizes":head_sizes,"overlapping_occurrences":overlap,"repeated_from_earlier_windows":cross,"snapshot_DAG_depths":depths,
            "maximum_tail_size":max(sizes,default=0),"maximum_head_size":max(head_sizes,default=0),
            "independent_parameter_count":len(labels),"shared_parameter_count":sum(v>1 for v in labels.values())}

def damage(case,kind,targets):
    c=copy.deepcopy(case);targets=set(targets);oldD=set(c["drivers"])
    if kind=="actuator":
        c["drivers"]=sorted(oldD-targets)
    elif kind in ("edge_occurrence","edge_physical"):
        new=[]
        for k,snap in enumerate(c["snapshots"]):
            new.append([e for j,e in enumerate(snap) if
                        ((k,j) if kind=="edge_occurrence" else
                         (tuple(e["tail"]),tuple(e["head"]))) not in targets])
        c["snapshots"]=new
    elif kind=="window":
        c["snapshots"]=[[] if k in targets else snap for k,snap in enumerate(c["snapshots"])]
    elif kind=="node":
        keep=[v for v in range(c["n"]) if v not in targets];mapping={v:i for i,v in enumerate(keep)}
        new=[]
        for snap in c["snapshots"]:
            edges=[]
            for e in snap:
                if set(e["tail"])&targets:continue
                H=set(e["head"])-targets
                if not H:continue
                x=copy.deepcopy(e);x["tail"]=[mapping[v] for v in e["tail"]]
                x["head"]=sorted(mapping[v] for v in H);edges.append(x)
            new.append(edges)
        c["n"]=len(keep);c["snapshots"]=new
        c["drivers"]=sorted(mapping[v] for v in oldD if v in mapping)
        node_ids=case.get("node_ids",range(case["n"]))
        c["node_ids"]=[node_ids[v] for v in keep]
    else:raise ValueError(kind)
    if c["n"]==0:raise ValueError("empty surviving state is outside the positive-n model")
    c.setdefault("metadata",{})["damage"]={"kind":kind,"targets":[list(t) if isinstance(t,tuple) else t for t in sorted(targets)],
                                        "tail_policy":"whole_interaction_removed_if_any_tail_fails"}
    return validate(c)


def redistribute_occurrences(case,L,seed,exposure_matched):
    """All original occurrences reassigned; exact fixed-realization comparison."""
    c=copy.deepcopy(case);T=sum(map(Q,c["durations"]),Q(0));rng=random.Random(seed)
    occurrences=[(k,j,e) for k,s in enumerate(case["snapshots"]) for j,e in enumerate(s)]
    rng.shuffle(occurrences);snaps=[[] for _ in range(L)];mapping=[]
    for p,(k,j,e) in enumerate(occurrences):
        target=p%L;x=copy.deepcopy(e)
        if exposure_matched:
            factor=Q(case["durations"][k])/(T/L)
            x["gain"]=str(Q(e["gain"])*factor)
            x["parameter"]=f"exposure_fixed_{k}_{j}";x.pop("gain_factor",None);x["free"]=False
            x["original_parameter"]=e["parameter"];x["known_exposure_scale"]=str(factor)
        snaps[target].append(x);mapping.append([k,j,target])
    c["snapshots"]=snaps;c["durations"]=[str(T/L)]*L
    c.setdefault("metadata",{})["window_redistribution"]={
        "original_occurrences":len(occurrences),"retained_occurrences":sum(map(len,snaps)),
        "total_duration":str(T),"exposure_matched":exposure_matched,"assignment":mapping,
        "scope":"specified_realization_only; no_generic_parameter_family_comparison",
        "gain_semantics":"exact_per_occurrence_integrated_exposure" if exposure_matched else "unchanged_instantaneous_gains"}
    return validate(c)


def role_intervention(case, change, seed):
    """Shift at most one role per occurrence; couple across repeated observed groups."""
    c=copy.deepcopy(case);changed=0;ineligible=0
    for snap in c["snapshots"]:
        for e in snap:
            T,H=set(e["tail"]),set(e["head"])
            source,target=(H,T) if change>0 else (T,H)
            if T&H or len(source)<2:
                ineligible+=1;continue
            if change:
                node=min(source,key=lambda v:seed_for(seed,sorted(T|H),v))
                source.remove(node);target.add(node);changed+=1
                e["tail"],e["head"]=sorted(T),sorted(H)
    c.setdefault("metadata",{})["role_intervention"]={"shift":change,"changed":changed,
        "ineligible":ineligible,"fixed":"event membership, count, time, gain and total role incidences"}
    return validate(c)

def linear_driver_pair(case):
    """Equal-size positive and codimension-one controls on the same static linear DAG."""
    from .exact_endpoint import snapshot_order
    if len(case["snapshots"]) != 1:
        raise ValueError("static linear calibration requires one snapshot")
    edges = case["snapshots"][0]
    n = case["n"]
    order = snapshot_order(edges, n)
    successors = [set() for _ in range(n)]
    for edge in edges:
        if len(edge["tail"]) != 1:
            raise ValueError("linear calibration requires singleton tails")
        successors[edge["tail"][0]].update(edge["head"])
    length = [1] * n
    parent = [None] * n
    for v in order:
        for w in sorted(successors[v]):
            if length[w] < length[v] + 1:
                length[w] = length[v] + 1
                parent[w] = v
    last = max(order, key=length.__getitem__)
    path = []
    while last is not None:
        path.append(last)
        last = parent[last]
    path.reverse()
    if len(path) < 2:
        return []
    outside = set(range(n)) - set(path)
    # The longest path starts at a source. Its strictly triangular drift
    # has a nonzero first subdiagonal. All off-path coordinates are driven.
    return [("full", sorted(outside | {path[0]})),
            ("near", sorted(outside | {path[1]}))]
