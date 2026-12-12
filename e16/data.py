"""Lossless raw ingestion; explicit temporal/orientation model construction."""
from __future__ import annotations
import csv
from datetime import datetime
from decimal import Decimal, InvalidOperation
import gzip
import hashlib
import itertools
import json
import random
import tarfile
from collections import Counter
from contextlib import ExitStack
from fractions import Fraction as Q
from pathlib import Path
from .model import validate,seed_for,resolve_path,logical_path
from .design import make_edge

UNDIRECTED_DATASETS=("congress-bills","contact-high-school","contact-primary-school","email-Enron",
                     "email-Eu","NDC-classes","threads-ask-ubuntu")
DFA_CONDITIONS=("naive","prime","lin28+","lin28-")
DFA_CONDITION_DATASETS=tuple(f"DFA_hyperedges_{c}" for c in DFA_CONDITIONS)
DIRECTED_DATASETS=("Witvliet_hyperedges","SoCal_hyperedges")+DFA_CONDITION_DATASETS
DATASETS=UNDIRECTED_DATASETS+DIRECTED_DATASETS

DIRECTED_DATASET_FILES={
    "Witvliet_hyperedges":"Witvliet_hyperedges.txt",
    "SoCal_hyperedges":"SoCal_hyperedges.txt",
    "DFA_hyperedges":"DFA_hyperedges.csv",
    **{f"DFA_hyperedges_{c}":"DFA_hyperedges.csv" for c in DFA_CONDITIONS},
}
_DFA_DATASET_CONDITION={f"DFA_hyperedges_{c}":c for c in DFA_CONDITIONS}
_DIRECTED_FILE_ALIASES={
    "Witvliet_hyperedges":"Witvliet_hyperedges",
    "Witvliet_hyperedges.txt":"Witvliet_hyperedges",
    "SoCal_hyperedges":"SoCal_hyperedges",
    "SoCal_hyperedges.txt":"SoCal_hyperedges",
    "DFA_hyperedges":"DFA_hyperedges",
    "DFA_hyperedges.csv":"DFA_hyperedges",
    **{f"DFA_hyperedges_{c}":f"DFA_hyperedges_{c}" for c in DFA_CONDITIONS},
}
_DFA_CONDITION_ORDER=DFA_CONDITIONS

BUILD_ORIENTATIONS = frozenset(("uniform_partition", "uniform_size", "event_varying_partition",
                                "single_tail", "event_single_tail", "single_head", "two_tail",
                                "native_roles"))

def canonical_dataset_name(name):
    value = str(name)
    archive_name = value.removesuffix(".tar.gz")
    if archive_name in UNDIRECTED_DATASETS:
        return archive_name
    return _DIRECTED_FILE_ALIASES.get(value, value)


def resolve_dataset_root(root, dataset=None):
    """Accept the data directory itself, its project, or their common parent."""
    root = resolve_path(root).expanduser()
    candidates = (root, root / "dataset", root / "Switching_Hypergraph_V17" / "dataset")
    native_files = set(DIRECTED_DATASET_FILES.values())
    temporal = UNDIRECTED_DATASETS
    if dataset is not None:
        name = canonical_dataset_name(dataset)
        if name in DIRECTED_DATASET_FILES:
            native_files, temporal = {DIRECTED_DATASET_FILES[name]}, ()
        else:
            native_files, temporal = set(), (name,)
    for candidate in candidates:
        if any((candidate / name).is_file() for name in native_files) or any(
            (candidate / (name + ".tar.gz")).is_file() or (candidate / name).is_dir()
            for name in temporal
        ):
            return candidate
    raise FileNotFoundError(
        f"no dataset files for {dataset or 'the recognized sources'} under {root}; "
        "pass the directory containing the archives or native directional files"
    )


def dataset_source_family(name):
    """Group conditions that share an underlying source."""
    canonical = canonical_dataset_name(name)
    return "DFA" if canonical == "DFA_hyperedges" or canonical in DFA_CONDITION_DATASETS else canonical

def is_native_directed_dataset(name):
    return canonical_dataset_name(name) in DIRECTED_DATASET_FILES

def file_sha(path):
    h=hashlib.sha256()
    with resolve_path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def _parse_tail_head_pair(text, line_no, path):
    if " : " not in text:
        raise ValueError(f"{path}:{line_no}: expected 'tail : head' separator")
    left, right = text.split(" : ", 1)
    tail = json.loads(left)
    head = json.loads(right)
    if not isinstance(tail, list) or not isinstance(head, list) or not tail or not head:
        raise ValueError(f"{path}:{line_no}: nonempty JSON lists required for tail and head")
    return [str(v) for v in tail], [str(v) for v in head]

def _read_witvliet_events(path):
    """Read natively directed C. elegans developmental connectome hyperedges (TSV)."""
    before = file_sha(path)
    raw_rows = []
    node_labels_set = set()
    snapshot_keys = set()
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for line_no, row in enumerate(reader, 2):
            tail_s, head_s = _parse_tail_head_pair(row["tail_nodes : head_nodes"], line_no, path)
            age = int(row["age_hours"])
            specimen = str(row["specimen"]).strip()
            mult = int(row["multiplicity"])
            if mult <= 0:
                raise ValueError(f"{path}:{line_no}: positive multiplicity required")
            node_labels_set.update(tail_s)
            node_labels_set.update(head_s)
            snap_key = (age, specimen)
            snapshot_keys.add(snap_key)
            raw_rows.append((tail_s, head_s, age, specimen, mult, snap_key))
    if not raw_rows:
        raise ValueError(f"{path}: empty Witvliet event source")
    ordered_labels = sorted(node_labels_set)
    label_to_id = {lbl: idx for idx, lbl in enumerate(ordered_labels)}
    ordered_snaps = sorted(snapshot_keys)
    snap_to_idx = {sk: idx for idx, sk in enumerate(ordered_snaps)}
    events = []
    autapse_count = 0
    for eid, (tail_s, head_s, age, specimen, mult, snap_key) in enumerate(raw_rows, 1):
        tail = sorted({label_to_id[v] for v in tail_s})
        head = sorted({label_to_id[v] for v in head_s})
        if set(tail) & set(head):
            autapse_count += 1
        events.append({
            "id": eid,
            "timestamp": str(Q(snap_to_idx[snap_key])),
            "nodes": sorted(set(tail) | set(head)),
            "tail": tail,
            "head": head,
            "weight": str(Q(mult)),
            "specimen": specimen,
            "age_hours": age,
        })
    if file_sha(path) != before:
        raise RuntimeError("source changed during read")
    source = {
        "path": str(path.resolve()),
        "sha256": before,
        "format": "witvliet_tsv",
        "native_directed": True,
        "node_labels": {str(i): lbl for i, lbl in enumerate(ordered_labels)},
        "snapshot_schedule": [{"index": i, "age_hours": a, "specimen": s}
                              for i, (a, s) in enumerate(ordered_snaps)],
        "audit": {"autapse_hyperedges": autapse_count, "raw_rows": len(raw_rows)},
    }
    return events, list(range(len(ordered_labels))), source

def _read_socal_events(path):
    """Read natively directed Southern California distribution grid switching topologies (TSV)."""
    before = file_sha(path)
    raw_rows = []
    node_labels_set = set()
    parsed_times = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for line_no, row in enumerate(reader, 2):
            tail_s, head_s = _parse_tail_head_pair(row["tail_nodes : head_nodes"], line_no, path)
            iso_ts = str(row["timestamp"]).strip()
            dt = datetime.fromisoformat(iso_ts)
            sigma = int(row["sigma"])
            device = str(row["device"]).strip()
            node_labels_set.update(tail_s)
            node_labels_set.update(head_s)
            parsed_times.append(dt)
            raw_rows.append((tail_s, head_s, dt, iso_ts, sigma, device))
    if not raw_rows:
        raise ValueError(f"{path}: empty SoCal event source")
    t0 = min(parsed_times)
    ordered_labels = sorted(node_labels_set)
    label_to_id = {lbl: idx for idx, lbl in enumerate(ordered_labels)}
    events = []
    for eid, (tail_s, head_s, dt, iso_ts, sigma, device) in enumerate(raw_rows, 1):
        tail = sorted({label_to_id[v] for v in tail_s})
        head = sorted({label_to_id[v] for v in head_s})
        delta = dt - t0
        us = (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
        ts_q = Q(us, 1_000_000)
        events.append({
            "id": eid,
            "timestamp": str(ts_q),
            "nodes": sorted(set(tail) | set(head)),
            "tail": tail,
            "head": head,
            "weight": "1",
            "sigma": sigma,
            "device": device,
            "iso_timestamp": iso_ts,
        })
    if file_sha(path) != before:
        raise RuntimeError("source changed during read")
    source = {
        "path": str(path.resolve()),
        "sha256": before,
        "format": "socal_tsv",
        "native_directed": True,
        "origin_timestamp": t0.isoformat(),
        "node_labels": {str(i): lbl for i, lbl in enumerate(ordered_labels)},
        "audit": {
            "raw_rows": len(raw_rows),
            "unique_timestamps": len(set(parsed_times)),
            "unique_sigmas": len({r[4] for r in raw_rows}),
        },
    }
    return events, list(range(len(ordered_labels))), source

def _read_dfa_events(path, condition_filter=None):
    """Read natively directed Dynamic Flux Analysis metabolic hyperedges (CSV).

    Reversible metabolic reactions with negative inferred_flux are oriented in
    their net biochemical direction (head_nodes -> tail_nodes) with magnitude |flux|.
    Zero-flux rows are excluded and audited.
    """
    before = file_sha(path)
    raw_rows = []
    node_labels_set = set()
    window_keys = set()
    neg_reversed = 0
    zero_skipped = 0
    condition_rows = 0
    cond_rank = {c: i for i, c in enumerate(_DFA_CONDITION_ORDER)}
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for line_no, row in enumerate(reader, 2):
            cond = row["condition"].strip()
            if condition_filter is not None and cond != condition_filter:
                continue
            condition_rows += 1
            tail_nodes = json.loads(row["tail_nodes"])
            head_nodes = json.loads(row["head_nodes"])
            if not all(isinstance(nodes, list) and nodes for nodes in (tail_nodes, head_nodes)):
                raise ValueError(f"{path}:{line_no}: nonempty node lists required")
            tail_s, head_s = [str(v) for v in tail_nodes], [str(v) for v in head_nodes]
            try:
                flux = Decimal(row["inferred_flux"])
                t_start, t_end = Q(row["t_start"]), Q(row["t_end"])
            except (InvalidOperation, ValueError, ZeroDivisionError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid flux or time") from exc
            if not flux.is_finite() or t_end < t_start:
                raise ValueError(f"{path}:{line_no}: finite flux and ordered times required")
            if not flux:
                zero_skipped += 1
                continue
            flux_reversed = flux < 0
            if flux_reversed:
                tail_s, head_s = head_s, tail_s
                neg_reversed += 1
            flux_mag = abs(Q(flux))
            sigma = int(row["sigma"])
            reaction = str(row["reaction"]).strip()
            w_key = (cond_rank.get(cond, len(cond_rank)), cond, t_start, t_end, sigma)
            window_keys.add(w_key)
            node_labels_set.update(tail_s)
            node_labels_set.update(head_s)
            raw_rows.append((tail_s, head_s, w_key, cond, t_start, t_end, sigma, reaction, flux_mag, flux_reversed))
    if not raw_rows:
        raise ValueError(f"{path}: empty DFA event source")
    ordered_labels = sorted(node_labels_set)
    label_to_id = {lbl: idx for idx, lbl in enumerate(ordered_labels)}
    ordered_windows = sorted(window_keys)
    win_to_idx = {wk: idx for idx, wk in enumerate(ordered_windows)}
    events = []
    for eid, (tail_s, head_s, w_key, cond, t_start, t_end, sigma, reaction, flux_mag, flux_reversed) in enumerate(raw_rows, 1):
        tail = sorted({label_to_id[v] for v in tail_s})
        head = sorted({label_to_id[v] for v in head_s})
        events.append({
            "id": eid,
            "timestamp": str(Q(win_to_idx[w_key])),
            "nodes": sorted(set(tail) | set(head)),
            "tail": tail,
            "head": head,
            "weight": str(flux_mag),
            "condition": cond,
            "t_start": str(t_start),
            "t_end": str(t_end),
            "sigma": sigma,
            "reaction": reaction,
            "flux_reversed": flux_reversed,
        })
    if file_sha(path) != before:
        raise RuntimeError("source changed during read")
    source = {
        "path": str(path.resolve()),
        "sha256": before,
        "format": "dfa_csv",
        "condition_filter": condition_filter,
        "native_directed": True,
        "node_labels": {str(i): lbl for i, lbl in enumerate(ordered_labels)},
        "window_schedule": [
            {"index": i, "condition": c, "t_start": str(ts), "t_end": str(te), "sigma": sg}
            for i, (_, c, ts, te, sg) in enumerate(ordered_windows)
        ],
        "audit": {
            "condition_rows": condition_rows,
            "raw_rows_retained": len(raw_rows),
            "negative_flux_reversed": neg_reversed,
            "zero_flux_skipped": zero_skipped,
        },
    }
    return events, list(range(len(ordered_labels))), source

def read_events(root,name):
    root=resolve_dataset_root(root, name)
    canon=canonical_dataset_name(name)
    if canon in DIRECTED_DATASET_FILES:
        filename=DIRECTED_DATASET_FILES[canon]
        path=root/filename
        if not path.is_file():
            # Also allow passing a direct path or stem match
            alt=root/str(name)
            if alt.is_file():
                path=alt
            else:
                raise FileNotFoundError(f"missing {path}")
        if canon=="Witvliet_hyperedges":
            return _read_witvliet_events(path)
        if canon=="SoCal_hyperedges":
            return _read_socal_events(path)
        if canon=="DFA_hyperedges" or canon in _DFA_DATASET_CONDITION:
            return _read_dfa_events(path, condition_filter=_DFA_DATASET_CONDITION.get(canon))
    archive=root/(canon+".tar.gz");folder=root/canon
    path=archive if archive.is_file() else folder
    if not path.exists():raise FileNotFoundError(f"missing {archive} or {folder}")
    events=[];nodes=set();source={}
    with ExitStack() as stack:
        def matches(filename, suffix):
            name = Path(filename).name.removesuffix(".gz")
            return name == suffix or name.endswith("-" + suffix)

        def decompress(raw, filename):
            stream = stack.enter_context(raw)
            if str(filename).endswith(".gz"):
                return stack.enter_context(gzip.GzipFile(fileobj=stream))
            return stream

        if path.is_file():
            before = file_sha(path)
            tar=stack.enter_context(tarfile.open(path,"r:gz"))
            members=tar.getmembers()
            def stream(suffix):
                selected = [m for m in members if m.isfile() and matches(m.name, suffix)]
                if len(selected) != 1:
                    raise ValueError(f"{path}: expected exactly one {suffix}")
                member = selected[0]
                source["streams"][suffix] = member.name
                return decompress(tar.extractfile(member), member.name)
            source = {"path": str(path.resolve()), "sha256": before,
                      "selection": "archive_precedence", "streams": {}}
        else:
            paths={}
            def stream(suffix):
                selected = [p for p in path.rglob("*") if p.is_file() and matches(p.name, suffix)]
                if len(selected) != 1:
                    raise ValueError(f"{path}: expected exactly one {suffix}")
                paths[suffix] = selected[0]
                source["files"][suffix] = {
                    "path": str(selected[0].resolve()), "sha256": file_sha(selected[0]),
                }
                return decompress(selected[0].open("rb"), selected[0].name)
            source = {"files": {}}
        sizes,verts,times=(stream(s) for s in ("nverts.txt","simplices.txt","times.txt"))
        tokens=(int(v) for line in verts for v in line.split())
        for eid,pair in enumerate(itertools.zip_longest(sizes,times),1):
            size_line,time_line=pair
            if size_line is None or time_line is None:raise ValueError("nverts/times length mismatch")
            size=int(size_line)
            if size<0:raise ValueError("negative cardinality")
            group=tuple(itertools.islice(tokens,size))
            if len(group)!=size:raise ValueError("truncated simplex stream")
            if len(group)!=len(set(group)):raise ValueError("duplicate node within one raw event")
            timestamp=Q(time_line.decode("ascii").strip())
            nodes.update(group);events.append({"id":eid,"timestamp":str(timestamp),"nodes":list(group)})
        if next(tokens,None) is not None:raise ValueError("surplus simplex tokens")
        if not events:raise ValueError("empty event source")
        if path.is_file() and file_sha(path)!=before:raise RuntimeError("source changed during read")
        if not path.is_file():
            if any(file_sha(paths[s])!=entry["sha256"] for s,entry in source["files"].items()):
                raise RuntimeError("source changed during read")
    return events,sorted(nodes),source

def orient(group,seed,law,event_id=None):
    group=sorted(group)
    # Preserve the V22 reference law bit-for-bit. Event-varying roles are a
    # distinct, explicitly declared model, not an inferred direction.
    if law in ("event_varying_partition", "event_single_tail"):
        if event_id is None: raise ValueError("event-varying roles require raw event identity")
        rng=random.Random(seed_for(seed,group,event_id,"event_roles"))
        law="uniform_partition" if law=="event_varying_partition" else "single_tail"
    else:
        rng=random.Random(seed_for(seed,group))
    if len(group)<2:raise ValueError("noninteraction has no disjoint nonempty orientation")
    if law=="uniform_partition":
        mask=rng.randrange(1,2**len(group)-1)
        T=[v for i,v in enumerate(group) if mask&(1<<i)]
    elif law=="uniform_size":
        T=rng.sample(group,rng.randrange(1,len(group)))
    elif law in ("single_tail", "single_head"):
        pivot=rng.choice(group)
        T=[pivot] if law=="single_tail" else [v for v in group if v!=pivot]
    elif law=="two_tail":
        T=rng.sample(group,min(len(group)-1,2))
    else:raise ValueError("explicit orientation law required")
    return sorted(T),sorted(set(group)-set(T))

class UndefinedDwell(ValueError):
    pass

def build(events,nodes,source,name,L,binning,orientation_seed,orientation_law,
          total_duration,exposure,noninteraction_policy,role_records=None,top_k_nodes=None,selected_nodes=None,
          ordered_events=None,normalize_occurrence_parameters=False):
    if L<1:raise ValueError("positive window count required")
    if noninteraction_policy not in ("error","retain_observations"):
        raise ValueError("explicit noninteraction policy required")
    raw_event_count=len(events);raw_node_count=len(nodes)
    observed=sorted(events,key=lambda e:(Q(e["timestamp"]),e["id"])) if ordered_events is None else ordered_events
    raw_first, raw_last = Q(observed[0]["timestamp"]), Q(observed[-1]["timestamp"])
    noninteraction=[e for e in observed if len(e["nodes"])<2]
    if noninteraction and noninteraction_policy=="error":
        raise ValueError(f"{len(noninteraction)} events have cardinality below two; explicit policy required")
    dropped_outside_core=0
    if top_k_nodes is not None and selected_nodes is not None:raise ValueError("choose one subnetwork design")
    if top_k_nodes is not None or selected_nodes is not None:
        if top_k_nodes is not None and (type(top_k_nodes) is not int or top_k_nodes<1):
            raise ValueError("top_k_nodes must be a positive integer or None")
        activity=Counter()
        for e in observed:
            if len(e["nodes"])>=2:
                activity.update(e["nodes"])
        ranked=sorted(activity.keys(),key=lambda v:(-activity[v],v))
        core_nodes=sorted(ranked[:min(top_k_nodes,len(ranked))]) if selected_nodes is None else sorted(selected_nodes)
        if not core_nodes or len(set(core_nodes))!=len(core_nodes) or not set(core_nodes)<=set(nodes):raise ValueError("invalid selected state nodes")
        core_set=set(core_nodes)
        filtered=[]
        for e in observed:
            if len(e["nodes"])<2:
                continue
            if set(e["nodes"])<=core_set:
                filtered.append(e)
            else:
                dropped_outside_core+=1
        # Empty induced interaction sets are legitimate all-isolated models.
        if not filtered and selected_nodes is None:
            raise UndefinedDwell(f"no complete interactions inside top-{top_k_nodes} active core for {name}")
        observed=filtered
        nodes=core_nodes
    # Every raw event remains in the observations artifact; state nodes are either all raw nodes or the audited top-k core.
    first=Q(observed[0]["timestamp"]) if observed else raw_first;last=Q(observed[-1]["timestamp"]) if observed else raw_last
    buckets=[[] for _ in range(L)]
    if binning=="equal_time":
        first, last = raw_first, raw_last
        for e in observed:
            k=0 if first==last else min(L-1,int((Q(e["timestamp"])-first)*L/(last-first)))
            buckets[k].append(e)
        boundaries=[str(first+(last-first)*Q(k,L)) for k in range(L+1)]
    elif binning in ("event_count","event_count_physical"):
        ends=[0]+[i for i in range(1,len(observed)) if observed[i-1]["timestamp"]!=observed[i]["timestamp"]]+[len(observed)]
        cuts=[0]+[min(ends,key=lambda j:(abs(j*L-k*len(observed)),j)) for k in range(1,L)]+[len(observed)]
        for k,(a,b) in enumerate(zip(cuts,cuts[1:])):buckets[k]=observed[a:b]
        boundaries=cuts
    else:raise ValueError("unknown binning")
    T=Q(total_duration)
    if T<=0:raise ValueError("positive total duration required")
    durations=[T/L]*L
    if binning=="event_count_physical":
        if last==first or any(not bucket for bucket in buckets):
            raise UndefinedDwell("tied timestamps or empty bins do not identify positive physical dwells")
        borders=[first]+[(Q(left[-1]["timestamp"])+Q(right[0]["timestamp"]))/2
                         for left,right in zip(buckets,buckets[1:])]+[last]
        durations=[T*(b-a)/(last-first) for a,b in zip(borders,borders[1:])]
        boundaries=list(map(str,borders))
    if exposure not in ("unit_occurrence","integrated_occurrence_one"):
        raise ValueError("explicit exposure policy required")
    if normalize_occurrence_parameters and exposure!="integrated_occurrence_one":
        raise ValueError("normalized occurrence parameters require unit integrated exposure")
    index={v:i for i,v in enumerate(nodes)};snaps=[]
    for k,bucket in enumerate(buckets):
        gain=Q(1) if exposure=="unit_occurrence" else 1/durations[k]
        edges=[]
        for e in bucket:
            if len(e["nodes"])<2:continue
            if orientation_law=="native_roles":
                if role_records is not None:
                    if str(e["id"]) not in role_records:
                        raise ValueError("native tail/head roles are not supplied for every interaction")
                    r=role_records[str(e["id"])];tail,head=r["tail"],r["head"]
                    if set(tail)&set(head) or set(tail)|set(head)!=set(e["nodes"]):
                        raise ValueError("native role/event mismatch")
                elif "tail" in e and "head" in e:
                    tail,head=e["tail"],e["head"]
                    if not tail or not head or (set(tail)|set(head))!=set(e["nodes"]):
                        raise ValueError("native role/event mismatch")
                else:
                    raise ValueError("native tail/head roles are not supplied for every interaction")
            else:tail,head=orient(e["nodes"],orientation_seed,orientation_law,event_id=e["id"])
            extra={"raw_event_id":e["id"],"timestamp":e["timestamp"]}
            if "weight" in e:
                extra["raw_weight"]=str(e["weight"])
            edge=make_edge([index[v] for v in tail],[index[v] for v in head],
                           f"event_{e['id']}",gain,**extra)
            if normalize_occurrence_parameters:
                edge['gain_factor']=str(gain)
            edges.append(edge)
        snaps.append(edges)
    active_nodes = {v for snap in snaps for edge in snap for v in edge["tail"] + edge["head"]}
    audit={"interaction_nodes":len(active_nodes),"isolated_state_nodes":len(nodes)-len(active_nodes),
           "interaction_retention":sum(map(len,snaps))/(raw_event_count-len(noninteraction)) if raw_event_count>len(noninteraction) else None,
           "raw_events":raw_event_count,"raw_nodes":raw_node_count,"state_nodes":len(nodes),
           "induced_core_k":top_k_nodes,
           "induced_core_policy":"top_k_most_active_complete_interactions" if top_k_nodes is not None else ("explicit_node_induced_complete_interactions" if selected_nodes is not None else "none_full_node_set"),
           "interaction_occurrences":sum(len(s) for s in snaps),
           "dropped_outside_core_events":dropped_outside_core,
           "noninteraction_observation_ids":[e["id"] for e in noninteraction],
           "group_size_histogram":dict(Counter(str(len(e["nodes"])) for e in events)),
           "all_nodes_preserved":top_k_nodes is None and selected_nodes is None,"all_observations_preserved":top_k_nodes is None and selected_nodes is None,
           "duplicates_preserved":True,"core_members_retained_even_if_isolated":True,"time_ties_split":False}
    if audit["interaction_occurrences"]+len(noninteraction)+dropped_outside_core!=raw_event_count:
        raise AssertionError("event conservation failed")
    source_labels = source.get("node_labels", {})
    model_labels = [source_labels.get(str(node), str(node)) for node in nodes]
    return validate({"n":len(nodes),"node_ids":nodes,"snapshots":snaps,"durations":list(map(str,durations)),"drivers":[],
                     "metadata":{**({"occurrence_parameter_scale":"inverse_dwell"} if normalize_occurrence_parameters else {}),
                                 "source":"empirical","dataset":name,"provenance":source,"audit":audit,
                                 "source_family":dataset_source_family(source.get("dataset", name)),
                                 "model_node_labels":model_labels,
                                 "node_label_semantics":"derived_event_node_labels" if source.get("native_directed") else "source_event_node_ids",
                                 "window_event_ids":[[e["raw_event_id"] for e in snapshot] for snapshot in snaps],
                                 "orientation_law":orientation_law,"orientation_seed":orientation_seed,
                                 "orientation_is_observed":orientation_law=="native_roles",
                                 "role_persistence":"observed" if orientation_law=="native_roles" else ("event_varying" if orientation_law in ("event_varying_partition","event_single_tail") else "stable_within_group"),
                                 "parameter_family":"independent_occurrence_parameters; declared_positive_realization",
                                 "binning":binning,"boundaries":boundaries,"exposure":exposure,
                                 "event_count_basis":"retained_complete_interactions" if top_k_nodes is not None or selected_nodes is not None else "all_raw_observations_including_noninteractions",
                                 "noninteraction_policy":noninteraction_policy,
                                 "window_semantics":"all_assigned_interactions_active_for_entire_model_window",
                                 "total_duration":str(T)}})



def rebin_equal_time(case,L):
    """Re-bin all retained original occurrences by their exact timestamps.

    The original equal-time model stores the full raw time range (not just the
    induced-core range). No new sampling or reorientation is performed. Every
    occurrence has integrated exposure one, including duplicate observations.
    """
    import copy
    if L<1 or case.get('metadata',{}).get('binning')!='equal_time':
        raise ValueError('positive L and original equal-time boundaries required')
    c=copy.deepcopy(case);meta=c['metadata'];bounds=meta['boundaries']
    first,last=Q(bounds[0]),Q(bounds[-1]);T=sum(map(Q,c['durations']),Q(0));dt=T/L
    snapshots=[[] for _ in range(L)];ids=set()
    for snap in c['snapshots']:
        for e in snap:
            ident=e['raw_event_id'];t=Q(e['timestamp'])
            if ident in ids or not first<=t<=last:raise ValueError('invalid original occurrence or timestamp')
            ids.add(ident);k=0 if first==last else min(L-1,int((t-first)*L/(last-first)))
            if meta.get('occurrence_parameter_scale')=='inverse_dwell':
                base=Q(e['gain'])/Q(e['gain_factor'])
                e['gain_factor']=str(1/dt)
                e['gain']=str(base/dt)
            else:
                e['gain']=str(1/dt)
            snapshots[k].append(e)
    c['snapshots']=snapshots;c['durations']=[str(dt)]*L
    meta['boundaries']=[str(first+(last-first)*Q(k,L)) for k in range(L+1)]
    meta['exposure']='integrated_occurrence_one';meta['rebin_source']='original_retained_event_timestamps'
    if len(ids)!=meta['audit']['interaction_occurrences']:raise AssertionError('rebin lost an occurrence')
    return validate(c)


def read_directed_events(path):
    """Read natively directed temporal hypergraph events from JSONL.

    Each line must be a JSON object with keys:
      - 'tail': non-empty list of hashable node IDs
      - 'head': non-empty list of hashable node IDs
      - 'time': numeric timestamp (int or float)
      - optional 'weight': positive numeric/rational string (default '1')
    Returns (events, sorted_nodes, provenance_dict).
    """
    path = Path(path)
    sha = file_sha(path)
    events, nodes = [], set()
    with path.open("r", encoding="utf-8") as fh:
        for idx, raw in enumerate(fh):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            tail = sorted(set(obj["tail"]))
            head = sorted(set(obj["head"]))
            if not tail or not head:
                raise ValueError(f"line {idx + 1}: tail and head must be nonempty")
            t = float(obj["time"])
            w = str(obj.get("weight", "1"))
            nodes.update(tail)
            nodes.update(head)
            events.append({"id": idx, "time": t, "tail": tail, "head": head, "weight": w})
    if not events:
        raise ValueError("empty directed event source")
    events.sort(key=lambda e: (e["time"], e["id"]))
    return events, sorted(nodes), {"path": logical_path(path), "sha256": sha, "native_directed": True}


def build_native_directed_case(events, nodes, windows=4, name="native_directed", provenance=None):
    """Partition natively directed temporal events into L ordered snapshots
    preserving exact observed tail->head directions without random bipartitioning.
    """
    if windows < 1:
        raise ValueError("windows must be >= 1")
    node_list = sorted(nodes)
    idx_map = {v: i for i, v in enumerate(node_list)}
    n = len(node_list)
    times = [e["time"] for e in events]
    t_min, t_max = min(times), max(times)
    span = t_max - t_min
    snaps = [[] for _ in range(windows)]
    for pos, e in enumerate(events):
        if span > 0:
            w = min(windows - 1, int(((e["time"] - t_min) / span) * windows))
        else:
            w = min(windows - 1, (pos * windows) // max(len(events), 1))
        tail = [idx_map[v] for v in e["tail"] if v in idx_map]
        head = [idx_map[v] for v in e["head"] if v in idx_map]
        if tail and head:
            snaps[w].append(make_edge(tail, head, f"nat_{w}_{pos}", str(e.get("weight", "1"))))
    durations = ["1"] * windows
    return validate({
        "n": n,
        "node_ids": node_list,
        "snapshots": snaps,
        "durations": durations,
        "drivers": [],
        "metadata": {
            "source": "native_directed_empirical",
            "dataset": name,
            "provenance": provenance or {"native_directed": True},
            "orientation_law": "native_observed",
            "orientation_is_observed": True,
        },
    })
