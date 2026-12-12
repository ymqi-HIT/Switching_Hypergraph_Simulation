"""Freeze the original E2 roster and independent matched-order cohorts."""
from fractions import Fraction as Q
from math import ceil
from random import Random

from e16.data import DATASETS, build, is_native_directed_dataset, read_events
from e16.design import make_edge
from e16.model import seed_for, validate
from e16.story_networks import controlled_case
from paper_suite.empirical_episode import grow_episode_subnetwork


def original_efficiency_cases(cfg, sizes, repeats, roster="original"):
    root_seed = seed_for(cfg["seed"], "discovery")
    for n in sizes:
        for repeat in range(repeats):
            cohort = "E2" if roster == "original" else "E2_small_common"
            seed = seed_for(root_seed, cohort, n, repeat)
            c = controlled_case(n, 4, "1/2", "1/2", "1/2", "1/2", seed, "4")
            prefix = "e2" if roster == "original" else "e2_small"
            yield dict(key=f"{prefix}_{n}_{repeat}_switching", cluster=f"{prefix}_{n}_{repeat}",
                       seed=seed, n=n, case=c, family=f"{roster}_e2")


def connected(case):
    links = [set() for _ in range(case["n"])]
    for snap in case["snapshots"]:
        for e in snap:
            vertices = set(e["tail"] + e["head"])
            for v in vertices:
                links[v].update(vertices)
    seen, stack = {0}, [0]
    while stack:
        options = links[stack.pop()] - seen
        seen.update(options)
        stack.extend(options)
    return len(seen) == case["n"]


def acyclic_windows(n, seed, mixed):
    """Connected-on-union random snapshots, with a new random order per window."""
    rng = Random(seed)
    snapshots = []
    for k in range(4):
        order = rng.sample(range(n), n)
        edges = []
        for j in range(ceil(n * .65)):
            q = 1 + (mixed and rng.randrange(3) == 0)
            h = 1 + (rng.randrange(3) == 0)
            pos = sorted(rng.sample(range(n), q + h))
            t = [order[i] for i in pos[:q]]
            z = [order[i] for i in pos[q:]]
            edges.append(make_edge(t, z, f"w{k}_{j}", rng.choice([1, 2, 3])))
        snapshots.append(edges)
    return validate(dict(n=n, durations=["1"] * 4, snapshots=snapshots, drivers=[]))


SYNTHETIC_PROFILES = ("linear_windows", "mixed_windows", "general_mixed")


def synthetic_cases(cfg, cohort, sizes, repeats, *, profiles=SYNTHETIC_PROFILES):
    for n in sizes:
        for profile in profiles:
            for rep in range(repeats):
                seed = seed_for(cfg["seed"], "order_revision_v1", cohort, n, profile, rep)
                case = None
                for attempt in range(128):
                    gen = seed_for(seed, "candidate", attempt)
                    if profile == "general_mixed":
                        candidate = controlled_case(n, 4, "1", "1/2", "1/2", "1", gen, "4")
                    else:
                        candidate = acyclic_windows(n, gen, profile == "mixed_windows")
                    if connected(candidate):
                        case = candidate
                        break
                yield dict(key=f"{cohort}_{n}_{profile}_{rep}",
                           cluster=f"{cohort}_{n}_{profile}_{rep}",
                           n=n, seed=seed, family=profile, case=case,
                           rejection_attempts=attempt,
                           design="conditioned_on_weakly_connected_union_only")


def empirical_cases(cfg, root, datasets, sizes, episodes, *, windows=4):
    from paper_suite.episode_master import _group_by_timestamp, cap_events_by_snapshot
    profiles = cfg["empirical"]["p3_sampling"]["orientation_profiles"]
    for ds in datasets:
        events, _, data_source = read_events(root, ds)
        ordered = sorted(events, key=lambda e: (Q(e["timestamp"]), e["id"]))
        ts_groups = _group_by_timestamp(ordered)
        snapshot_mode = is_native_directed_dataset(ds)
        eff_windows = min(windows, len(ts_groups)) if snapshot_mode else windows

        if snapshot_mode:
            n_groups = len(ts_groups)
            span = min(n_groups, max(eff_windows, n_groups // max(1, episodes)))
            max_start = max(0, n_groups - span)
            cum = []
            acc = 0
            for g in ts_groups:
                cum.append(acc)
                acc += len(g)
            cum.append(acc)
            ranges = []
            for j in range(episodes):
                g_start = int(round(j * max_start / (episodes - 1))) if episodes > 1 and max_start > 0 else 0
                g_end = min(n_groups, g_start + span)
                ranges.append((cum[g_start], cum[g_end]))
        else:
            # Partition once for all sizes. Time ties go to the same episode.
            cuts = [0]
            for j in range(1, episodes):
                a = len(ordered) * j // episodes
                while 0 < a < len(ordered) and ordered[a - 1]["timestamp"] == ordered[a]["timestamp"]:
                    a += 1
                cuts.append(a)
            cuts.append(len(ordered))
            ranges = list(zip(cuts, cuts[1:]))

        for j, (a, b) in enumerate(ranges):
            n = sizes[j % len(sizes)]
            seed = seed_for(cfg["seed"], "order_empirical_v1", ds, j, n)
            default_law = "native_roles" if is_native_directed_dataset(ds) else "uniform_partition"
            law = profiles.get(ds, {}).get("primary", default_law)
            key = f"{ds}_segment{j}_n{n}"
            size_cap = n * eff_windows * 2
            chunk = ordered[a:b] if snapshot_mode else ordered[a:min(b, a + 6 * size_cap)]
            core = grow_episode_subnetwork(
                chunk, n, seed,
                min_distinct_timestamps=eff_windows if snapshot_mode else 1,
            )
            row = dict(key=key, cluster=ds, dataset=ds, n=n, seed=seed, family="empirical",
                       orientation=law, windows=eff_windows, data_source=data_source, raw_event_range=[a, b],
                       event_timestamps=[chunk[0]["timestamp"], chunk[-1]["timestamp"]] if chunk else [],
                       case=None)
            if core:
                nodes, retained = core
                if len(retained) > size_cap:
                    if snapshot_mode:
                        retained = cap_events_by_snapshot(retained, size_cap)
                    else:
                        # Retain all events at the cap timestamp, without crossing the segment.
                        end = size_cap
                        while end < len(retained) and retained[end]["timestamp"] == retained[end - 1]["timestamp"]:
                            end += 1
                        retained = retained[:end]
                row["retained_event_ids"] = [e["id"] for e in retained]
                try:
                    row["case"] = build(retained, set(nodes), data_source, key, eff_windows,
                                        "event_count_physical", seed_for(seed, "orient"), law,
                                        Q(eff_windows), "integrated_occurrence_one", "retain_observations",
                                        selected_nodes=list(nodes))
                except ValueError as exc:
                    if snapshot_mode:
                        try:
                            row["case"] = build(retained, set(nodes), data_source, key, eff_windows,
                                                "equal_time", seed_for(seed, "orient"), law,
                                                Q(eff_windows), "integrated_occurrence_one", "retain_observations",
                                                selected_nodes=list(nodes))
                        except ValueError as exc2:
                            row["build_error"] = str(exc2)
                    else:
                        row["build_error"] = str(exc)
            else:
                row["build_error"] = "no connected induced subnetwork"
            yield row
