"""Rank association, equal-budget overlap, and stratified permutation tests."""
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata


def _top_selection(scores, k):
    threshold = np.partition(scores, len(scores) - k)[len(scores) - k]
    above, tied = scores > threshold, scores == threshold
    slots = k - int(above.sum())
    probabilities = above.astype(float)
    probabilities[tied] = slots / int(tied.sum())
    return above, tied, slots, probabilities


def _selection_ids(selection, raw_ids, prefix):
    above, tied, slots, _ = selection
    return {
        f"{prefix}_core_raw_ids": [v for v, use in zip(raw_ids, above) if use],
        f"{prefix}_tie_raw_ids": [v for v, use in zip(raw_ids, tied) if use],
        f"{prefix}_tie_slots": slots,
    }


def _overlap(selection, target, raw_ids, k, prefix):
    overlap = float(selection[3] @ target)
    return {
        f"{prefix}_expected_overlap": overlap,
        f"{prefix}_precision": overlap / k,
        f"{prefix}_lift": overlap * len(raw_ids) / (k * k),
        **_selection_ids(selection, raw_ids, prefix),
    }


def top_overlap(scores, labels, raw_ids, prefix):
    """Average overlap over all selections tied at the budget threshold."""
    k = int(sum(labels))
    return _overlap(_top_selection(scores, k), labels, raw_ids, k, prefix)


def _strata(degrees):
    groups = defaultdict(list)
    for index, degree in enumerate(degrees):
        groups[degree].append(index)
    return [np.array(g) for g in groups.values()]


def _null(x, y, groups, draws, seed):
    """Permute centered ranks. The expectation can be nonzero within degree strata."""
    moving = [g for g in groups if len(g) > 1 and np.ptp(x[g]) and np.ptp(y[g])]
    expectation = float(sum(x[g].sum() * y[g].mean() for g in groups))
    if not moving:
        return expectation, None, 0
    rng = np.random.default_rng(seed)
    baseline = float(x @ y) - sum(float(x[g] @ y[g]) for g in moving)
    null = np.full(draws, baseline)
    # Bound peak memory for experiments using all observed nodes of a dataset.
    batch = max(1, min(128, 500_000 // max(map(len, moving))))
    for start in range(0, draws, batch):
        block = null[start:start + batch]
        for g in moving:
            sample = np.broadcast_to(y[g], (len(block), len(g)))
            block += rng.permuted(sample, axis=1) @ x[g]
    return expectation, null - expectation, sum(map(len, moving))


def empirical_p(effect, centered_random):
    if centered_random is None:
        return None
    extreme = np.count_nonzero(np.abs(centered_random) >= abs(effect) - 1e-12)
    return (1 + int(extreme)) / (1 + len(centered_random))


def empirical_p_greater(effect, centered_random):
    """One-sided permutation P-value testing positive enrichment above null."""
    if centered_random is None:
        return None
    arr = np.asarray(centered_random, dtype=float)
    extreme = np.count_nonzero(arr >= effect - 1e-12)
    return (1 + int(extreme)) / (1 + len(centered_random))


def _top_lift_null(selection_probs, target_probs, k, draws, seed):
    """Exact permutation null for Top-K overlap lift minus 1.0."""
    n = len(selection_probs)
    if k <= 0 or k >= n:
        return None
    rng = np.random.default_rng(seed)
    scale = n / (k * k)
    null = np.empty(draws, dtype=float)
    batch = max(1, min(256, 500_000 // max(n, 1)))
    for start in range(0, draws, batch):
        m = min(batch, draws - start)
        perms = rng.permuted(np.broadcast_to(target_probs, (m, n)), axis=1)
        null[start:start + m] = (perms @ selection_probs) * scale - 1.0
    return null


def association(scores, labels, degrees, raw_ids, *, binary, draws, seed, top_k=None):
    """Condition on observed labels and report feature coverage after pairwise deletion."""
    indices = [i for i, (score, label) in enumerate(zip(scores, labels))
               if score is not None and label is not None]
    x, y = np.array([scores[i] for i in indices]), np.array([labels[i] for i in indices])
    xrank = rankdata(x)
    row = dict(eligible=len(scores), observed=len(indices), status="ok")
    ids = [raw_ids[i] for i in indices]
    lift_null = None
    if binary:
        k = int(y.sum())
        row["observed_drivers"] = k
        if 0 < k < len(x):
            row["auc"] = float((xrank[y == 1].sum() - k * (k + 1) / 2) / (k * (len(x) - k)))
            sel = _top_selection(x, k)
            row.update(_overlap(sel, y, ids, k, "top"))
            row.update(top_overlap(-x, y, ids, "bottom"))
            lift_null = _top_lift_null(sel[3], y.astype(float), k, draws, seed + 2)
            row["top_lift_p"] = empirical_p_greater(row["top_lift"] - 1.0, lift_null)
    elif top_k is not None:
        row.update(top_k=top_k, overlap_status="insufficient_common_nodes")
        if 0 < top_k < len(x):
            target = _top_selection(y, top_k)
            sel = _top_selection(x, top_k)
            row.update(_selection_ids(target, ids, "target_top"))
            row.update(_overlap(sel, target[3], ids, top_k, "top"))
            row.update(_overlap(_top_selection(-x, top_k), target[3], ids, top_k, "bottom"))
            row["overlap_status"] = "ok"
            lift_null = _top_lift_null(sel[3], target[3], top_k, draws, seed + 2)
            row["top_lift_p"] = empirical_p_greater(row["top_lift"] - 1.0, lift_null)
    if len(indices) < 3 or np.ptp(y) == 0 or np.ptp(x) == 0:
        row["status"] = ("insufficient_nodes" if len(indices) < 3 else
                         "constant_target" if np.ptp(y) == 0 else "constant_feature")
        return row, None

    yrank = rankdata(y)
    xx, yy = xrank - xrank.mean(), yrank - yrank.mean()
    xx /= np.linalg.norm(xx)
    yy /= np.linalg.norm(yy)
    observed = float(xx @ yy)
    _, uniform, _ = _null(xx, yy, [np.arange(len(xx))], draws, seed)
    groups = _strata([degrees[i] for i in indices])
    expected, matched, movable = _null(xx, yy, groups, draws, seed + 1)
    row.update(spearman=observed, p=empirical_p(observed, uniform), degree_null_mean=expected,
               degree_adjusted_effect=observed - expected if movable else None,
               degree_p=empirical_p(observed - expected, matched), degree_movable_nodes=movable)
    return row, (uniform, matched, lift_null)


def _bh(rows, p_key, q_key):
    """Adjust each analysis family separately, including unreported hypotheses."""
    ordered = sorted((row for row in rows if row.get(p_key) is not None), key=lambda r: r[p_key])
    q = 1.0
    for i in range(len(ordered), 0, -1):
        row = ordered[i - 1]
        q = min(q, len(ordered) * row[p_key] / i)
        row[q_key] = q


def summarize(records, coverage, *, bh_scope="dataset"):
    """Average episode effects within dataset, then weight datasets equally."""
    by_dataset = defaultdict(list)
    for row, nulls in records:
        key = row["dataset"], row["target"], row["universe"], row["feature"]
        by_dataset[key].append((row, nulls))
    results, pooled = [], defaultdict(list)
    for (dataset, target, universe, feature), group in sorted(by_dataset.items()):
        usable = [(r, z[0]) for r, z in group if z is not None]
        degree = [(r, z[1]) for r, z in group if z is not None and z[1] is not None]
        overlap = [r for r, _ in group if "top_precision" in r]
        out = dict(dataset=dataset, target=target, universe=universe, feature=feature,
                   planned_cases=coverage[dataset], label_cases=len(group), tested_cases=len(usable),
                   degree_tested_cases=len(degree), tested_datasets=int(bool(usable)),
                   degree_tested_datasets=int(bool(degree)), overlap_cases=len(overlap),
                   overlap_datasets=int(bool(overlap)))
        nulls = {}
        for entries, key, p_key in ((usable, "spearman", "p"), (degree, "degree_adjusted_effect", "degree_p")):
            if entries:
                out[key] = float(np.mean([r[key] for r, _ in entries]))
                nulls[key] = np.mean([z for _, z in entries], axis=0)
                out[p_key] = empirical_p(out[key], nulls[key])
        for key in ("auc", "top_precision", "top_lift", "bottom_precision", "bottom_lift"):
            values = [r[key] for r in overlap if key in r]
            if values:
                out[key] = float(np.mean(values))
        lift_entries = [(r, z[2]) for r, z in group if z is not None and len(z) > 2 and z[2] is not None and "top_lift" in r]
        if lift_entries:
            nulls["top_lift"] = np.mean([z for _, z in lift_entries], axis=0)
            out["top_lift_p"] = empirical_p_greater(float(np.mean([r["top_lift"] for r, _ in lift_entries])) - 1.0, nulls["top_lift"])
        results.append(out)
        pooled[target, universe, feature].append((out, nulls))
    for (target, universe, feature), group in sorted(pooled.items()):
        out = dict(dataset="ALL_DATASETS", target=target, universe=universe, feature=feature,
                   planned_cases=sum(coverage.values()))
        for key in ("label_cases", "tested_cases", "degree_tested_cases",
                    "tested_datasets", "degree_tested_datasets", "overlap_cases", "overlap_datasets"):
            out[key] = sum(r[key] for r, _ in group)
        for key, p_key in (("spearman", "p"), ("degree_adjusted_effect", "degree_p")):
            eligible = [(r[key], z[key]) for r, z in group if key in z]
            if eligible:
                out[key] = float(np.mean([r for r, _ in eligible]))
                out[p_key] = empirical_p(out[key], np.mean([z for _, z in eligible], axis=0))
        for key in ("auc", "top_precision", "top_lift", "bottom_precision", "bottom_lift"):
            values = [r[key] for r, _ in group if key in r]
            if values:
                out[key] = float(np.mean(values))
        lift_eligible = [(r["top_lift"], z["top_lift"]) for r, z in group if "top_lift" in z and "top_lift" in r]
        if lift_eligible:
            out["top_lift_p"] = empirical_p_greater(float(np.mean([r for r, _ in lift_eligible])) - 1.0,
                                                    np.mean([z for _, z in lift_eligible], axis=0))
        results.append(out)
    families = defaultdict(list)
    for row in results:
        scope = row["dataset"] if bh_scope == "dataset" else row["dataset"] == "ALL_DATASETS"
        families[scope, row["target"], row["universe"]].append(row)
    for rows in families.values():
        _bh(rows, "p", "q")
        _bh(rows, "degree_p", "degree_q")
        _bh(rows, "top_lift_p", "top_lift_q")
    return results
