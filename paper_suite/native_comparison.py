"""Compare completed driver selections on the original ordered target."""
from random import Random

from e16.model import Budget
from e16.story_networks import average
from e16.v30_baselines import mag_selector
from e16.v30_metrics import node_features
from e16.v30_solver import minimum, rank_eval
from e16.v30_verify import min_replay, rank_replay
from paper_suite.dong_complete import select_complete

METHODS = ("proposed", "static_proposed", "degree", "mag",
           "dong_origin", "dong_snapshot_extension")


def compare(case, method, cfg, seed, checkpoint, resume, baseline_seconds,
            terminal_seconds, degree_full_prefix=False):
    n = case["n"]
    averaged = average(case)
    if method in ("dong_origin", "dong_snapshot_extension"):
        selection = (resume or {}).get("selection")
        if selection is None:
            selection = select_complete(case, method, Budget(seconds=baseline_seconds),
                                        seed, checkpoint, resume)
        drivers = sorted(selection["drivers"])
    elif method in ("proposed", "static_proposed"):
        model = case if method == "proposed" else averaged
        selection = minimum(model, cfg, Budget(seconds=cfg["efficiency_native_seconds"]),
                            seed, "point", lambda _: None)
        min_replay(model, selection, cfg, Budget(seconds=cfg["verify_seconds"]))
        drivers = selection["best"]["drivers"]
    elif method == "mag":
        selection = mag_selector(averaged, Budget(), seed, lambda _: None)
        drivers = sorted(selection["drivers"])
    elif method == "degree":
        rng = Random(seed)
        rows = node_features(averaged, Budget())
        order = list(range(n))
        rng.shuffle(order)
        order.sort(key=lambda v: (rows[v]["head"], -rows[v]["tail"]))
        # Identical ranking rule to E2. The stopping test has the same finite
        # producer budget as the other original V37 baselines.
        from e16.model import ResourceLimit
        budget = Budget(seconds=None if degree_full_prefix else cfg["efficiency_native_seconds"])
        source_rank = None
        for b in range(1, n + 1):
            try:
                rank = rank_eval(averaged, sorted(order[:b]), cfg, budget, "point", seed)
            except ResourceLimit:
                break
            source_rank = rank
            if rank["lower"] == n:
                break
        if source_rank is None:
            raise ResourceLimit("degree did not finish evaluating any prefix")
        rank_replay(averaged, source_rank, Budget(seconds=cfg["verify_seconds"]))
        drivers = source_rank["drivers"]
        selection = {"drivers": drivers, "native_complete": source_rank["lower"] == n,
                     "source_rank": source_rank}
    else:
        raise ValueError(method)
    # Store the full native selection before the target scoring step.
    checkpoint({"selection": selection})
    if method == "proposed":
        terminal = selection["best"]
    else:
        terminal = rank_eval(case, drivers, cfg, Budget(seconds=terminal_seconds),
                             "point", seed)
    rank_replay(case, terminal, Budget(seconds=cfg["verify_seconds"]))
    complete = (method in ("proposed", "static_proposed")
                or selection.get("native_complete") is True)
    return {"selection": selection, "terminal": terminal, "native_complete": complete,
            "driver_count": len(drivers), "rho_lower": terminal["lower"],
            "rho_upper": terminal["upper"], "terminal_verified": True}
