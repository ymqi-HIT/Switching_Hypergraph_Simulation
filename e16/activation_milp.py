"""Isolated numerical proposals for the ordered-activation hitting set."""
import json
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix


def main():
    request = json.load(sys.stdin)
    vertices, mandatory, cuts = (request[k] for k in ("vertices", "mandatory", "cuts"))
    indexes = {v: i for i, v in enumerate(vertices)}
    rows, cols = [], []
    for i, cut in enumerate(cuts):
        for v in cut:
            rows.append(i)
            cols.append(indexes[v])
    matrix = csc_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(cuts), len(vertices)))
    ones = np.ones(len(vertices))
    result = milp(
        c=ones, integrality=ones,
        bounds=Bounds([int(v in mandatory) for v in vertices], ones),
        constraints=LinearConstraint(matrix, 1, np.inf),
        options={"mip_rel_gap": 0.0, "time_limit": request["seconds"]},
    )
    # A feasible numerical incumbent can suggest cuts even without optimality.
    selected = None if result.x is None else [
        v for v, value in zip(vertices, result.x) if value > 0.5
    ]
    json.dump(selected, sys.stdout)


if __name__ == "__main__":
    main()
