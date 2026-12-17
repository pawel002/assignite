"""Fixed community workload shared by the runner and submission checks."""

import json
import sys
from timeit import Timer

import numpy as np
from benchmarks._datasets import LAP, QAPLIB, load_lap, load_qaplib

from benchmarks import optimize_lap as lap
from benchmarks import optimize_qap as qap

# Bump when the cases, sampling protocol or report format changes.
SCHEMA = 2
SEEDS = [42, 1234, 2026]
SAMPLES = 7


def cases():
    for family, group, solvers in [
        ("lap", LAP, ["assignite", "scipy"]),
        ("qap", QAPLIB, ["assignite-faq", "assignite-aa", "scipy-faq"]),
    ]:
        for instance in [*SEEDS, *group["instances"]]:
            for solver in solvers:
                yield family, str(instance), solver


def check_permutation(indices, n):
    np.testing.assert_array_equal(np.sort(indices), np.arange(n))


def measure(family, instance, solver):
    """Run one case in a fresh process. Keep setup and validation outside timing."""
    seeded = instance.isdecimal()
    if family == "lap":
        solve = lap.get_solver(solver)
        if seeded:
            matrix = lap.random_uniform(np.random.default_rng(int(instance)), (256, 256))
        else:
            matrix = load_lap(instance)
        args = (matrix,)
    else:
        solve = qap.get_solver(solver)
        if seeded:
            a, b, _ = qap.make_instance("qaplib-like", 64, int(instance))
        else:
            a, b, optimum = load_qaplib(instance)
        args = (a, b, {"rng": 42})

    result = solve(*args)
    timer = Timer(lambda: solve(*args))
    number = max(1, int(0.03 / max(timer.timeit(1), 1e-7)))
    samples = [elapsed / number for elapsed in timer.repeat(SAMPLES, number)]
    gap = None
    if family == "lap":
        rows, cols = result
        np.testing.assert_array_equal(rows, np.arange(len(matrix)))
        check_permutation(cols, len(matrix))
        score = float(matrix[rows, cols].sum())
        if seeded:
            reference = matrix[lap.get_solver("scipy")(matrix)].sum()
        else:
            reference = LAP["instances"][instance]["optimum"]
        np.testing.assert_allclose(score, reference, rtol=1e-12)
    else:
        perm = result.col_ind
        check_permutation(perm, len(a))
        score = float((a * b[np.ix_(perm, perm)]).sum())
        np.testing.assert_equal(score, result.fun)
        if not seeded:
            gap = 100 * (score - optimum) / optimum
            if gap < 0:
                raise ValueError("Score below verified optimum")
    return dict(samples=samples, iterations=number, score=score, gap_pct=gap)


if __name__ == "__main__":
    print(json.dumps(measure(*sys.argv[1:]), allow_nan=False))
