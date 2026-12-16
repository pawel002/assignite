"""Benchmarks for quadratic_assignment.

Timed with assignite's methods and scipy's FAQ as the baseline; `track_objective` records
the solution quality relative to scipy's FAQ (in percent, positive = worse).
"""

import numpy as np

from .common import Benchmark, safe_import

with safe_import():
    from assignite import quadratic_assignment as assignite_qap

with safe_import():
    from scipy.optimize import quadratic_assignment as scipy_qap


def make_instance(kind, n):
    rng = np.random.default_rng(n)
    if kind == "uniform":
        return rng.uniform(0, 1, (n, n)), rng.uniform(0, 1, (n, n)), False
    if kind == "qaplib-like":  # flows between facilities on a grid
        side = int(np.ceil(np.sqrt(n)))
        xy = np.array([(i // side, i % side) for i in range(n)])
        distance = np.abs(xy[:, None] - xy[None]).sum(axis=-1).astype(float)
        flow = np.triu(rng.integers(0, 10, (n, n)) * (rng.random((n, n)) < 0.3), 1).astype(float)
        return flow + flow.T, distance, False
    if kind == "graph":  # noisy relabeled copy of a random graph, matched by maximizing overlap
        A = np.triu(rng.random((n, n)) < 0.1, 1)
        A = (A | A.T).astype(float)
        perm = rng.permutation(n)
        B = np.empty_like(A)
        B[np.ix_(perm, perm)] = A
        flip = np.triu(rng.random((n, n)) < 0.02, 1)
        return A, np.abs(B - (flip | flip.T)), True
    raise ValueError(kind)


SOLVERS = {
    "scipy-faq": lambda A, B, opts: scipy_qap(A, B, method="faq", options=opts),
    "assignite-faq": lambda A, B, opts: assignite_qap(A, B, method="faq", options=opts),
    "assignite-aa": lambda A, B, opts: assignite_qap(A, B, method="aa", options=opts),
}


class QuadraticAssignment(Benchmark):
    param_names = ["solver", "n", "kind"]
    params = [list(SOLVERS), [50, 100, 300, 1000], ["uniform", "qaplib-like", "graph"]]
    timeout = 120

    def setup(self, solver, n, kind):
        if solver.startswith("scipy") and globals().get("scipy_qap") is None:
            raise NotImplementedError("scipy is not installed")
        self.A, self.B, maximize = make_instance(kind, n)
        self.options = {"maximize": maximize}
        self.solve = SOLVERS[solver]

    def time_solve(self, *args):
        self.solve(self.A, self.B, self.options)

    def track_objective(self, solver, n, kind):
        """Objective relative to scipy's FAQ, in percent (positive = worse)."""
        value = self.solve(self.A, self.B, self.options).fun
        reference = SOLVERS["scipy-faq"](self.A, self.B, self.options).fun
        sign = -1 if self.options["maximize"] else 1
        return 100 * sign * (value - reference) / abs(reference)

    track_objective.unit = "%"


class QuadraticAssignmentExact(Benchmark):
    """Exact methods: brute force and branch and bound."""

    param_names = ["method", "n", "kind"]
    params = [["bf", "bb"], [8, 10, 11, 12, 14], ["uniform", "qaplib-like"]]
    timeout = 120

    def setup(self, method, n, kind):
        if method == "bf" and n > 12:
            raise NotImplementedError("too slow")
        self.A, self.B, _ = make_instance(kind, n)
        self.method = method

    def time_solve(self, *args):
        assignite_qap(self.A, self.B, method=self.method)
