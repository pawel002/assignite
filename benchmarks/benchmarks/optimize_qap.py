"""Benchmarks for quadratic_assignment.

Compare heuristic scores with SciPy's FAQ or a known graph matching optimum.
Measure exact search time and the number of nodes explored by branch and bound.
"""

import numpy as np

from ._datasets import QAPLIB, load_qaplib
from .common import SEEDS, WORKERS, Benchmark, safe_import

with safe_import():
    from assignite import quadratic_assignment as assignite_qap

with safe_import():
    from scipy.optimize import quadratic_assignment as scipy_qap


def make_instance(kind, n, seed=None):
    rng = np.random.default_rng(n if seed is None else seed)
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


def scipy_2opt(A, B, opts):
    return scipy_qap(A, B, method="2opt", options=opts)


def get_solver(name):
    if name.startswith("scipy-") and globals().get("scipy_qap") is None:
        raise NotImplementedError("scipy is not installed")
    if name == "scipy-2opt":
        return scipy_2opt
    return SOLVERS[name]


class QuadraticAssignment(Benchmark):
    param_names = ["solver", "n", "kind"]
    params = [list(SOLVERS), [50, 100, 300, 1000], ["uniform", "qaplib-like", "graph"]]
    timeout = 120

    def setup(self, solver, n, kind):
        self.solve = get_solver(solver)
        self.A, self.B, maximize = make_instance(kind, n)
        self.options = {"maximize": maximize}

    def time_solve(self, *args):
        self.solve(self.A, self.B, self.options)

    def track_objective(self, solver, n, kind):
        """Objective relative to scipy's FAQ, in percent (positive = worse)."""
        value = self.solve(self.A, self.B, self.options).fun
        reference = get_solver("scipy-faq")(self.A, self.B, self.options).fun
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


class _GraphMatching(Benchmark):
    def setup_graph(self, solver, n, directed):
        self.solve = get_solver(solver)
        rng = np.random.default_rng(1234)
        edges = rng.random((n, n)) < 0.1
        np.fill_diagonal(edges, False)
        if not directed:
            edges = np.triu(edges)
            edges |= edges.T
        self.A = edges.astype(np.float64)
        perm = rng.permutation(n)
        self.B = np.empty_like(self.A)
        self.B[np.ix_(perm, perm)] = self.A
        # The planted mapping matches every edge and respects all fixed pairs.
        self.optimum = self.A.sum()
        return perm

    def time_solve(self, *args):
        self.solve(self.A, self.B, self.options)

    def track_gap(self, *args):
        """Percentage of the optimal edge overlap missed by the solver."""
        score = self.solve(self.A, self.B, self.options).fun
        return 100 * (self.optimum - score) / self.optimum

    track_gap.unit = "%"


class QapGraphMatching(_GraphMatching):
    """Relabeled graphs with a known optimum, with and without fixed matches."""

    param_names = ["solver", "directed", "fixed", "start"]
    params = [list(SOLVERS), [False, True], [0, 25], ["barycenter", "randomized"]]

    def setup(self, solver, directed, fixed, start):
        perm = self.setup_graph(solver, 100, directed)
        # An integer seed restarts the RNG on every timed call.
        self.options = {"maximize": True, "P0": start, "rng": 42}
        if fixed:
            self.options["partial_match"] = np.column_stack((np.arange(fixed), perm[:fixed]))


class QapLocalSearch(_GraphMatching):
    """End-to-end AA with local search and SciPy 2-opt from the same permutation."""

    param_names = ["solver", "n", "directed"]
    params = [["assignite-aa", "scipy-2opt"], [20, 40], [False, True]]

    def setup(self, solver, n, directed):
        self.setup_graph(solver, n, directed)
        start = np.random.default_rng(42).permutation(n)
        self.options = {"maximize": True}
        if solver == "scipy-2opt":
            self.options["partial_guess"] = np.column_stack((np.arange(n), start))
            self.options["rng"] = 42
        else:
            self.options["P0"] = start


class QapExactSearch(Benchmark):
    """Compare exact solvers on the same integer problems and worker budgets."""

    param_names = ["method", "kind", "fixed", "workers"]
    params = [["bf", "bb"], ["dense", "grid"], [0, 2], WORKERS]

    def setup(self, method, kind, fixed, workers):
        self.method = method
        n = 10
        if kind == "dense":
            self.A, self.B = np.random.default_rng(1234).integers(-20, 21, size=(2, n, n))
        else:
            flow, distance, _ = make_instance("qaplib-like", n)
            self.A, self.B = flow.astype(np.int64), distance.astype(np.int64)
        self.options = {"workers": workers}
        if fixed:
            self.options["partial_match"] = np.column_stack((np.arange(fixed), np.arange(fixed)))

    def time_solve(self, *args):
        assignite_qap(self.A, self.B, method=self.method, options=self.options)

    def peakmem_solve(self, *args):
        self.time_solve()


class QapMemory(Benchmark):
    """Peak process memory for dense heuristic solves and the input-only baseline."""

    param_names = ["solver", "size"]
    params = [["input-only", *SOLVERS], [256, 768]]

    def setup(self, solver, size):
        self.solve = None if solver == "input-only" else get_solver(solver)
        self.A, self.B, _ = make_instance("uniform", size)

    def peakmem_solve(self, *args):
        if self.solve is not None:
            self.solve(self.A, self.B, {})


class QapBranchBound(Benchmark):
    """Compare the default heuristic start with a supplied identity permutation."""

    param_names = ["kind", "start"]
    params = [["uniform", "qaplib-like"], ["default", "identity"]]

    def setup(self, kind, start):
        n = 11
        self.A, self.B, _ = make_instance(kind, n)
        # Parallel search can visit different nodes depending on thread scheduling.
        self.options = {"workers": 1}
        if start == "identity":
            self.options["P0"] = np.arange(n)

    def time_solve(self, *args):
        assignite_qap(self.A, self.B, method="bb", options=self.options)

    def track_nodes(self, *args):
        return assignite_qap(self.A, self.B, method="bb", options=self.options).nit

    track_nodes.unit = "nodes"


def qaplib_matrices(name):
    try:
        n, costs, optimum = load_qaplib(name)
    except FileNotFoundError as exc:
        raise NotImplementedError(f"Missing {name}. Run python benchmarks/download.py") from exc
    except ValueError as exc:
        raise ValueError(f"Invalid {name} cache. Run python benchmarks/download.py") from exc
    A, B = np.asarray(costs, dtype=np.int64).reshape(2, n, n)
    return A, B, optimum


class QapLibHeuristics(Benchmark):
    """Minimization gap relative to a published optimum."""

    param_names = ["solver", "instance"]
    params = [[*SOLVERS, "scipy-2opt"], list(QAPLIB["instances"])]

    def setup(self, solver, instance):
        self.solve = get_solver(solver)
        self.A, self.B, self.optimum = qaplib_matrices(instance)
        self.options = {"rng": 42}

    def time_solve(self, *args):
        self.solve(self.A, self.B, self.options)

    def track_gap(self, *args):
        score = self.solve(self.A, self.B, self.options).fun
        return 100 * (score - self.optimum) / self.optimum

    track_gap.unit = "%"


class QapLibBranchBound(Benchmark):
    """Single-worker exact search on the 12-node instances."""

    param_names = ["instance"]
    params = [name for name, spec in QAPLIB["instances"].items() if spec["size"] == 12]

    def setup(self, instance):
        self.A, self.B, self.optimum = qaplib_matrices(instance)
        self.options = {"workers": 1}

    def time_solve(self, *args):
        assignite_qap(self.A, self.B, method="bb", options=self.options)

    def track_nodes(self, instance):
        result = assignite_qap(self.A, self.B, method="bb", options=self.options)
        if result.fun != self.optimum:
            raise ValueError(f"Branch and bound missed the optimum for {instance}")
        return result.nit

    track_nodes.unit = "nodes"


class QapSeeded(Benchmark):
    """Vary the input while keeping the solver start fixed."""

    param_names = ["solver", "kind", "seed"]
    params = [list(SOLVERS), ["uniform", "qaplib-like"], SEEDS]

    def setup(self, solver, kind, seed):
        self.solve = get_solver(solver)
        self.A, self.B, _ = make_instance(kind, 64, seed)
        self.options = {"rng": 42}

    def time_solve(self, *args):
        self.solve(self.A, self.B, self.options)

    def track_score(self, *args):
        return self.solve(self.A, self.B, self.options).fun
