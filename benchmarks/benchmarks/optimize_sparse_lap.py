"""Benchmarks for min_weight_full_bipartite_matching on CSR matrices."""

import numpy as np
from scipy.sparse import coo_array

from ._datasets import ORLIB, load_orlib
from .common import Benchmark, is_xslow, safe_import

SOLVERS = {}

with safe_import():
    from assignite import min_weight_full_bipartite_matching as assignite_matching

    SOLVERS["assignite"] = assignite_matching

with safe_import():
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching as scipy_matching

    SOLVERS["scipy"] = scipy_matching

with safe_import():
    from lap import lapmod

    def solve_lapmod(graph):
        rows = graph.shape[0]
        cols = lapmod(rows, graph.data, graph.indptr, graph.indices, return_cost=False)[0]
        return np.arange(rows), cols

    SOLVERS["lapx"] = solve_lapmod


def get_solver(name):
    if name not in SOLVERS:
        raise NotImplementedError(f"{name} is not installed")
    return SOLVERS[name]


def random_graph(rng, shape, degree):
    """About `degree` allowed pairs per row, including a full matching. Needs rows <= columns."""
    rows = np.concatenate([np.repeat(np.arange(shape[0]), degree), np.arange(shape[0])])
    cols = np.concatenate(
        [rng.integers(0, shape[1], shape[0] * degree), rng.permutation(shape[1])[: shape[0]]]
    )
    # SciPy uses 32-bit indices for matrices of this size, but NumPy creates 64-bit ones.
    pairs = rows.astype(np.int32), cols.astype(np.int32)
    return coo_array((rng.uniform(1, 100, len(rows)), pairs), shape=shape).tocsr()


class SparseLapInstances(Benchmark):
    """Sparse OR-Library problems from the dataset cache."""

    param_names = ["solver", "instance"]
    params = [["assignite", "scipy", "lapx"], list(ORLIB["instances"])]

    def setup(self, solver, instance):
        self.solve = get_solver(solver)
        try:
            self.graph = load_orlib(instance)
        except FileNotFoundError as exc:
            raise NotImplementedError(
                f"Missing {instance}. Run python benchmarks/download.py"
            ) from exc

    def time_evaluation(self, *args):
        self.solve(self.graph)


class SparseLapScaling(Benchmark):
    """Random square graphs from tiny calls to large problems."""

    sizes = [10, 100, 1000, 10_000]
    if is_xslow():
        sizes.append(100_000)
    param_names = ["solver", "size", "degree"]
    params = [["assignite", "scipy", "lapx"], sizes, [5, 50]]

    def setup(self, solver, size, degree):
        self.solve = get_solver(solver)
        self.graph = random_graph(np.random.default_rng(1234), (size, size), degree)

    def time_evaluation(self, *args):
        self.solve(self.graph)


class SparseLapRectangular(Benchmark):
    """Wide graphs in CSR format and their transposes in CSC format."""

    param_names = ["solver", "shape", "tall"]
    params = [["assignite", "scipy"], [(5000, 5500), (5000, 20_000)], [False, True]]

    def setup(self, solver, shape, tall):
        self.solve = get_solver(solver)
        graph = random_graph(np.random.default_rng(1234), shape, 10)
        self.graph = graph.T if tall else graph

    def time_evaluation(self, *args):
        self.solve(self.graph)
