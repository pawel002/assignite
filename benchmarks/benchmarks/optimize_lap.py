"""Benchmarks for linear_sum_assignment.

Every benchmark is parametrized by `solver`, so assignite is timed side by
side with scipy.optimize.linear_sum_assignment as a baseline.
"""

from concurrent.futures import ThreadPoolExecutor, wait

import numpy as np

from .common import Benchmark, is_xslow, safe_import

SOLVERS = {}

with safe_import():
    from assignite import linear_sum_assignment as assignite_lsa

    SOLVERS["assignite"] = assignite_lsa

with safe_import():
    from scipy.optimize import linear_sum_assignment as scipy_lsa

    SOLVERS["scipy"] = scipy_lsa


SOLVER_NAMES = ["assignite", "scipy"]


def get_solver(name):
    if name not in SOLVERS:
        raise NotImplementedError(f"{name} is not installed")
    return SOLVERS[name]


def random_uniform(rng, shape):
    return rng.uniform(-20, 20, shape)


def random_logarithmic(rng, shape):
    return 10 ** rng.uniform(-20, 20, shape)


def random_integer(rng, shape):
    return rng.integers(-1000, 1000, shape).astype(np.float64)


def random_binary(rng, shape):
    return rng.integers(0, 2, shape).astype(np.float64)


def random_spatial(rng, shape):
    P = rng.uniform(-1, 1, size=(shape[0], 2))
    Q = rng.uniform(-1, 1, size=(shape[1], 2))
    return ((P[:, None, :] - Q[None, :, :]) ** 2).sum(axis=-1)


def random_sparse_inf(rng, shape):
    """~90% of entries forbidden (+inf), with a guaranteed feasible assignment."""
    cost = rng.uniform(0, 100, shape)
    cost[rng.random(shape) < 0.9] = np.inf
    n = min(shape)
    rows = rng.permutation(shape[0])[:n]
    cols = rng.permutation(shape[1])[:n]
    cost[rows, cols] = rng.uniform(0, 100, n)
    return cost


COST_FUNCS = {
    "uniform": random_uniform,
    "spatial": random_spatial,
    "logarithmic": random_logarithmic,
    "integer": random_integer,
    "binary": random_binary,
    "sparse_inf": random_sparse_inf,
}


class LinearAssignment(Benchmark):
    sizes = [100, 200, 300, 400]
    if is_xslow():
        sizes += [1000, 2000]
    shapes = [(i, i) for i in sizes]
    shapes += [(i, 2 * i) for i in sizes]
    shapes += [(2 * i, i) for i in sizes]

    param_names = ["solver", "shape", "cost_type"]
    params = [SOLVER_NAMES, shapes, list(COST_FUNCS)]

    def setup(self, solver, shape, cost_type):
        self.solve = get_solver(solver)
        rng = np.random.default_rng(1234)
        self.cost_matrix = COST_FUNCS[cost_type](rng, shape)

    def time_evaluation(self, *args):
        self.solve(self.cost_matrix)


class LinearAssignmentMaximize(Benchmark):
    param_names = ["solver", "size"]
    params = [SOLVER_NAMES, [100, 400]]

    def setup(self, solver, size):
        self.solve = get_solver(solver)
        rng = np.random.default_rng(1234)
        self.cost_matrix = random_uniform(rng, (size, size))

    def time_evaluation(self, *args):
        self.solve(self.cost_matrix, maximize=True)


class ParallelLinearAssignment(Benchmark):
    shape = (100, 100)
    param_names = ["solver", "threads"]
    params = [SOLVER_NAMES, [1, 2, 4]]

    def setup(self, solver, threads):
        self.solve = get_solver(solver)
        rng = np.random.default_rng(1234)
        self.cost_matrices = [random_uniform(rng, self.shape) for _ in range(20)]

    def time_evaluation(self, solver, threads):
        with ThreadPoolExecutor(max_workers=threads) as pool:
            wait({pool.submit(self.solve, cost_matrix) for cost_matrix in self.cost_matrices})


class LinearAssignmentFloat32(Benchmark):
    """float32 input: assignite solves in float32, scipy converts to float64."""

    param_names = ["solver", "size", "cost_type"]
    params = [SOLVER_NAMES, [400, 1000], ["uniform", "spatial", "integer"]]

    def setup(self, solver, size, cost_type):
        self.solve = get_solver(solver)
        rng = np.random.default_rng(1234)
        self.cost_matrix = COST_FUNCS[cost_type](rng, (size, size)).astype(np.float32)

    def time_evaluation(self, *args):
        self.solve(self.cost_matrix)


class _SingleSolve(Benchmark):
    """Keep matrix generation and input layout changes outside the timed call."""

    def time_evaluation(self, *args):
        self.solve(self.cost_matrix)


class LapScaling(_SingleSolve):
    """End-to-end cost from tiny calls to large dense square problems."""

    sizes = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    if is_xslow():
        sizes += [2048, 4096, 8192]
    param_names = ["solver", "size"]
    params = [SOLVER_NAMES, sizes]

    def setup(self, solver, size):
        self.solve = get_solver(solver)
        self.cost_matrix = random_uniform(np.random.default_rng(1234), (size, size))


class LapPadding(_SingleSolve):
    """Compare widths around the eight-lane boundary with the same row count."""

    param_names = ["solver", "width", "dtype"]
    params = [SOLVER_NAMES, [7, 8, 9, 15, 16, 17, 255, 256, 257], ["float32", "float64"]]

    def setup(self, solver, width, dtype):
        self.solve = get_solver(solver)
        # Each trio shares the same costs. Extra columns are too expensive to use.
        # Keep all three shapes wide so none uses square-only column reduction.
        rows = (width + 1) // 8 * 8 - 2
        self.cost_matrix = np.full((rows, width), 100, dtype=dtype)
        self.cost_matrix[:, :rows] = random_uniform(np.random.default_rng(1234), (rows, rows))


class LapRectangular(Benchmark):
    """Highly rectangular problems and their transposes, both in C order."""

    param_names = ["solver", "shape", "maximize"]
    params = [SOLVER_NAMES, [(16, 10000), (10000, 16), (100, 10000), (10000, 100)], [False, True]]

    def setup(self, solver, shape, maximize):
        self.solve = get_solver(solver)
        costs = random_uniform(np.random.default_rng(1234), sorted(shape))
        self.cost_matrix = costs if shape[0] < shape[1] else costs.T.copy()

    def time_evaluation(self, solver, shape, maximize):
        self.solve(self.cost_matrix, maximize=maximize)


class LapInput(_SingleSolve):
    """Measure dtype and layout conversion with identical, exactly representable costs."""

    param_names = ["solver", "dtype", "layout"]
    params = [SOLVER_NAMES, ["float32", "float64", "int32", "int64"], ["C", "F", "sliced"]]

    def setup(self, solver, dtype, layout):
        self.solve = get_solver(solver)
        costs = np.random.default_rng(1234).integers(-1000, 1000, (256, 256))
        if layout == "sliced":
            self.cost_matrix = np.empty((256, 512), dtype=dtype)[:, ::2]
            self.cost_matrix[:] = costs
        else:
            self.cost_matrix = costs.astype(dtype, order=layout)
