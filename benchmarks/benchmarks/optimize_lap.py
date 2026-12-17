"""Benchmarks for linear_sum_assignment.

Every benchmark is parametrized by `solver`, so assignite is timed side by
side with scipy.optimize.linear_sum_assignment as a baseline.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ._datasets import LAP, load_lap
from .common import SEEDS, WORKERS, Benchmark, is_xslow, safe_import

SOLVERS = {}

with safe_import():
    from assignite import linear_sum_assignment as assignite_lsa

    SOLVERS["assignite"] = assignite_lsa

with safe_import():
    from scipy.optimize import linear_sum_assignment as scipy_lsa

    SOLVERS["scipy"] = scipy_lsa


with safe_import():
    from lap import lapjv, lapmod

    def solve_lapjv(cost):
        return lapjv(cost, return_cost=False)[0]

    def solve_lapmod(cost):
        return lapmod(len(cost), *sparse_edges(cost), return_cost=False)[0]

    SOLVERS["lap.lapjv"] = solve_lapjv
    SOLVERS["lap.lapmod"] = solve_lapmod


with safe_import():
    from ortools.graph.python.linear_sum_assignment import SimpleLinearSumAssignment

    def solve_ortools(cost):
        solver = SimpleLinearSumAssignment()
        rows, cols = np.indices(cost.shape, dtype=np.int32)
        solver.add_arcs_with_cost(rows.ravel(), cols.ravel(), cost.ravel())
        if solver.solve() != solver.OPTIMAL:
            raise RuntimeError("OR-Tools did not find an optimal assignment")
        mates = map(solver.right_mate, range(len(cost)))
        return np.fromiter(mates, dtype=np.int64, count=len(cost))

    SOLVERS["ortools"] = solve_ortools


def sparse_edges(cost):
    # All generated finite edge weights are positive. np.nonzero returns row-major order.
    rows, cols = np.nonzero(np.isfinite(cost))
    offsets = np.empty(len(cost) + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(np.bincount(rows, minlength=len(cost)), out=offsets[1:])
    return cost[rows, cols], offsets, cols.astype(np.int32)


with safe_import():
    from scipy.sparse import csr_array
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching

    def solve_scipy_sparse(cost):
        values, offsets, cols = sparse_edges(cost)
        graph = csr_array((values, cols, offsets), shape=cost.shape)
        return min_weight_full_bipartite_matching(graph)[1]

    SOLVERS["scipy-sparse"] = solve_scipy_sparse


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
    params = [SOLVER_NAMES, WORKERS]

    def setup(self, solver, threads):
        self.solve = get_solver(solver)
        rng = np.random.default_rng(1234)
        self.cost_matrices = [random_uniform(rng, self.shape) for _ in range(20)]

    def time_evaluation(self, solver, threads):
        with ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(self.solve, self.cost_matrices))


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


class LapInstances(_SingleSolve):
    """Fixed single-objective matrices with reference minimum costs."""

    param_names = ["solver", "instance"]
    params = [SOLVER_NAMES + ["lap.lapjv"], list(LAP["instances"])]

    def setup(self, solver, instance):
        self.solve = get_solver(solver)
        try:
            self.cost_matrix = np.asarray(load_lap(instance), dtype=np.float64)
        except FileNotFoundError as exc:
            raise NotImplementedError(
                f"Missing {instance}. Run python benchmarks/download.py"
            ) from exc
        except ValueError as exc:
            raise ValueError(
                f"Invalid {instance} cache. Run python benchmarks/download.py"
            ) from exc

        # Check the result once outside the timed call. LAPJV returns columns only.
        result = self.solve(self.cost_matrix)
        order = np.arange(len(self.cost_matrix))
        rows, cols = (order, result) if solver == "lap.lapjv" else result
        np.testing.assert_array_equal(rows, order)
        np.testing.assert_array_equal(np.sort(cols), order)
        score = self.cost_matrix[rows, cols].sum()
        np.testing.assert_allclose(score, LAP["instances"][instance]["optimum"], rtol=1e-12)


class LapDenseSolvers(_SingleSolve):
    """Finite square problems for dense Jonker-Volgenant implementations."""

    param_names = ["solver", "size", "kind"]
    params = [SOLVER_NAMES + ["lap.lapjv"], [64, 256, 1024], ["uniform", "spatial"]]

    def setup(self, solver, size, kind):
        self.solve = get_solver(solver)
        self.cost_matrix = COST_FUNCS[kind](np.random.default_rng(1234), (size, size))


class LapIntegerSolvers(_SingleSolve):
    """Time from a dense integer matrix through retrieval of the assignment."""

    param_names = ["solver", "size"]
    params = [SOLVER_NAMES + ["lap.lapjv", "ortools"], [32, 128, 512]]

    def setup(self, solver, size):
        self.solve = get_solver(solver)
        self.cost_matrix = np.random.default_rng(1234).integers(-1000, 1000, (size, size))

    def peakmem_solve(self, *args):
        self.solve(self.cost_matrix)


class LapSparseSolvers(_SingleSolve):
    """Start from dense matrices with forbidden pairs, including CSR conversion in timing."""

    param_names = ["solver", "size", "density"]
    params = [SOLVER_NAMES + ["lap.lapmod", "scipy-sparse"], [256, 1024], [0.01, 0.1]]

    def setup(self, solver, size, density):
        self.solve = get_solver(solver)
        rng = np.random.default_rng(1234)
        allowed = rng.random((size, size)) < density
        allowed[np.arange(size), rng.permutation(size)] = True
        self.cost_matrix = np.full((size, size), np.inf)
        self.cost_matrix[allowed] = rng.integers(1, 1001, allowed.sum())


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


def _memory_cost(shape, dtype, layout="C"):
    # Fill in blocks so every layout and dtype gets identical values without
    # a second full matrix contributing to the process peak during setup.
    cost = np.empty(shape, dtype=dtype, order="F" if layout == "F" else "C")
    if layout == "reversed":
        cost = cost[:, ::-1]
    rng = np.random.default_rng(1234)
    for start in range(0, len(cost), 64):
        block = cost[start : start + 64]
        block[:] = rng.random(block.shape, dtype=np.float32)
    return cost


class LapMemory(Benchmark):
    """Peak process memory for square inputs, including any dtype conversion."""

    sizes = [512, 2048]
    if is_xslow():
        sizes.append(4096)
    param_names = ["solver", "size", "dtype"]
    params = [["input-only", *SOLVER_NAMES, "lap.lapjv"], sizes, ["float32", "float64"]]

    def setup(self, solver, size, dtype):
        self.solve = None if solver == "input-only" else get_solver(solver)
        self.cost_matrix = _memory_cost((size, size), dtype)

    def peakmem_solve(self, *args):
        if self.solve is not None:
            self.solve(self.cost_matrix)


class LapMemoryLayout(Benchmark):
    """Compare layouts and shapes with the same 32 MiB of float64 input."""

    param_names = ["solver", "layout", "maximize"]
    params = [SOLVER_NAMES, ["C", "F", "reversed", "wide", "tall"], [False, True]]

    def setup(self, solver, layout, maximize):
        self.solve = get_solver(solver)
        shape = {"wide": (1024, 4096), "tall": (4096, 1024)}.get(layout, (2048, 2048))
        self.cost_matrix = _memory_cost(shape, "float64", layout)

    def peakmem_solve(self, solver, layout, maximize):
        self.solve(self.cost_matrix, maximize=maximize)


class LapSeeded(_SingleSolve):
    """Compare solvers on independent samples of the same distribution."""

    param_names = ["solver", "kind", "seed"]
    params = [SOLVER_NAMES, ["uniform", "spatial"], SEEDS]

    def setup(self, solver, kind, seed):
        self.solve = get_solver(solver)
        self.cost_matrix = COST_FUNCS[kind](np.random.default_rng(seed), (256, 256))
