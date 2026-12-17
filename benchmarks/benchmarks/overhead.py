"""Compare equivalent solves at the public API, pybind11 and C++ layers."""

from importlib import import_module
from statistics import median
from timeit import timeit

import numpy as np

from .common import Benchmark

LAYERS = ["public", "binding", "native"]


def _native_timer():
    try:
        return import_module("assignite._benchmark_cpp")
    except ModuleNotFoundError as exc:
        if exc.name != "assignite._benchmark_cpp":
            raise
        raise NotImplementedError("Build with -Dbenchmark_kernels=true for native timing") from exc


class _Overhead(Benchmark):
    def track_seconds(self, layer, *args):
        """Median seconds per solve across five batches after setup and validation."""
        if layer == "native":
            return median(self.native(self.repeats)[0] for _ in range(5))
        solve = self.public if layer == "public" else self.binding
        return median(timeit(solve, number=self.repeats) for _ in range(5)) / self.repeats

    track_seconds.unit = "seconds"


class LapOverhead(_Overhead):
    """Include input conversion only in public timings."""

    param_names = ["layer", "size", "input_kind"]
    params = [LAYERS, [4, 16, 64, 256], ["float64", "float32", "int32", "fortran"]]

    def setup(self, layer, size, input_kind):
        from assignite import _lap_cpp, linear_sum_assignment

        costs = np.random.default_rng(42).integers(-1000, 1000, (size, size))
        if input_kind == "fortran":
            costs = costs.astype(np.float64, order="F")
        else:
            costs = costs.astype(input_kind)
        dtype = np.float32 if input_kind == "float32" else np.float64
        prepared = np.ascontiguousarray(costs, dtype=dtype)
        self.repeats = {4: 10000, 16: 5000, 64: 500, 256: 25}[size]
        self.public = lambda: linear_sum_assignment(costs, False)
        self.binding = lambda: _lap_cpp.linear_sum_assignment(prepared, False)
        expected = self.public()
        np.testing.assert_array_equal(self.binding(), expected)
        if layer == "native":
            timer = _native_timer()
            self.native = lambda repeats: timer.lap(prepared, repeats)
            np.testing.assert_array_equal(self.native(1)[1:], expected)


class QapOverhead(_Overhead):
    """Single-worker exact search with no seeds or heuristic initialization."""

    param_names = ["layer", "method", "size"]
    params = [LAYERS, ["bf", "bb"], [3, 5, 8]]

    def setup(self, layer, method, size):
        from assignite import _qap_cpp, quadratic_assignment

        A, B = np.random.default_rng(42).random((2, size, size))
        self.repeats = {3: 200, 5: 100, 8: 10}[size]
        options = {"workers": 1}
        start = np.arange(size, dtype=np.int64)
        if method == "bb":
            options["P0"] = start

        def binding():
            if method == "bf":
                return _qap_cpp.brute_force(A, B, None, 1)[0]
            # The binding updates the permutation in place. Reset it on every call.
            perm = start.copy()
            _qap_cpp.branch_and_bound(A, B, None, perm, 1)
            return perm

        self.binding = binding
        self.public = lambda: quadratic_assignment(A, B, method, options)
        expected = self.public().col_ind
        np.testing.assert_array_equal(self.binding(), expected)
        if layer == "native":
            timer = _native_timer()
            self.native = lambda repeats: timer.qap(A, B, method == "bb", repeats)
            np.testing.assert_array_equal(self.native(2)[1], expected)
