"""Tests for assignite's assignment solvers.

Most tests are ported from SciPy's test suite for
``scipy.optimize.linear_sum_assignment``
"""

import zlib
from itertools import permutations, product

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from assignite import linear_sum_assignment


def test_linear_sum_assignment_input_shape():
    with pytest.raises(ValueError, match="expected a matrix"):
        linear_sum_assignment([1, 2, 3])


def test_linear_sum_assignment_input_object():
    C = [[1, 2, 3], [4, 5, 6]]
    assert_array_equal(linear_sum_assignment(C), linear_sum_assignment(np.asarray(C)))


def test_linear_sum_assignment_input_bool():
    I = np.identity(3)
    assert_array_equal(linear_sum_assignment(I.astype(np.bool_)), linear_sum_assignment(I))


def test_linear_sum_assignment_input_string():
    I = np.identity(3)
    with pytest.raises(TypeError, match="Cannot cast array data"):
        linear_sum_assignment(I.astype(str))


def test_linear_sum_assignment_input_nan():
    I = np.diag([np.nan, 1, 1])
    with pytest.raises(ValueError, match="contains invalid numeric entries"):
        linear_sum_assignment(I)


def test_linear_sum_assignment_input_neginf():
    I = np.diag([1, -np.inf, 1])
    with pytest.raises(ValueError, match="contains invalid numeric entries"):
        linear_sum_assignment(I)


def test_linear_sum_assignment_input_inf():
    I = np.identity(3)
    I[:, 0] = np.inf
    with pytest.raises(ValueError, match="cost matrix is infeasible"):
        linear_sum_assignment(I)


def test_non_contiguous_input():
    C = np.arange(36, dtype=np.float64).reshape(6, 6)[::2, ::2]
    assert_array_equal(linear_sum_assignment(C), linear_sum_assignment(C.copy()))


def test_input_is_not_modified():
    C = np.array([[4.0, 1, 3], [2, 0, 5], [3, 2, 2]])
    original = C.copy()
    linear_sum_assignment(C, maximize=True)
    linear_sum_assignment(C.T)
    assert_array_equal(C, original)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint8, np.float16, ">f4", ">f8"])
@pytest.mark.parametrize("order", ["C", "F"])
def test_converted_input(dtype, order):
    C = np.random.default_rng(5).permutation(56).reshape(7, 8)
    expected = linear_sum_assignment(C.astype(np.float64))
    assert_array_equal(linear_sum_assignment(C.astype(dtype, order=order)), expected)


@pytest.mark.parametrize("dtype", [np.complex128, object])
def test_unsafe_casts_are_rejected(dtype):
    with pytest.raises(TypeError, match="Cannot cast array data"):
        linear_sum_assignment(np.eye(3, dtype=dtype))


@pytest.mark.parametrize("maximize", [1, np.True_])
def test_maximize_accepts_truthy_values(maximize):
    assert_array_equal(linear_sum_assignment(np.eye(3)[::-1], maximize)[1], [2, 1, 0])


def test_output_dtype():
    row_ind, col_ind = linear_sum_assignment(np.ones((3, 4)))
    assert row_ind.dtype == np.int64
    assert col_ind.dtype == np.int64


def test_constant_cost_matrix():
    n = 8
    C = np.ones((n, n))
    row_ind, col_ind = linear_sum_assignment(C)
    assert_array_equal(row_ind, np.arange(n))
    assert_array_equal(col_ind, np.arange(n))


@pytest.mark.parametrize("num_rows,num_cols", [(0, 0), (2, 0), (0, 3)])
def test_linear_sum_assignment_trivial_cost(num_rows, num_cols):
    C = np.empty(shape=(num_cols, num_rows))
    row_ind, col_ind = linear_sum_assignment(C)
    assert len(row_ind) == 0
    assert len(col_ind) == 0


SMALL_TEST_CASES = [
    # Square
    ([[400, 150, 400], [400, 450, 600], [300, 225, 300]], [150, 400, 300]),
    # Rectangular variant
    ([[400, 150, 400, 1], [400, 450, 600, 2], [300, 225, 300, 3]], [150, 2, 300]),
    ([[10, 10, 8], [9, 8, 1], [9, 7, 4]], [10, 1, 7]),
    # Square
    ([[10, 10, 8, 11], [9, 8, 1, 1], [9, 7, 4, 10]], [10, 1, 4]),
    # Rectangular variant
    ([[10, np.inf, np.inf], [np.inf, np.inf, 1], [np.inf, 7, np.inf]], [10, 1, 7]),
]


@pytest.mark.parametrize("sign,test_case", list(product([-1, 1], SMALL_TEST_CASES)))
def test_linear_sum_assignment_small_inputs(sign, test_case):
    cost_matrix, expected_cost = test_case
    maximize = sign == -1
    cost_matrix = sign * np.array(cost_matrix)
    expected_cost = sign * np.array(expected_cost)

    row_ind, col_ind = linear_sum_assignment(cost_matrix, maximize=maximize)
    assert_array_equal(row_ind, np.sort(row_ind))
    assert_array_equal(expected_cost, cost_matrix[row_ind, col_ind])

    cost_matrix = cost_matrix.T
    row_ind, col_ind = linear_sum_assignment(cost_matrix, maximize=maximize)
    assert_array_equal(row_ind, np.sort(row_ind))
    assert_array_equal(np.sort(expected_cost), np.sort(cost_matrix[row_ind, col_ind]))


@pytest.mark.parametrize("shape", [(1, 1), (5, 5), (7, 3), (3, 7), (60, 60)])
@pytest.mark.parametrize("maximize", [False, True])
def test_matches_brute_force_cost(shape, maximize):
    rng = np.random.default_rng(1234)
    C = rng.integers(0, 50, size=shape).astype(np.float64)
    row_ind, col_ind = linear_sum_assignment(C, maximize=maximize)
    cost = C[row_ind, col_ind].sum()

    nr, nc = shape
    assert len(row_ind) == len(col_ind) == min(nr, nc)
    assert len(set(row_ind)) == len(set(col_ind)) == min(nr, nc)

    if max(nr, nc) <= 7:
        Ct = C if nr <= nc else C.T
        best = (max if maximize else min)(
            Ct[np.arange(Ct.shape[0]), list(p)].sum()
            for p in permutations(range(Ct.shape[1]), Ct.shape[0])
        )
        assert cost == best


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("shape", [(5, 5), (3, 7), (8, 3), (3, 9), (17, 3)])
def test_forbidden_edges_against_enumeration(shape, maximize, dtype):
    rng = np.random.default_rng(42)
    cost = rng.integers(-3, 4, shape).astype(dtype)
    cost[rng.random(shape) < 0.4] = -np.inf if maximize else np.inf
    np.fill_diagonal(cost, 1)  # Guarantee a feasible assignment.

    # Enumerate injections from the smaller side using only Python scalars.
    small, large = sorted(shape)
    matrix = (cost if shape[0] <= shape[1] else cost.T).tolist()
    expected = (max if maximize else min)(
        sum(matrix[i][j] for i, j in enumerate(cols)) for cols in permutations(range(large), small)
    )
    rows, cols = linear_sum_assignment(cost, maximize=maximize)
    assert len(rows) == len(cols) == small
    assert np.all(np.diff(rows) > 0)
    assert len(set(cols)) == small
    assert np.all((0 <= rows) & (rows < shape[0]))
    assert np.all((0 <= cols) & (cols < shape[1]))
    assert np.isfinite(cost[rows, cols]).all()
    assert sum(cost[rows, cols].tolist()) == expected


@pytest.mark.parametrize("maximize", [False, True])
def test_infeasible_without_empty_rows_or_columns(maximize):
    # Two rows compete for the same single allowed column.
    cost = np.array([[1, np.inf, np.inf], [2, np.inf, np.inf], [3, 4, 5]])
    with pytest.raises(ValueError, match="infeasible"):
        linear_sum_assignment(-cost if maximize else cost, maximize=maximize)


def assert_optimal(cost_matrix, result, expected):
    """`result` is a valid assignment with the same total cost as `expected`.

    Optimal assignments are not unique when costs tie, so the assignments themselves may differ.
    """
    row_ind, col_ind = result
    assert len(row_ind) == len(expected[0])
    assert len(set(row_ind)) == len(row_ind)
    assert len(set(col_ind)) == len(col_ind)
    assert_array_equal(row_ind, np.sort(row_ind))
    assert_allclose(cost_matrix[row_ind, col_ind].sum(), cost_matrix[expected].sum(), rtol=1e-12)


@pytest.mark.parametrize("seed", range(20))
def test_matches_scipy(seed):
    scipy_optimize = pytest.importorskip("scipy.optimize")

    rng = np.random.default_rng(seed)
    nr, nc = rng.integers(1, 80, size=2)
    C = rng.integers(1, 100, size=(nr, nc)).astype(np.float64)
    C[rng.random((nr, nc)) < 0.3] = np.inf

    for maximize in (False, True):
        M = -C if maximize else C
        try:
            expected = scipy_optimize.linear_sum_assignment(M, maximize=maximize)
        except ValueError as exc:
            with pytest.raises(ValueError, match=str(exc)):
                linear_sum_assignment(M, maximize=maximize)
            continue
        assert_optimal(M, linear_sum_assignment(M, maximize=maximize), expected)


def _cost_matrix(kind, shape, rng):
    if kind == "uniform":
        return rng.uniform(-20, 20, shape)
    if kind == "ties":
        return rng.integers(0, 3, shape).astype(np.float64)
    if kind == "forbidden":
        C = rng.uniform(0, 100, shape)
        C[rng.random(shape) < 0.8] = np.inf
        return C
    if kind == "spatial":
        P, Q = rng.uniform(-1, 1, (shape[0], 2)), rng.uniform(-1, 1, (shape[1], 2))
        return ((P[:, None] - Q[None]) ** 2).sum(axis=-1)
    if kind == "logarithmic":
        return 10.0 ** rng.uniform(-20, 20, shape)
    raise ValueError(kind)


# Sizes around multiples of the SIMD width exercise the padded columns.
@pytest.mark.parametrize(
    "shape",
    [
        (1, 1),
        (1, 9),
        (9, 1),
        (7, 7),
        (8, 8),
        (9, 9),
        (15, 40),
        (40, 15),
        (64, 64),
        (65, 65),
        (120, 200),
        (509, 63),
    ],
)
@pytest.mark.parametrize("kind", ["uniform", "ties", "forbidden", "spatial", "logarithmic"])
@pytest.mark.parametrize("maximize", [False, True])
def test_matches_scipy_cost_types(shape, kind, maximize):
    scipy_optimize = pytest.importorskip("scipy.optimize")

    rng = np.random.default_rng(zlib.crc32(repr((shape, kind, maximize)).encode()))
    C = _cost_matrix(kind, shape, rng)
    if maximize:
        C = -C
    try:
        expected = scipy_optimize.linear_sum_assignment(C, maximize=maximize)
    except ValueError as exc:
        with pytest.raises(ValueError, match=str(exc)):
            linear_sum_assignment(C, maximize=maximize)
        return
    assert_optimal(C, linear_sum_assignment(C, maximize=maximize), expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["uniform", "ties", "forbidden", "spatial"])
def test_small_problems_match_scipy(kind, dtype):
    # Covers every size on both sides of the switch from the compact to the general solver.
    scipy_optimize = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(3)
    for n in range(1, 45):
        for shape in [(n, n), (n, n + rng.integers(1, 9)), (n + rng.integers(1, 9), n)]:
            C = _cost_matrix(kind, shape, rng).astype(dtype)
            try:
                expected = scipy_optimize.linear_sum_assignment(C)
            except ValueError as exc:
                with pytest.raises(ValueError, match=str(exc)):
                    linear_sum_assignment(C)
                continue
            result = linear_sum_assignment(C)
            assert len(result[0]) == len(set(result[1])) == min(shape)
            assert np.all(np.diff(result[0]) > 0)
            assert_allclose(
                C[result].sum(dtype=float),
                C[expected].sum(dtype=float),
                rtol=1e-12 if dtype == np.float64 else 1e-5,
                atol=0 if dtype == np.float64 else 1e-5,
            )


def test_costs_with_overflowing_total():
    # The sum of the costs is infinite, but the problem is feasible.
    C = np.full((5, 5), 1e308)
    np.fill_diagonal(C[:, ::-1], 9e307)
    assert_array_equal(linear_sum_assignment(C)[1], [4, 3, 2, 1, 0])


def test_overflowing_differences_do_not_crash():
    # Differences of these costs are infinite and produce NaN. The search used to read out of bounds
    # where vector minima do not skip NaN (x86-64 and Windows).
    signs = ["+-0++", "-0++0", "-000-", "-0-+-", "+0+++", "0-+++"]
    C = np.array([["-0+".index(sign) - 1 for sign in row] for row in signs]) * 1.7e308
    row_ind, col_ind = linear_sum_assignment(C)
    assert len(row_ind) == 5
    assert_array_equal(np.sort(col_ind), np.arange(5))


@pytest.mark.parametrize("shape", [(50, 50), (30, 70), (70, 30), (512, 127)])
def test_float32_input(shape):
    scipy_optimize = pytest.importorskip("scipy.optimize")

    rng = np.random.default_rng(7)
    C = rng.uniform(0, 10, shape).astype(np.float32)
    row_ind, col_ind = linear_sum_assignment(C)
    expected = scipy_optimize.linear_sum_assignment(C.astype(np.float64))

    exact = C.astype(np.float64)
    assert_allclose(exact[row_ind, col_ind].sum(), exact[expected].sum(), rtol=1e-6)
    assert_array_equal(row_ind, np.sort(row_ind))


def test_maximize_rejects_positive_inf():
    # As in scipy: maximizing over +inf is unbounded, while -inf is a forbidden pairing.
    with pytest.raises(ValueError, match="invalid numeric entries"):
        linear_sum_assignment(np.diag([1.0, np.inf]), maximize=True)

    C = np.array([[1.0, -np.inf], [-np.inf, 2.0]])
    row_ind, col_ind = linear_sum_assignment(C, maximize=True)
    assert_array_equal(col_ind, [0, 1])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("maximize", [False, True])
def test_wide_independent_minima_and_collision(dtype, maximize):
    cost = np.full((4, 131), np.inf, dtype=dtype)
    columns = [0, 63, 64, 130]
    cost[np.arange(4), columns] = 1
    if maximize:
        cost = -cost
    rows, cols = linear_sum_assignment(cost, maximize=maximize)
    assert_array_equal(rows, np.arange(4))
    assert_array_equal(cols, columns)

    # A shared best column requires the general assignment solver.
    cost[3, 0] = 0
    assert_array_equal(linear_sum_assignment(cost, maximize=maximize)[1], columns)
    cost[3, 130] = cost[3, 1]
    with pytest.raises(ValueError, match="infeasible"):
        linear_sum_assignment(cost, maximize=maximize)


@pytest.mark.parametrize("shape", [(1, 257), (257, 1)])
def test_single_assignment_ties_and_invalid(shape):
    cost = np.ones(shape)
    cost.flat[[99, 210]] = 0
    rows, cols = linear_sum_assignment(cost)
    assert (rows[0], cols[0]) == ((0, 99) if shape[0] == 1 else (99, 0))
    cost.flat[-1] = np.nan
    with pytest.raises(ValueError, match="invalid numeric entries"):
        linear_sum_assignment(cost)


def test_wide_collision_can_displace_earlier_row():
    cost = np.full((3, 129), np.inf)
    cost[0, [0, 1]] = [0, 1]
    cost[1, [1, 2]] = [0, 1]
    cost[2, 0] = 0
    rows, cols = linear_sum_assignment(cost)
    assert_array_equal(rows, [0, 1, 2])
    assert_array_equal(cols, [1, 2, 0])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("maximize", [False, True])
def test_biased_costs_with_outliers(dtype, maximize):
    scipy = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(411)
    n = 197
    cost = rng.random((n, n)) + 30 * rng.random((n, 1)) + 30 * rng.random(n)
    cost[rng.random(cost.shape) < 0.1] = 1e35
    cost = cost.astype(dtype)
    if maximize:
        cost = -cost
    expected = scipy.linear_sum_assignment(cost, maximize=maximize)
    result = linear_sum_assignment(cost, maximize=maximize)
    assert_array_equal(np.sort(result[1]), np.arange(n))
    assert_allclose(
        cost[result].sum(dtype=float),
        cost[expected].sum(dtype=float),
        rtol=1e-12 if dtype == np.float64 else 1e-6,
    )


def test_biased_costs_without_feasible_matching():
    rng = np.random.default_rng(123)
    cost = rng.random((160, 160)) + 30 * rng.random((160, 1))
    cost[:2, 1:] = np.inf
    with pytest.raises(ValueError, match="infeasible"):
        linear_sum_assignment(cost)


@pytest.mark.parametrize("maximize", [False, True])
def test_permuted_rank_one_with_offsets(maximize):
    rng = np.random.default_rng(411)
    n = 193
    a, b = rng.permutation(n), rng.permutation(n)
    cost = np.outer(a, b) + rng.integers(0, n, (n, 1)) + rng.integers(0, n, n)
    rows, cols = linear_sum_assignment(cost, maximize=maximize)
    assert_array_equal(b[cols], a[rows] if maximize else n - 1 - a[rows])


def test_sorted_candidate_needs_global_certificate():
    # The adjacent pairs still look optimal, but a distant cheap edge
    # changes the optimum. The solver must check the entire matrix.
    scipy = pytest.importorskip("scipy.optimize")
    cost = np.outer(np.arange(160), np.arange(160)).astype(float)
    cost[20, 20] = -1e6
    expected = scipy.linear_sum_assignment(cost)
    rows, cols = linear_sum_assignment(cost)
    assert cols[20] == 20
    assert cost[rows, cols].sum() == cost[expected].sum()


@pytest.mark.parametrize("shape", [(300, 300), (200, 700), (700, 200)])
@pytest.mark.parametrize("kind", ["uniform", "ties", "forbidden", "spatial", "logarithmic"])
def test_shortlists_match_scipy(shape, kind):
    # Large enough for rows to keep a shortlist instead of all their columns.
    scipy = pytest.importorskip("scipy.optimize")
    cost = _cost_matrix(kind, shape, np.random.default_rng(7))
    expected = scipy.linear_sum_assignment(cost)
    result = linear_sum_assignment(cost)
    assert_allclose(cost[result].sum(), cost[expected].sum(), rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_unaligned_and_byte_swapped_costs(dtype):
    cost = np.ndarray(
        (17, 17), dtype, buffer=bytearray(17 * 17 * np.dtype(dtype).itemsize + 1), offset=1
    )
    cost[:] = np.random.default_rng(42).random(cost.shape)
    expected = linear_sum_assignment(cost.copy())
    assert_array_equal(linear_sum_assignment(cost), expected)
    assert_array_equal(linear_sum_assignment(cost.astype(cost.dtype.newbyteorder())), expected)


@pytest.mark.parametrize("n", [1, 7, 60, 300])
@pytest.mark.parametrize("scale", [0, 1, 100])
def test_warm_start_from_any_prices(n, scale):
    # Bad starting prices and partners may cost time, but must not change the optimum.
    from assignite import _lap_cpp

    rng = np.random.default_rng(n)
    prices, previous = rng.normal(0, 1, n) * scale, rng.permutation(n)
    for high in [3, 1000]:
        cost = rng.integers(0, high, (n, n)).astype(float)
        rows, cols = linear_sum_assignment(cost)
        warm = _lap_cpp.linear_sum_assignment_warm(cost, False, prices, previous)
        assert_array_equal(np.sort(warm), rows)
        assert cost[rows, warm].sum() == cost[rows, cols].sum()
        # `prices` now holds optimal ones: every row gets one of its cheapest columns.
        reduced = cost - prices
        assert_allclose(reduced[rows, warm], reduced.min(axis=1), atol=1e-9)
        previous = warm
