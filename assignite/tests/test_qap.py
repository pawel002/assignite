"""Tests for quadratic_assignment."""

import itertools
import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from assignite import quadratic_assignment


def _score(A, B, perm):
    """Direct definition on Python scalars, independent of NumPy's dtype arithmetic."""
    if not perm:
        return 0
    terms = (A[i][j] * B[u][v] for i, u in enumerate(perm) for j, v in enumerate(perm))
    if isinstance(A[0][0], float) or isinstance(B[0][0], float):
        return math.fsum(terms)
    return sum(terms)


def objective(A, B, perm):
    return _score(A.tolist(), B.tolist(), perm.tolist())


def exhaustive(A, B, maximize=False, partial_match=None):
    n = len(A)
    A, B = A.tolist(), B.tolist()
    fixed = dict(partial_match) if partial_match is not None else {}
    free_rows = [i for i in range(n) if i not in fixed]
    free_values = [v for v in range(n) if v not in fixed.values()]
    best = None
    for values in itertools.permutations(free_values):
        perm = [None] * n
        for i, v in fixed.items():
            perm[i] = v
        for i, v in zip(free_rows, values, strict=True):
            perm[i] = v
        value = _score(A, B, perm)
        if best is None or (value > best if maximize else value < best):
            best = value
    return best


def random_problem(n, seed, integer=False, symmetric=False):
    rng = np.random.default_rng(seed)
    if integer:
        A, B = rng.integers(0, 5, (n, n)), rng.integers(0, 5, (n, n))
    else:
        A, B = rng.uniform(0, 1, (n, n)), rng.uniform(0, 1, (n, n))
    if symmetric:
        A, B = A + A.T, B + B.T
    return A, B


def random_graph_pair(n, density, seed):
    """Adjacency matrix of a random graph and of a relabeled copy, and the relabeling."""
    rng = np.random.default_rng(seed)
    A = np.triu(rng.random((n, n)) < density, 1).astype(float)
    A = A + A.T
    perm = rng.permutation(n)
    B = np.empty_like(A)
    B[np.ix_(perm, perm)] = A  # B[perm[i], perm[j]] = A[i, j]
    return A, B, perm


# ------------------------------------------------------------------------------------------
# Independent checks against the problem definition
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", range(1, 8))
@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("integer", [False, True])
def test_brute_force_is_exact(n, maximize, integer):
    A, B = random_problem(n, seed=n, integer=integer)
    res = quadratic_assignment(A, B, method="bf", options={"maximize": maximize})
    assert_array_equal(np.sort(res.col_ind), np.arange(n))
    expected = exhaustive(A, B, maximize)
    score = objective(A, B, res.col_ind)
    if integer:
        assert res.fun == score == expected
    else:
        assert_allclose([res.fun, score], expected, rtol=1e-12)
    assert res.nit == math.factorial(n)


@pytest.mark.parametrize("maximize", [False, True])
def test_brute_force_partial_match(maximize):
    A, B = random_problem(7, seed=3)
    seeds = np.array([[0, 4], [5, 1]])
    res = quadratic_assignment(
        A, B, method="bf", options={"maximize": maximize, "partial_match": seeds}
    )
    assert_array_equal(res.col_ind[seeds[:, 0]], seeds[:, 1])
    assert_allclose(res.fun, exhaustive(A, B, maximize, seeds))


@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("large_offsets", [False, True])
def test_seeded_integer_solutions_against_enumeration(maximize, large_offsets):
    # Seven free nodes exercise recursive bounds as well as prefix pruning.
    rng = np.random.default_rng(42)
    A = rng.integers(-100, 101, (9, 9), dtype=np.int16)
    B = rng.integers(0, 256, (9, 9), dtype=np.uint8)
    if large_offsets:
        A = 2**55 + A.astype(np.int64) * 2**30
        B = B.astype(np.int64) - 2**60
    seeds = np.array([[7, 0], [1, 5]])
    expected = exhaustive(A, B, maximize, seeds)
    for method in ("bf", "bb"):
        for workers in (1, 3):
            options = {"partial_match": seeds, "maximize": maximize, "workers": workers}
            res = quadratic_assignment(A, B, method=method, options=options)
            assert_array_equal(np.sort(res.col_ind), np.arange(len(A)))
            assert_array_equal(res.col_ind[seeds[:, 0]], seeds[:, 1])
            assert isinstance(res.fun, (int, np.integer))
            assert int(res.fun) == objective(A, B, res.col_ind) == expected


@pytest.mark.parametrize("method", ["faq", "aa"])
@pytest.mark.parametrize("maximize", [False, True])
def test_heuristic_integer_score(method, maximize):
    rng = np.random.default_rng(7)
    A, B = rng.integers(-100, 101, (2, 8, 8), dtype=np.int8)
    seeds = np.array([[3, 5], [2, 0]])
    options = {"partial_match": seeds, "maximize": maximize}
    res = quadratic_assignment(A, B, method=method, options=options)
    assert_array_equal(np.sort(res.col_ind), np.arange(len(A)))
    assert_array_equal(res.col_ind[seeds[:, 0]], seeds[:, 1])
    assert res.fun == objective(A, B, res.col_ind)


def test_brute_force_does_not_depend_on_workers():
    A, B = random_problem(8, seed=5, integer=True)  # many ties
    results = [quadratic_assignment(A, B, method="bf", options={"workers": w}) for w in (1, 3, 8)]
    for res in results[1:]:
        assert_array_equal(res.col_ind, results[0].col_ind)


# ------------------------------------------------------------------------------------------
# FAQ: compare with scipy on instances without ties
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [5, 20, 60])
@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("symmetric", [False, True])
def test_faq_matches_scipy(n, maximize, symmetric):
    scipy_optimize = pytest.importorskip("scipy.optimize")
    A, B = random_problem(n, seed=n, symmetric=symmetric)
    options = {"maximize": maximize}
    expected = scipy_optimize.quadratic_assignment(A, B, method="faq", options=options)
    res = quadratic_assignment(A, B, method="faq", options=options)
    assert_array_equal(res.col_ind, expected.col_ind)
    assert_allclose(res.fun, expected.fun)
    assert res.nit == expected.nit


@pytest.mark.parametrize("maximize", [False, True])
def test_faq_partial_match_matches_scipy(maximize):
    scipy_optimize = pytest.importorskip("scipy.optimize")
    A, B = random_problem(30, seed=11)
    options = {"maximize": maximize, "partial_match": np.array([[0, 3], [7, 12], [20, 1]])}
    expected = scipy_optimize.quadratic_assignment(A, B, method="faq", options=options)
    res = quadratic_assignment(A, B, method="faq", options=options)
    assert_array_equal(res.col_ind, expected.col_ind)
    assert_allclose(res.fun, expected.fun)


def test_faq_custom_p0_matches_scipy():
    scipy_optimize = pytest.importorskip("scipy.optimize")
    A, B = random_problem(15, seed=2)
    rng = np.random.default_rng(0)
    P0 = np.eye(15)[rng.permutation(15)] * 0.5 + 0.5 / 15
    expected = scipy_optimize.quadratic_assignment(A, B, options={"P0": P0})
    res = quadratic_assignment(A, B, options={"P0": P0})
    assert_array_equal(res.col_ind, expected.col_ind)


@pytest.mark.parametrize("method", ["faq", "aa"])
def test_graph_matching_recovers_isomorphism(method):
    A, B, perm = random_graph_pair(60, 0.3, seed=1)
    res = quadratic_assignment(A, B, method=method, options={"maximize": True})
    assert res.fun == A.sum()  # every edge matched
    assert_allclose(objective(A, B, perm), res.fun)


@pytest.mark.parametrize(
    "bad, msg",
    [
        ({"A": np.ones((2, 3))}, "`A` must be square"),
        ({"B": np.ones((2, 3))}, "`B` must be square"),
        ({"B": np.ones((3, 3))}, "`A` and `B` matrices must be of equal size"),
        ({"options": {"partial_match": [[0, 1, 2]]}}, "`partial_match` must have two columns"),
        (
            {"options": {"partial_match": [[0, -1]]}},
            "`partial_match` must contain only nonnegative indices",
        ),
        (
            {"options": {"partial_match": [[0, 2]]}},
            "`partial_match` entries must be less than number of nodes",
        ),
        (
            {"options": {"partial_match": [[0, 1], [0, 0]]}},
            "`partial_match` column entries must be unique",
        ),
        ({"options": {"P0": "bad"}}, "Invalid 'P0' parameter string"),
        ({"options": {"maxiter": 0}}, "'maxiter' must be a positive integer"),
        ({"options": {"tol": 0}}, "'tol' must be a positive float"),
        ({"options": {"P0": np.ones((3, 3))}}, "`P0` matrix must have shape m' x m', where m'=n-m"),
        ({"options": {"P0": np.ones((2, 2))}}, "`P0` matrix must be doubly stochastic"),
    ],
)
def test_faq_input_validation(bad, msg):
    args = {"A": np.ones((2, 2)), "B": np.ones((2, 2)), "options": {}}
    args.update(bad)
    with pytest.raises(ValueError, match=msg):
        quadratic_assignment(args["A"], args["B"], options=args["options"])


@pytest.mark.parametrize("method", ["faq", "aa", "bf", "bb"])
@pytest.mark.parametrize("name", ["A", "B"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_matrix(method, name, value):
    matrices = {"A": np.eye(2), "B": np.eye(2)}
    matrices[name][0, 1] = value
    with pytest.raises(ValueError, match=f"`{name}` must contain only finite"):
        quadratic_assignment(**matrices, method=method)


@pytest.mark.parametrize("dtype", [complex, object, str])
@pytest.mark.parametrize("name", ["A", "B", "P0"])
def test_unsupported_matrix_dtype(name, dtype):
    matrices = {"A": np.eye(2), "B": np.eye(2), "P0": np.eye(2)}
    matrices[name] = matrices[name].astype(dtype)
    with pytest.raises(TypeError, match=f"`{name}` must have a real numeric"):
        quadratic_assignment(matrices["A"], matrices["B"], options={"P0": matrices["P0"]})


def test_extended_precision_outside_float64_range():
    largest = np.finfo(np.longdouble).max
    if largest <= np.finfo(np.float64).max:
        pytest.skip("longdouble has no extra range on this platform")
    for value in (largest, -largest):
        with pytest.raises(ValueError, match="`A` contains values outside the float64 range"):
            quadratic_assignment([[value]], [[1]])


def test_boolean_graph_inputs():
    graph = np.array([[False, True], [True, False]])
    assert quadratic_assignment(graph, graph, options={"maximize": True}).fun == 2


def test_fully_matched_still_validates_matrices():
    with pytest.raises(ValueError, match="`B` must contain only finite"):
        quadratic_assignment([[1]], [[np.nan]], method="bf", options={"partial_match": [[0, 0]]})


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_faq_options(value):
    A = np.eye(2)
    with pytest.raises(ValueError, match="tol"):
        quadratic_assignment(A, A, options={"tol": value})
    with pytest.raises(ValueError, match="`P0` must contain only finite"):
        quadratic_assignment(A, A, options={"P0": [[1, value], [0, 1]]})


@pytest.mark.parametrize("method", ["faq", "aa", "bf", "bb"])
@pytest.mark.parametrize("value", [0.9, -0.5, np.nan, np.inf, -np.inf])
def test_invalid_fixed_index(method, value):
    with pytest.raises(ValueError, match="`partial_match` must contain finite integer"):
        quadratic_assignment(np.eye(2), np.eye(2), method, {"partial_match": [[value, 1]]})


@pytest.mark.parametrize("method", ["aa", "bb"])
@pytest.mark.parametrize("p0", [[0.9, 1], [0, np.nan], [0, 0], [1, 2], [[0, 1]], [0, 2**63]])
def test_invalid_starting_permutation(method, p0):
    with pytest.raises(ValueError, match="`P0`"):
        quadratic_assignment(np.eye(2), np.eye(2), method, {"P0": p0})


@pytest.mark.parametrize("method", ["aa", "bb"])
@pytest.mark.parametrize("dtype", [bool, complex, str, object])
def test_unsupported_index_dtype(method, dtype):
    indices = np.array([0, 1], dtype=dtype)
    for name in ("partial_match", "P0"):
        with pytest.raises(TypeError, match=f"`{name}`"):
            quadratic_assignment(np.eye(2), np.eye(2), method, {name: indices})


@pytest.mark.parametrize("method", ["aa", "bb"])
def test_fully_matched_requires_empty_permutation(method):
    options = {"partial_match": [[0, 0]], "P0": [0]}
    with pytest.raises(ValueError, match="`P0`"):
        quadratic_assignment([[1]], [[1]], method, options)
    options["P0"] = []
    assert_array_equal(quadratic_assignment([[1]], [[1]], method, options).col_ind, [0])


@pytest.mark.parametrize("method", ["aa", "bb"])
@pytest.mark.parametrize("dtype", [np.float64, np.int64, np.uint64])
def test_valid_index_inputs_are_preserved(method, dtype):
    p0 = np.array([0, 1], dtype=dtype)
    p0.flags.writeable = False
    options = {"partial_match": np.array([[2, 2]], dtype=dtype), "P0": p0}
    A = np.diag([1, 0, 0])
    res = quadratic_assignment(A, A, method, options)
    assert_array_equal(res.col_ind, [1, 0, 2])
    assert_array_equal(p0, [0, 1])


def test_unknown_method_and_option():
    A = np.eye(3)
    with pytest.raises(ValueError, match="method"):
        quadratic_assignment(A, A, method="nope")
    with pytest.raises(TypeError, match="Unknown solver options"):
        quadratic_assignment(A, A, options={"bogus": 1})


@pytest.mark.parametrize("method", ["faq", "aa", "bf", "bb"])
@pytest.mark.parametrize(
    "dtype, a, b, n",
    [
        (np.int8, 100, 2, 1),  # Product exceeds int8.
        (np.uint8, 200, 2, 1),
        (np.int64, 2**32, 2**32, 1),  # Product exceeds int64.
        (np.int64, -(2**62), 1, 2),  # Only the sum exceeds int64.
    ],
)
def test_integer_objective_overflow(method, dtype, a, b, n):
    A = np.full((n, n), a, dtype=dtype)
    B = np.full((n, n), b, dtype=dtype)
    res = quadratic_assignment(A, B, method=method)
    assert isinstance(res.fun, (int, np.integer))
    assert int(res.fun) == n * n * a * b


@pytest.mark.parametrize("method", ["bf", "bb"])
@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("base", [2**53, -(2**63), 2**64 - 2])
def test_exact_integer_unit_gap(method, maximize, base):
    A = np.diag([1, 0])
    dtype = np.uint64 if base > 2**63 - 1 else np.int64
    values = [base, base + 1] if maximize else [base + 1, base]
    B = np.diag(np.array(values, dtype=dtype))
    options = {"maximize": maximize}
    if method == "bb":
        options["P0"] = [0, 1]
    res = quadratic_assignment(A, B, method=method, options=options)
    assert_array_equal(res.col_ind, [1, 0])
    assert int(res.fun) == base + int(maximize)


@pytest.mark.parametrize("method", ["bf", "bb"])
@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("swap_inputs", [False, True])
def test_python_integer_unit_gap(method, maximize, swap_inputs):
    base = 2**63
    a, b = (base, base + 1) if maximize else (base + 1, base)
    A = [[1, 0], [0, 0]]
    B = [[a, 0], [0, b]]
    if swap_inputs:
        A, B = B, A
    options = {"maximize": maximize}
    if method == "bb":
        options["P0"] = [0, 1]
    res = quadratic_assignment(A, B, method, options)
    assert_array_equal(res.col_ind, [1, 0])
    assert int(res.fun) == b


@pytest.mark.parametrize("method", ["faq", "aa", "bf", "bb"])
def test_integer_sequence_score(method):
    B = ((2**64 - 1, 0), (0, 2**63))
    result = quadratic_assignment([[1, 0], [0, 1]], B, method)
    assert isinstance(result.fun, (int, np.integer))
    assert int(result.fun) == 2**64 - 1 + 2**63


@pytest.mark.parametrize("low, high", [(-1, 2**63), (0, 2**64), (-(2**63) - 1, 0)])
def test_integer_sequence_out_of_range(low, high):
    with pytest.raises(OverflowError, match="`B`"):
        quadratic_assignment([[1, 0], [0, 1]], [[low, 0], [0, high]])


def test_mixed_float_sequence():
    result = quadratic_assignment([[1, 0], [0, 1]], [[1, 0], [0, 0.5]])
    assert result.fun == 1.5


@pytest.mark.parametrize("method", ["bf", "bb"])
def test_exact_integer_seed_interactions(method):
    A = np.zeros((3, 3), dtype=np.int64)
    A[0, 1] = 2**60
    B = np.full((3, 3), 2**60, dtype=np.int64)
    B[0, 1] += 1
    options = {"partial_match": [[0, 0]]}
    res = quadratic_assignment(A, B, method=method, options=options)
    assert_array_equal(res.col_ind, [0, 2, 1])
    assert res.fun == 2**120


@pytest.mark.parametrize("method", ["bf", "bb"])
def test_exact_integer_range_exceeded(method):
    A = np.diag([0, 1, 2**60])
    with pytest.raises(OverflowError, match="exact integer"):
        quadratic_assignment(A, A, method=method)


@pytest.mark.parametrize("method", ["faq", "aa", "bf", "bb"])
@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("a, b", [(1e200, 1e200), (1e154, 1e154)])
def test_float64_overflow(method, maximize, a, b):
    # The product or just the sum overflows, even though all entries are finite.
    with np.errstate(all="raise"), pytest.raises(OverflowError, match="objective"):
        quadratic_assignment(np.full((2, 2), a), np.full((2, 2), b), method, {"maximize": maximize})


@pytest.mark.parametrize("method", ["faq", "aa", "bf", "bb"])
def test_large_finite_score(method):
    # A row sum can overflow before multiplication by the small entries of B.
    A = np.full((2, 2), 1e308)
    B = np.full((2, 2), 1e-300)
    with np.errstate(all="raise"):
        result = quadratic_assignment(A, B, method)
    assert_array_equal(np.sort(result.col_ind), [0, 1])
    assert_allclose(result.fun, 4e8)


@pytest.mark.parametrize("method", ["bf", "bb"])
def test_scaling_preserves_small_products(method):
    A = np.diag([1e308, 1e-100, 0.0])
    B = np.diag([0.0, 2e-200, 1e-200])
    for left, right in [(A, B), (B, A)]:
        result = quadratic_assignment(left, right, method)
        assert_array_equal(result.col_ind, [0, 2, 1])
        assert result.fun == 1e-100 * 1e-200


def test_unsafe_rescaling():
    A = np.diag([1e308, 1e-300])
    with pytest.raises(OverflowError, match="rescale"):
        quadratic_assignment(A, np.eye(2))


def test_fully_matched_float_overflow():
    with np.errstate(all="ignore"), pytest.raises(OverflowError, match="objective"):
        quadratic_assignment([[1e200]], [[1e200]], options={"partial_match": [[0, 0]]})


def test_float32_objective_overflow():
    A = np.array([[2.0**70]], dtype=np.float32)
    with np.errstate(over="raise"):
        res = quadratic_assignment(A, A)
    assert res.fun == 2.0**140


@pytest.mark.parametrize("method", ["faq", "aa", "bf", "bb"])
def test_trivial_sizes(method):
    for n in (0, 1):
        A = np.ones((n, n))
        res = quadratic_assignment(A, A, method=method)
        assert_array_equal(res.col_ind, np.arange(n))
    res = quadratic_assignment(
        np.ones((3, 3)),
        np.ones((3, 3)),
        method=method,
        options={"partial_match": [[0, 0], [1, 1], [2, 2]]},
    )
    assert_array_equal(res.col_ind, [0, 1, 2])


# ------------------------------------------------------------------------------------------
# Alternating algorithm
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("linear", [False, True])
def test_local_search_batches(symmetric, linear):
    # Gains recomputed after every swap (batch=1) and gains updated over many swaps must lead to
    # the same swaps. Integer costs make both exact.
    from assignite._qap import _local_search, _objective

    rng = np.random.default_rng(3)
    n = 40
    A, B, L = rng.integers(0, 50, (3, n, n)).astype(float)
    if symmetric:
        A, B = A + A.T, B + B.T
    L = 100 * L if linear else None
    start = rng.permutation(n)
    results = []
    for batch in [1, 7, 1000]:
        perm = start.copy()
        _local_search(A, B, L, perm, batch=batch)
        results.append(perm)
        assert _objective(A, B, L, perm) < _objective(A, B, L, start)
    assert_array_equal(results[1], results[0])
    assert_array_equal(results[2], results[0])


@pytest.mark.parametrize("n", [4, 10, 40])
@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("symmetric", [False, True])
def test_alternating_is_two_opt_optimal(n, maximize, symmetric):
    A, B = random_problem(n, seed=n + 100, symmetric=symmetric)
    res = quadratic_assignment(A, B, method="aa", options={"maximize": maximize})
    assert_array_equal(np.sort(res.col_ind), np.arange(n))
    assert_allclose(res.fun, objective(A, B, res.col_ind))
    sign = -1 if maximize else 1
    for r, s in itertools.combinations(range(n), 2):
        swapped = res.col_ind.copy()
        swapped[[r, s]] = swapped[[s, r]]
        assert sign * objective(A, B, swapped) >= sign * res.fun - 1e-9


def test_alternating_partial_match_and_randomized_start():
    A, B = random_problem(25, seed=4)
    seeds = np.array([[1, 2], [10, 0]])
    res = quadratic_assignment(
        A, B, method="aa", options={"partial_match": seeds, "P0": "randomized", "rng": 3}
    )
    assert_array_equal(res.col_ind[seeds[:, 0]], seeds[:, 1])
    assert_array_equal(np.sort(res.col_ind), np.arange(25))


def test_alternating_small_instances_near_optimal():
    gaps = []
    for seed in range(20):
        A, B = random_problem(7, seed=seed)
        best = exhaustive(A, B)
        res = quadratic_assignment(A, B, method="aa")
        gaps.append((res.fun - best) / best)
    assert min(gaps) >= -1e-12
    assert np.mean(gaps) < 0.02


# ------------------------------------------------------------------------------------------
# Branch and bound
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", range(1, 10))
@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("integer", [False, True])
def test_branch_and_bound_is_exact(n, maximize, integer):
    A, B = random_problem(n, seed=n + 50, integer=integer)
    res = quadratic_assignment(A, B, method="bb", options={"maximize": maximize})
    expected = quadratic_assignment(A, B, method="bf", options={"maximize": maximize})
    assert_array_equal(np.sort(res.col_ind), np.arange(n))
    score = objective(A, B, res.col_ind)
    if integer:
        assert res.fun == score == expected.fun
    else:
        assert_allclose([res.fun, score], expected.fun, rtol=1e-12)


@pytest.mark.parametrize("high, low", [(100_000_000_001, 100_000_000_000), (1e-12, 0.0)])
@pytest.mark.parametrize("maximize", [False, True])
def test_branch_and_bound_keeps_small_improvements(high, low, maximize):
    A = np.diag([1, 0])
    B = np.diag([low, high] if maximize else [high, low])
    options = {"P0": [0, 1], "maximize": maximize}
    res = quadratic_assignment(A, B, method="bb", options=options)
    assert res.fun == (high if maximize else low)
    assert_array_equal(res.col_ind, [1, 0])


def test_branch_and_bound_keeps_small_improvements_in_children():
    # Six positions remain after the two-position prefix, so child bounds are used.
    # Oppositely sorted diagonals minimize the sum. The starting swap costs one extra.
    A = np.diag(np.arange(8, 0, -1))
    B = np.diag(10_000_000_000 + np.arange(8))
    options = {"P0": [0, 1, 2, 3, 4, 5, 7, 6], "workers": 1}
    res = quadratic_assignment(A, B, method="bb", options=options)
    assert_array_equal(res.col_ind, np.arange(8))


def test_branch_and_bound_without_tabulated_tails():
    # Above 24 nodes the scores of the last four positions are not tabulated. Opposite diagonals
    # make the bound tight, so the search gets down to them quickly.
    n = 26
    A, B = np.diag(np.arange(n, 0, -1)), np.diag(np.arange(n))
    start = np.arange(n)
    start[-4:] = start[-4:][::-1]
    res = quadratic_assignment(A, B, method="bb", options={"P0": start, "workers": 1})
    assert_array_equal(res.col_ind, np.arange(n))


@pytest.mark.parametrize("seed", range(5))
def test_branch_and_bound_from_bad_start(seed):
    # A poor initial solution must not stop the search from finding the optimum.
    A, B = random_problem(9, seed=seed, symmetric=True)
    res = quadratic_assignment(A, B, method="bb", options={"P0": np.arange(9)[::-1]})
    assert_allclose(res.fun, quadratic_assignment(A, B, method="bf").fun)


@pytest.mark.parametrize("maximize", [False, True])
def test_branch_and_bound_partial_match(maximize):
    A, B = random_problem(10, seed=8)
    seeds = np.array([[2, 6], [4, 0]])
    res = quadratic_assignment(
        A, B, method="bb", options={"maximize": maximize, "partial_match": seeds}
    )
    assert_array_equal(res.col_ind[seeds[:, 0]], seeds[:, 1])
    assert_allclose(res.fun, exhaustive(A, B, maximize, seeds))


def symmetric_matrix(kind, n):
    x, y = np.divmod(np.arange(n), 3 if n % 3 == 0 else 2)
    index = np.arange(n)
    return {
        "grid": abs(x[:, None] - x) + abs(y[:, None] - y),
        "cycle": np.isin((index[:, None] - index) % n, [1, n - 1]).astype(int),
        "directed cycle": ((index[:, None] - index) % n == 1).astype(int),
        "complete": 3 * (1 - np.eye(n, dtype=int)),
    }[kind]


@pytest.mark.parametrize("kind", ["grid", "cycle", "directed cycle", "complete"])
@pytest.mark.parametrize("both", [False, True])
@pytest.mark.parametrize("fixed", [0, 1])
@pytest.mark.parametrize("maximize", [False, True])
def test_branch_and_bound_with_symmetry(kind, both, fixed, maximize):
    # Skipping equivalent branches must not lose the optimum, whichever matrix is symmetric and
    # also when a fixed pair breaks some of the symmetry.
    rng = np.random.default_rng(5)
    n = 8 + fixed
    A = symmetric_matrix(kind, n)
    B = symmetric_matrix("grid", n) if both else rng.integers(0, 10, (n, n))
    options = {"maximize": maximize}
    if fixed:
        options["partial_match"] = [[2, 5]]
    for first, second in [(A, B), (B, A)]:
        expected = quadratic_assignment(first, second, method="bf", options=options)
        res = quadratic_assignment(first, second, method="bb", options=options)
        assert res.fun == expected.fun
        assert objective(first, second, res.col_ind) == res.fun


def test_value_symmetries():
    from assignite import _qap_cpp

    grid = symmetric_matrix("grid", 6).astype(float)  # 2 x 3: two reflections and a rotation
    symmetries = _qap_cpp.value_symmetries(grid, None)
    assert len(symmetries) == 3
    for relabeling in symmetries:
        assert_array_equal(grid[np.ix_(relabeling, relabeling)], grid)
    # Linear costs that differ between all values rule out every symmetry.
    linear = np.tile(np.arange(6.0), (6, 1))
    assert len(_qap_cpp.value_symmetries(grid, linear)) == 0


def test_branch_and_bound_beyond_brute_force():
    # n = 13 has 6 billion permutations; branch and bound must still finish quickly and match
    # the best of many heuristic restarts or beat it.
    A, B = random_problem(13, seed=21, symmetric=True)
    res = quadratic_assignment(A, B, method="bb")
    heuristic = min(
        quadratic_assignment(A, B, method="faq", options={"P0": "randomized", "rng": k}).fun
        for k in range(30)
    )
    assert res.fun <= heuristic + 1e-9
    assert_allclose(res.fun, objective(A, B, res.col_ind))


@pytest.mark.parametrize("method", ["faq", "aa", "bf", "bb"])
@pytest.mark.parametrize("maximize", [False, True])
def test_read_only_unseeded_inputs(method, maximize):
    rng = np.random.default_rng(42)
    A, B = rng.random((2, 6, 6))
    options = {"maximize": maximize}
    expected = quadratic_assignment(A, B, method, options)
    A.flags.writeable = False
    B = np.asfortranarray(B)
    B.flags.writeable = False
    result = quadratic_assignment(A, B, method, options)
    assert_array_equal(result.col_ind, expected.col_ind)
    assert result.fun == expected.fun


@pytest.mark.parametrize("symmetric", ["A", "B", "both"])
@pytest.mark.parametrize("maximize", [False, True])
def test_rank_one_barycenter(symmetric, maximize):
    from assignite._qap import _barycenter

    rng = np.random.default_rng(42)
    n = 67
    A, B = rng.integers(-10, 11, size=(2, n, n)).astype(float)
    if symmetric != "B":
        A += A.T
    if symmetric != "A":
        B += B.T
    if maximize:
        B = -B
    prices = np.zeros(n)
    gradient, cols = _barycenter(A, B, None, prices=prices)
    expected = (np.outer(A.sum(1), B.sum(1)) + np.outer(A.sum(0), B.sum(0))) / n
    assert_allclose(gradient, expected)
    assert_array_equal(np.sort(cols), np.arange(n))
    reduced = gradient - prices
    assert_allclose(reduced[np.arange(n), cols], reduced.min(axis=1), atol=1e-12)
    assert_array_equal(_barycenter(A, B, None)[1], cols)
