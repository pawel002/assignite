"""Tests for the sparse assignment solver, compared with the dense one."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from assignite import linear_sum_assignment, min_weight_full_bipartite_matching

sparse = pytest.importorskip("scipy.sparse")


def random_graph(shape, degree, kind, rng, feasible=True):
    """About `degree` entries per row, and a full matching if `feasible`."""
    allowed = rng.random(shape) < degree / shape[1]
    if feasible:
        n = min(shape)
        allowed[rng.permutation(shape[0])[:n], rng.permutation(shape[1])[:n]] = True
    rows, cols = np.nonzero(allowed)
    if kind == "uniform":
        costs = rng.uniform(-1, 1, len(rows))
    elif kind == "integer":
        costs = rng.integers(0, 20, len(rows)).astype(float)
    elif kind == "constant":
        costs = np.ones(len(rows))
    else:
        points = rng.random((2, max(shape), 2))
        costs = np.linalg.norm(points[0][rows] - points[1][cols], axis=1)
    return sparse.csr_array((costs, (rows, cols)), shape=shape)


def to_dense(graph, forbidden=np.inf):
    graph = graph.tocoo()
    dense = np.full(graph.shape, forbidden)
    dense[graph.row, graph.col] = graph.data
    return dense


def assert_optimal(graph, maximize=False):
    dense = to_dense(graph, -np.inf if maximize else np.inf)
    row_ind, col_ind = min_weight_full_bipartite_matching(graph, maximize)
    assert len(row_ind) == len(col_ind) == min(graph.shape)
    assert np.all(np.diff(row_ind) > 0)
    assert len(np.unique(col_ind)) == len(col_ind)
    expected = dense[linear_sum_assignment(dense, maximize)].sum()
    assert_allclose(dense[row_ind, col_ind].sum(), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kind", ["uniform", "integer", "constant", "distance"])
@pytest.mark.parametrize("maximize", [False, True])
def test_small_graphs(kind, maximize):
    rng = np.random.default_rng(1)
    for rows in range(1, 12):
        for cols in range(1, 12):
            assert_optimal(random_graph((rows, cols), 3, kind, rng), maximize)


# Degrees on both sides of the shortlists, and enough free rows for the bidding rounds.
@pytest.mark.parametrize("kind", ["uniform", "integer", "constant", "distance"])
@pytest.mark.parametrize("degree", [4, 12, 40, 200])
@pytest.mark.parametrize("shape", [(400, 400), (300, 500), (500, 300)])
def test_large_graphs(shape, degree, kind):
    assert_optimal(random_graph(shape, degree, kind, np.random.default_rng(degree)))


def test_feasibility_matches_dense_solver():
    rng = np.random.default_rng(2)
    infeasible = 0
    for _ in range(300):
        graph = random_graph(rng.integers(1, 30, 2), 2.5, "uniform", rng, feasible=False)
        try:
            linear_sum_assignment(to_dense(graph))
        except ValueError:
            infeasible += 1
            with pytest.raises(ValueError, match="no full matching"):
                min_weight_full_bipartite_matching(graph)
        else:
            assert_optimal(graph)
    assert 50 < infeasible < 250


@pytest.mark.parametrize("shape", [(3, 5), (5, 3), (4, 4)])
@pytest.mark.parametrize("form", ["csr", "csc", "coo", "lil"])
@pytest.mark.parametrize("container", ["array", "matrix"])
def test_formats(shape, form, container):
    graph = random_graph(shape, 3, "uniform", np.random.default_rng(3))
    converted = getattr(sparse, f"{form}_{container}")(graph)
    expected = min_weight_full_bipartite_matching(graph)
    assert_array_equal(min_weight_full_bipartite_matching(converted), expected)


@pytest.mark.parametrize("dtype", [bool, np.int8, np.int64, np.float32])
def test_dtypes(dtype):
    graph = sparse.csr_array(np.array([[3, 1, 0], [0, 2, 1], [1, 0, 4]]).astype(dtype))
    row_ind, col_ind = min_weight_full_bipartite_matching(graph)
    assert row_ind.dtype == col_ind.dtype == np.int64
    assert_optimal(graph.astype(float))


@pytest.mark.parametrize("form", ["csr", "csc"])
def test_int64_indices(form):
    graph = random_graph((50, 60), 5, "uniform", np.random.default_rng(4)).asformat(form)
    expected = min_weight_full_bipartite_matching(graph)
    graph.indices, graph.indptr = graph.indices.astype(np.int64), graph.indptr.astype(np.int64)
    assert_array_equal(min_weight_full_bipartite_matching(graph), expected)


def test_input_is_not_modified():
    graph = random_graph((60, 60), 20, "uniform", np.random.default_rng(5))
    before = graph.copy()
    min_weight_full_bipartite_matching(graph, maximize=True)
    assert_array_equal(graph.data, before.data)
    assert_array_equal(graph.indices, before.indices)


@pytest.mark.parametrize("shape", [(0, 0), (0, 4), (4, 0)])
def test_empty(shape):
    row_ind, col_ind = min_weight_full_bipartite_matching(sparse.csr_array(shape))
    assert len(row_ind) == len(col_ind) == 0


def test_stored_zeros_are_allowed_pairs():
    graph = sparse.csr_array(([0.0, 5, 5, 0], [0, 1, 0, 1], [0, 2, 4]), shape=(2, 2))
    assert_array_equal(min_weight_full_bipartite_matching(graph)[1], [0, 1])


@pytest.mark.parametrize("finite", [1, 5, 9])
def test_infinite_entries_are_forbidden(finite):
    # Long rows with fewer finite entries than a shortlist holds.
    rng = np.random.default_rng(6)
    dense = np.full((30, 30), np.inf)
    for shift in range(finite):
        dense[np.arange(30), (np.arange(30) + shift) % 30] = rng.random(30)
    rows, cols = np.indices(dense.shape)
    graph = sparse.csr_array((dense.ravel(), (rows.ravel(), cols.ravel())), shape=dense.shape)
    assert graph.nnz == 900
    assert_optimal(graph)


@pytest.mark.parametrize("value,maximize", [(np.nan, False), (-np.inf, False), (np.inf, True)])
def test_invalid_entries(value, maximize):
    graph = sparse.csr_array(np.array([[1, value], [2, 3]]))
    with pytest.raises(ValueError, match="invalid numeric entries"):
        min_weight_full_bipartite_matching(graph, maximize)


def test_invalid_input():
    with pytest.raises(TypeError, match="sparse"):
        min_weight_full_bipartite_matching(np.eye(3))
    with pytest.raises(TypeError, match="cast"):
        min_weight_full_bipartite_matching(sparse.csr_array(np.eye(3) * 1j))
    with pytest.raises(ValueError, match="2-D"):
        min_weight_full_bipartite_matching(sparse.coo_array(np.ones(3)))


@pytest.mark.parametrize("attribute,value", [("indices", -1), ("indices", 3), ("indptr", 99)])
def test_damaged_matrix_is_rejected(attribute, value):
    graph = sparse.csr_array(np.ones((3, 3)))
    getattr(graph, attribute)[1] = value
    with pytest.raises(ValueError, match="invalid"):
        min_weight_full_bipartite_matching(graph)
