"""Linear sum assignment problem: Jonker-Volgenant solvers for dense and sparse matrices."""

import numpy as np

from . import _lap_cpp

__all__ = ["linear_sum_assignment", "min_weight_full_bipartite_matching"]


def linear_sum_assignment(cost_matrix, maximize=False):
    """Solve the linear sum assignment problem.

    Parameters
    ----------
    cost_matrix : array_like
        The cost matrix of the bipartite graph.
    maximize : bool, optional
        Calculates a maximum weight matching if true. Default is False.

    Returns
    -------
    row_ind, col_ind : ndarray
        An array of row indices and one of corresponding column indices giving
        the optimal assignment. The cost of the assignment can be computed
        as ``cost_matrix[row_ind, col_ind].sum()``. The row indices will be
        sorted; in the case of a square cost matrix they will be equal to
        ``numpy.arange(cost_matrix.shape[0])``.

    Raises
    ------
    ValueError
        If the matrix is not 2-D, contains NaN, or has no feasible matching
        covering the smaller side. For minimization, +inf forbids a pair
        and -inf is invalid. For maximization, -inf forbids a pair and
        +inf is invalid.
    TypeError
        If `cost_matrix` cannot be safely cast to float64.

    Notes
    -----
    The linear sum assignment problem [1]_ is also known as minimum weight
    matching in bipartite graphs. A problem instance is described by a matrix
    C, where each C[i,j] is the cost of matching vertex i of the first partite
    set (a 'worker') and vertex j of the second set (a 'job'). The goal is to
    find a complete assignment of workers to jobs of minimal cost.

    Formally, let X be a boolean matrix where :math:`X[i,j] = 1` iff row i is
    assigned to column j. Then the optimal assignment has cost

    .. math::
        \\min \\sum_i \\sum_j C_{i,j} X_{i,j}

    where, in the case where the matrix X is square, each row is assigned to
    exactly one column, and each column to exactly one row.

    This function can also solve a generalization of the classic assignment
    problem where the cost matrix is rectangular. If it has more rows than
    columns, then not every row needs to be assigned to a column, and vice
    versa.

    The solver follows the Jonker-Volgenant algorithm [2]_: column reduction
    (square matrices only) and augmenting row reduction assign most rows
    cheaply, and the remaining rows are assigned along shortest augmenting
    paths, as in [3]_. The search is vectorized with SIMD. For each row it
    keeps a shortlist of the cheapest columns and a lower bound on the others,
    and reads the full row only when the bound does not rule them out.

    The solver uses single precision for ``float32`` input and converts
    other supported inputs to ``float64``. Rounding during the search can
    change the selected assignment, especially for costs of very different
    magnitudes. Cast to ``float64`` before solving to reduce this risk.
    When several assignments tie, their indices may differ from SciPy's.

    References
    ----------
    .. [1] https://en.wikipedia.org/wiki/Assignment_problem
    .. [2] R Jonker and A Volgenant. A shortest augmenting path algorithm for
           dense and sparse linear assignment problems. *Computing*,
           38(4):325-340, 1987, :doi:`10.1007/BF02278710`
    .. [3] DF Crouse. On implementing 2D rectangular assignment algorithms.
           *IEEE Transactions on Aerospace and Electronic Systems*,
           52(4):1679-1696, August 2016, :doi:`10.1109/TAES.2016.140952`

    Examples
    --------
    >>> import numpy as np
    >>> from assignite import linear_sum_assignment
    >>> cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
    >>> row_ind, col_ind = linear_sum_assignment(cost)
    >>> col_ind
    array([1, 0, 2])
    >>> cost[row_ind, col_ind].sum()
    np.int64(5)
    """
    return _lap_cpp.linear_sum_assignment(cost_matrix, maximize)


def min_weight_full_bipartite_matching(biadjacency, maximize=False):
    """Solve the linear sum assignment problem for a sparse matrix.

    Only the stored entries are allowed pairs. Use this function when most
    pairs are forbidden, and `linear_sum_assignment` otherwise.

    Parameters
    ----------
    biadjacency : sparse array or matrix
        A 2-D SciPy sparse array or matrix with the cost of each allowed pair.
        CSR is the fastest format, or CSC if there are more rows than columns.
    maximize : bool, optional
        Calculates a maximum weight matching if true. Default is False.

    Returns
    -------
    row_ind, col_ind : ndarray
        An array of row indices and one of corresponding column indices giving
        the optimal matching. The total cost can be computed as
        ``biadjacency[row_ind, col_ind].sum()``. The row indices will be
        sorted; in the case of a square matrix they will be equal to
        ``numpy.arange(biadjacency.shape[0])``.

    Raises
    ------
    ValueError
        If the matrix is not 2-D, contains NaN, or has no matching that covers
        the smaller side. For minimization, +inf forbids a pair and -inf is
        invalid. For maximization, -inf forbids a pair and +inf is invalid.
    TypeError
        If `biadjacency` is not sparse or cannot be safely cast to float64.

    See Also
    --------
    linear_sum_assignment : The same problem for a dense matrix.

    Notes
    -----
    The function accepts the same arguments as
    :func:`scipy.sparse.csgraph.min_weight_full_bipartite_matching`. A stored
    zero is a pair with cost 0, while SciPy removes it with a warning. When
    several matchings tie, their indices may differ from SciPy's.

    The solver follows the Jonker-Volgenant algorithm [1]_. For square
    matrices, bidding rounds as in the auction algorithm [2]_ improve the
    prices before the remaining rows are assigned along shortest augmenting
    paths.

    References
    ----------
    .. [1] R Jonker and A Volgenant. A shortest augmenting path algorithm for
           dense and sparse linear assignment problems. *Computing*,
           38(4):325-340, 1987, :doi:`10.1007/BF02278710`
    .. [2] DP Bertsekas. The auction algorithm: a distributed relaxation method
           for the assignment problem. *Annals of Operations Research*,
           14(1):105-123, 1988, :doi:`10.1007/BF02186476`

    Examples
    --------
    >>> from scipy.sparse import coo_array
    >>> from assignite import min_weight_full_bipartite_matching
    >>> rows, cols, costs = [0, 0, 1, 1, 2], [0, 1, 0, 2, 1], [4, 1, 2, 5, 3]
    >>> graph = coo_array((costs, (rows, cols)), shape=(3, 3)).tocsr()
    >>> row_ind, col_ind = min_weight_full_bipartite_matching(graph)
    >>> col_ind
    array([0, 2, 1])
    >>> graph[row_ind, col_ind].sum()
    np.int64(12)
    """
    if not hasattr(biadjacency, "tocsr"):
        raise TypeError("expected a sparse array or matrix")
    if len(biadjacency.shape) != 2:
        raise ValueError(f"expected a matrix (2-D array), got a {len(biadjacency.shape)} array")

    # The solver assigns every row, so a tall matrix is solved as its transpose.
    num_rows, num_cols = biadjacency.shape
    tall = num_rows > num_cols
    matrix = biadjacency.tocsc() if tall else biadjacency.tocsr()
    costs = matrix.data.astype(np.float64, casting="safe", copy=False)
    if maximize:
        costs = -costs
    partners = _lap_cpp.solve_sparse(
        matrix.indptr, matrix.indices, costs, min(num_rows, num_cols), max(num_rows, num_cols)
    )
    if tall:
        order = np.argsort(partners)
        return partners[order], order
    return np.arange(num_rows), partners
