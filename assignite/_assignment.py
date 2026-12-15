"""Python interface to the assignment solvers."""

import numpy as np

from . import _assignment_cpp

__all__ = ["linear_sum_assignment"]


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
        If `cost_matrix` is not 2-D, contains NaN or -inf entries, or admits
        no feasible assignment (e.g. a row or column of only +inf).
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
    paths, as in [3]_. The shortest path search is vectorized with SIMD.

    ``float32`` input is solved in single precision, which is faster; the
    result is then optimal up to ``float32`` rounding. Other inputs are
    converted to ``float64``.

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
    cost_matrix = np.asarray(cost_matrix)
    if cost_matrix.ndim != 2:
        raise ValueError(
            f"expected a matrix (2-D array), got a {cost_matrix.ndim} array"
        )
    dtype = np.float32 if cost_matrix.dtype == np.float32 else np.float64
    cost_matrix = np.ascontiguousarray(
        cost_matrix.astype(dtype, casting="safe", copy=False)
    )
    return _assignment_cpp.linear_sum_assignment(cost_matrix, bool(maximize))
