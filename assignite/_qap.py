"""Quadratic assignment problem: exact search, FAQ and the alternating algorithm."""

import math
import operator
import os

import numpy as np

from . import _lap_cpp, _qap_cpp
from ._lap import linear_sum_assignment

__all__ = ["quadratic_assignment", "OptimizeResult"]


class OptimizeResult(dict):
    """Result of `quadratic_assignment`: a dict whose keys are also attributes."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __repr__(self):
        return "\n".join(f"{key:>8}: {value!r}" for key, value in self.items())


def quadratic_assignment(A, B, method="faq", options=None):
    r"""Solve the quadratic assignment problem and the graph matching problem.

    Search for a permutation ``perm`` that minimizes (or maximizes)

    .. math::
        f(\text{perm}) = \sum_{i,j} A_{ij} B_{\text{perm}(i), \text{perm}(j)}
                       = \operatorname{trace}(A^T P B P^T),

    where :math:`P` is the permutation matrix with ``P[i, perm[i]] = 1``.
    Graph matching (maximizing edge overlap of two adjacency matrices) is
    the maximization problem.

    Parameters
    ----------
    A, B : array_like, shape (n, n)
        Square matrices of the same size with real numeric or boolean dtypes.
        Entries must be finite and within the range of ``float64``. Each
        integer-only list or tuple must fit in ``int64`` or ``uint64``.
    method : {"faq", "aa", "bf", "bb"}, optional
        ``"faq"``
            Fast Approximate QAP [1]_ (default). This heuristic can return
            a different permutation and objective from SciPy's FAQ.
        ``"aa"``
            Alternating algorithm: alternately solves the two linear
            assignment problems of the bilinear relaxation, then improves the
            result with a 2-exchange local search.
        ``"bf"``
            Brute force enumerates all permutations of the unmatched nodes.
            See Notes for the numerical limits of both exact search methods.
        ``"bb"``
            Branch and bound prunes with the Gilmore-Lawler bound and skips
            branches that are equivalent by symmetry of ``A`` or ``B``. By default,
            local search starts from the identity permutation for up to ten
            unmatched nodes and the FAQ solution for larger problems.
    options : dict, optional
        Options for all methods

        maximize : bool (default: False)
            Maximize the objective instead of minimizing it.
        partial_match : array_like of int, shape (m, 2) (default: None)
            Fixed pairs: ``A``'s node ``partial_match[k, 0]`` is matched to
            ``B``'s node ``partial_match[k, 1]``. Indices are zero-based and
            must be unique within each column. Fixed pairs and permutation
            starts accept integer arrays or finite, integer-valued floats.

        Options for ``"faq"`` and ``"aa"``

        rng : int or `numpy.random.Generator`, optional
            Source of randomness for randomized initializations.

        Options for ``"faq"``

        P0 : "barycenter", "randomized" or array of shape (m', m')
            Initial doubly stochastic matrix, where ``m' = n - m``.
        shuffle_input : bool (default: False)
            Randomly permute ``B`` first, which breaks ties at random.
        maxiter : int (default: 30)
            Maximum number of Frank-Wolfe iterations.
        tol : float (default: 0.03)
            Positive finite threshold. Stop when ``||P_i - P_{i+1}||_F / sqrt(m') < tol``.

        Options for ``"aa"``

        P0 : "barycenter", "randomized" or array of shape (m',)
            Initial permutation of ``0, ..., m' - 1`` in the sorted order of
            the unmatched nodes. ``"barycenter"``
            (default) takes the first FAQ direction from the barycenter.
        maxiter : int (default: 100)
            Maximum number of alternations.
        local_search : bool (default: True)
            Improve the result with a 2-exchange local search.

        Options for ``"bf"`` and ``"bb"``

        workers : int, optional
            Number of threads. By default, small searches use one thread
            and larger searches use up to the number of CPUs.

        Options for ``"bb"``

        P0 : array of shape (m',), optional
            Initial permutation of ``0, ..., m' - 1`` in the sorted order of
            the unmatched nodes. Replaces the default local search initialization.

    Returns
    -------
    res : OptimizeResult
        ``col_ind[i]`` gives the node in B matched to node i in A.
        ``fun`` is the score of that permutation on the original inputs.
        ``nit`` counts heuristic iterations, permutations evaluated by
        ``"bf"``, or search nodes visited by ``"bb"``, where an enumerated
        subtree counts as one node. It is zero when all nodes are fixed.

    Raises
    ------
    TypeError
        If an input dtype or solver option is unsupported.
    ValueError
        If the shapes, numerical values, fixed pairs or initial solution
        are invalid, or the method is unknown.
    OverflowError
        If an integer sequence or objective overflows, the search cannot
        safely rescale the inputs, or an integer problem exceeds the range
        of ``"bf"`` or ``"bb"``.

    Notes
    -----
    All methods search in ``float64``. Rounding and overflow can affect
    objective comparisons and pruning. For floating-point inputs, including
    mixed integer and floating-point inputs, the reported score uses at least
    double precision. For two integer or boolean inputs, it uses integer
    arithmetic with a Python integer fallback for large scores.

    For two integer or boolean inputs with at least two unmatched nodes,
    ``"bf"`` and ``"bb"``
    require ``n**2 * max(abs(A)) * max(abs(B)) <= 2**49`` (entrywise maxima).
    If necessary, they first subtract separate diagonal and off-diagonal
    offsets and divide each matrix by its common factor. These operations
    preserve the ordering of all permutations. The bound is conservative
    and uses the full matrix size, including fixed nodes. The reported
    objective always uses the original matrices.

    FAQ updates its gradient from the new permutation matrix ``Q``. When
    only ``k`` positions change, the update costs ``O(k n^2)``. The two
    gradients determine the step size. Each linear assignment subproblem
    starts from the column prices and the assignment of the previous one.
    Tie-breaking and rounding can change the sequence of iterations
    compared with SciPy.

    References
    ----------
    .. [1] JT Vogelstein et al. Fast approximate quadratic programming for
           graph matching. *PLoS ONE*, 10(4):e0121002, 2015,
           :doi:`10.1371/journal.pone.0121002`

    Examples
    --------
    >>> import numpy as np
    >>> from assignite import quadratic_assignment
    >>> A = np.array([[0, 80, 150, 170], [80, 0, 130, 100],
    ...               [150, 130, 0, 120], [170, 100, 120, 0]])
    >>> B = np.array([[0, 5, 2, 7], [0, 0, 3, 8],
    ...               [0, 0, 0, 3], [0, 0, 0, 0]])
    >>> res = quadratic_assignment(A, B, method="bf")
    >>> res.col_ind, res.fun
    (array([0, 3, 2, 1]), np.int64(3260))
    """
    options = {} if options is None else dict(options)
    solvers = {"faq": _faq, "aa": _alternating, "bf": _brute_force, "bb": _branch_and_bound}
    method = method.lower()
    if method not in solvers:
        raise ValueError(f"method {method} must be in {set(solvers)}.")
    return solvers[method](A, B, **options)


# ---------------------------------------------------------------------------------------------
# Shared setup
# ---------------------------------------------------------------------------------------------


def _validate_matrix_values(matrix, name):
    """Validate entries and return the largest absolute floating-point value."""
    if matrix.dtype.kind in "biu":
        return 0  # Integer and boolean inputs never need floating-point scaling.
    if matrix.dtype.kind != "f":
        raise TypeError(f"`{name}` must have a real numeric or boolean dtype")
    low, high = matrix.min(initial=0), matrix.max(initial=0)
    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError(f"`{name}` must contain only finite values")
    magnitude = max(-low, high)
    if magnitude > np.finfo(np.float64).max:
        raise ValueError(f"`{name}` contains values outside the float64 range")
    return float(magnitude)


def _search_matrices(A, B):
    a = _validate_matrix_values(A, "A")
    b = _validate_matrix_values(B, "B")
    if max(a, b) <= 2.0**450:
        return A, B

    # Cap each exponent at 450, leaving 124 bits above products for sums.
    # When one matrix is small, scale it up to compensate for scaling the
    # other down. This preserves tiny products that would otherwise underflow.
    shift_a = 450 - math.frexp(a)[1]
    shift_b = 450 - math.frexp(b)[1]
    if shift_a + shift_b > 0:
        if shift_a > 0:
            shift_a = -shift_b
        else:
            shift_b = -shift_a
    try:
        with np.errstate(under="raise"):
            return np.ldexp(A, shift_a, dtype=np.float64), np.ldexp(B, shift_b, dtype=np.float64)
    except FloatingPointError as exc:
        raise OverflowError("Cannot safely rescale the matrices for the QAP search") from exc


def _validated_indices(indices, name, size):
    # Check before casting: truncation or unsigned wraparound can change a match.
    if indices.dtype.kind == "f":
        if not np.isfinite(indices).all() or not np.equal(indices, np.trunc(indices)).all():
            raise ValueError(f"`{name}` must contain finite integer indices")
    elif indices.dtype.kind not in "iu":
        raise TypeError(f"`{name}` must contain integer indices")
    if indices.size and int(indices.min()) < 0:
        raise ValueError(f"`{name}` must contain only nonnegative indices")
    if indices.size and int(indices.max()) >= size:
        raise ValueError(f"`{name}` entries must be less than number of nodes ({size})")
    # Branch and bound updates its starting permutation in place.
    return indices.astype(np.int64, order="C", copy=True)


def _validate_permutation(P0, m):
    perm = np.asarray(P0)
    if perm.shape != (m,):
        raise ValueError(f"`P0` must be a permutation of length {m}")
    perm = _validated_indices(perm, "P0", m)
    if np.unique(perm).size != m:
        raise ValueError("`P0` must be a permutation of the unmatched nodes")
    return perm


def _as_matrix(values, name):
    matrix = np.atleast_2d(values)
    if matrix.dtype.kind not in "fO" or not isinstance(values, (list, tuple)):
        return matrix

    # NumPy can promote a mix of signed and unsigned integers to float64.
    # Recover the original scalars before any rounded values enter the search.
    original = np.asarray(values, dtype=object)
    if not original.size or not all(isinstance(x, (int, np.integer)) for x in original.flat):
        return matrix
    low = min(map(int, original.flat))
    high = max(map(int, original.flat))
    if -(2**63) <= low and high < 2**63:
        dtype = np.int64
    elif 0 <= low and high < 2**64:
        dtype = np.uint64
    else:
        raise OverflowError(f"`{name}` integers must fit together in int64 or uint64")
    return np.atleast_2d(original.astype(dtype))


def _common_input_validation(A, B, partial_match):
    A = _as_matrix(A, "A")
    B = _as_matrix(B, "B")
    if partial_match is None:
        partial_match = np.empty((0, 2), dtype=np.int64)
    else:
        partial_match = np.atleast_2d(partial_match)

    msg = None
    if A.shape[0] != A.shape[1]:
        msg = "`A` must be square"
    elif B.shape[0] != B.shape[1]:
        msg = "`B` must be square"
    elif A.ndim != 2 or B.ndim != 2:
        msg = "`A` and `B` must have exactly two dimensions"
    elif A.shape != B.shape:
        msg = "`A` and `B` matrices must be of equal size"
    elif partial_match.shape[0] > A.shape[0]:
        msg = "`partial_match` can have only as many seeds as there are nodes"
    elif partial_match.shape[1] != 2:
        msg = "`partial_match` must have two columns"
    elif partial_match.ndim != 2:
        msg = "`partial_match` must have exactly two dimensions"
    if msg is not None:
        raise ValueError(msg)
    if len(partial_match):
        partial_match = _validated_indices(partial_match, "partial_match", len(A))
        if any(np.unique(col).size != len(partial_match) for col in partial_match.T):
            raise ValueError("`partial_match` column entries must be unique")
    else:
        partial_match = partial_match.astype(np.int64, copy=False)
    return A, B, partial_match


def _max_abs_int(X):
    # Convert before abs() so the signed minimum cannot overflow.
    return max(abs(int(X.min())), abs(int(X.max())))


def _reduce_integer_matrix(X):
    # A simultaneous row/column permutation preserves both the diagonal and
    # the off-diagonal sums. Shifting each group changes every score equally,
    # including when some matches are fixed. Use Python integers throughout.
    X = X.astype(object)
    diagonal = np.diag_indices(len(X))
    diag = X[diagonal]
    X -= X[0, 1]
    X[diagonal] = diag - diag[0]
    factor = math.gcd(*X.flat)
    if factor > 1:
        X //= factor
    return X


def _exact_integer_inputs(A, B):
    # Every partial score and Gilmore-Lawler sum contains at most n² products.
    # Reserve four extra bits for reduced costs and price updates in the LAP.
    limit = 2**49 // A.size
    if _max_abs_int(A) * _max_abs_int(B) <= limit:
        return A, B
    A, B = _reduce_integer_matrix(A), _reduce_integer_matrix(B)
    if _max_abs_int(A) * _max_abs_int(B) > limit:
        raise OverflowError("QAP exceeds the supported range for exact integer search")
    return A, B


class _Problem:
    """The problem restricted to the unmatched nodes, as a minimization:

        minimize  sum_ij A[i,j] B[p(i),p(j)] + sum_i L[i,p(i)]

    over permutations p of the unmatched nodes. The linear term L collects the interactions
    with the fixed pairs of `partial_match`. Maximization negates B and L.
    """

    def __init__(self, A, B, partial_match, maximize, nonseed_B_order=None, *, exact=False):
        self.A_full = A
        self.B_full = B
        A, B = _search_matrices(A, B)
        self.maximize = maximize
        self.n = len(A)
        self.seeds = partial_match
        n_seeds = len(partial_match)

        nonseed_A = nonseed_B = np.arange(self.n)
        if n_seeds:
            nonseed_A = np.setdiff1d(nonseed_A, partial_match[:, 0], assume_unique=True)
            nonseed_B = np.setdiff1d(nonseed_B, partial_match[:, 1], assume_unique=True)
        if nonseed_B_order is not None:
            nonseed_B = nonseed_B[nonseed_B_order]
        self.nonseed_A, self.nonseed_B = nonseed_A, nonseed_B

        if exact and len(nonseed_A) > 1 and A.dtype.kind in "biu" and B.dtype.kind in "biu":
            A, B = _exact_integer_inputs(A, B)
        A = np.asarray(A, dtype=np.float64)
        B = np.asarray(B, dtype=np.float64)
        free_A = A[np.ix_(nonseed_A, nonseed_A)] if n_seeds else A
        free_B = B[np.ix_(nonseed_B, nonseed_B)] if n_seeds or nonseed_B_order is not None else B
        self.A = np.require(free_A, requirements="CA")
        self.B = np.require(-free_B if maximize else free_B, requirements="CA")
        if n_seeds:
            seed_A, seed_B = partial_match[:, 0], partial_match[:, 1]
            linear = (
                A[np.ix_(nonseed_A, seed_A)] @ B[np.ix_(nonseed_B, seed_B)].T
                + A[np.ix_(seed_A, nonseed_A)].T @ B[np.ix_(seed_B, nonseed_B)]
            )
            self.L = np.ascontiguousarray(-linear if maximize else linear)
        else:
            self.L = None
        self.m = len(nonseed_A)

    def result(self, perm, nit):
        """Maps a permutation of the unmatched nodes back to a full OptimizeResult."""
        col_ind = np.empty(self.n, dtype=np.int64)
        col_ind[self.seeds[:, 0]] = self.seeds[:, 1]
        col_ind[self.nonseed_A] = self.nonseed_B[perm]
        fun = _result_objective(self.A_full, self.B_full[np.ix_(col_ind, col_ind)])
        return OptimizeResult(col_ind=col_ind, fun=fun, nit=nit)


def _result_objective(A, permuted_B):
    """Score the returned permutation using the original input values."""
    if A.dtype.kind in "biu" and permuted_B.dtype.kind in "biu":
        if A.size == 0:
            return np.int64(0)
        if A.size * _max_abs_int(A) * _max_abs_int(permuted_B) > np.iinfo(np.int64).max:
            return sum(int(a) * int(b) for a, b in zip(A.flat, permuted_B.flat, strict=True))
        # The bound also covers unsigned inputs. einsum avoids a product array.
        return np.einsum("ij,ij->", A, permuted_B, dtype=np.int64, casting="unsafe")

    dtype = np.result_type(A, permuted_B, np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        score = np.sum(np.multiply(A, permuted_B, dtype=dtype))
    if not np.isfinite(score):
        raise OverflowError("QAP objective overflowed. Rescale the input matrices.")
    return score


def _check_unknown_options(unknown_options):
    if unknown_options:
        raise TypeError(f"Unknown solver options: {', '.join(map(str, unknown_options))}")


def _barycenter(A, B, L, *, prices=None):
    """Return the initial gradient and, for a rank-one gradient, its minimizer."""
    n = len(A)
    a, b = A.sum(axis=1), B.sum(axis=1)
    if L is None and n >= 64 and np.array_equal(A, A.T):
        b = b + B.sum(axis=0)
    elif L is None and n >= 64 and np.array_equal(B, B.T):
        a = a + A.sum(axis=0)
    else:
        return (np.outer(a, b) + np.outer(A.sum(axis=0), B.sum(axis=0))) / n, None

    # A symmetric factor makes the gradient a single outer product.
    # By rearrangement, opposite ranks minimize its assignment cost.
    rows = np.argsort(a, kind="stable")
    order = np.argsort(-b, kind="stable")
    cols = np.empty(n, dtype=np.int64)
    cols[rows] = order
    if prices is None:  # AA only needs the permutation.
        return None, cols

    # Make adjacent columns tie at their boundary row for the next FAQ step.
    differences = a[rows[:-1]] * np.diff(b[order]) / n
    prices[order[1:]] = np.cumsum(differences)
    return np.outer(a, b) / n, cols


class _VertexGradient:
    """Gradient term A Q B^T + A^T Q B at a permutation matrix Q, kept up to date as Q changes.

    Q is given by `cols` (Q[i, cols[i]] = 1), so A Q B^T = A @ B^T[cols]: one matrix product per
    term, and a single one when A and B are symmetric. When only k entries of `cols` change the
    update is a rank-k product costing O(k n^2) instead of O(n^3).
    """

    def __init__(self, A, B):
        self.A, self.B = A, B
        self.At, self.Bt = np.ascontiguousarray(A.T), np.ascontiguousarray(B.T)
        self.symmetric = np.array_equal(A, self.At) and np.array_equal(B, self.Bt)
        if self.symmetric:
            self.At, self.Bt = A, B
        self.cols = None
        self.value = None

    def update(self, cols):
        if self.cols is None or 2 * np.count_nonzero(cols != self.cols) > len(cols):
            value = self.A @ self.Bt[cols]
            self.value = 2 * value if self.symmetric else value + self.At @ self.B[cols]
        else:
            changed = np.flatnonzero(cols != self.cols)
            if len(changed):
                new, old = cols[changed], self.cols[changed]
                change = self.A[:, changed] @ (self.Bt[new] - self.Bt[old])
                if self.symmetric:
                    change *= 2
                else:
                    change += self.At[:, changed] @ (self.B[new] - self.B[old])
                self.value += change
        self.cols = cols.copy()
        return self.value


def _doubly_stochastic(P, tol=1e-3, max_iter=1000):
    """Sinkhorn balancing of a positive matrix (as in SciPy)."""
    c = 1 / P.sum(axis=0)
    r = 1 / (P @ c)
    P_eps = P
    for _ in range(max_iter):
        if (np.abs(P_eps.sum(axis=1) - 1) < tol).all() and (
            np.abs(P_eps.sum(axis=0) - 1) < tol
        ).all():
            break
        c = 1 / (r @ P)
        r = 1 / (P @ c)
        P_eps = r[:, None] * P * c
    return P_eps


# ---------------------------------------------------------------------------------------------
# FAQ
# ---------------------------------------------------------------------------------------------


def _faq(
    A,
    B,
    maximize=False,
    partial_match=None,
    rng=None,
    P0="barycenter",
    shuffle_input=False,
    maxiter=30,
    tol=0.03,
    **unknown_options,
):
    _check_unknown_options(unknown_options)
    maxiter = operator.index(maxiter)
    A, B, partial_match = _common_input_validation(A, B, partial_match)

    msg = None
    if isinstance(P0, str) and P0 not in {"barycenter", "randomized"}:
        msg = "Invalid 'P0' parameter string"
    elif maxiter <= 0:
        msg = "'maxiter' must be a positive integer"
    elif not math.isfinite(tol) or tol <= 0:
        msg = "'tol' must be a positive float"
    if msg is not None:
        raise ValueError(msg)

    rng = np.random.default_rng(rng)
    m = len(A) - len(partial_match)

    if not isinstance(P0, str):
        P0 = np.atleast_2d(P0)
        if P0.shape != (m, m):
            raise ValueError("`P0` matrix must have shape m' x m', where m'=n-m")
        _validate_matrix_values(P0, "P0")
        if (
            (P0 < 0).any()
            or not np.allclose(P0.sum(axis=0), 1)
            or not np.allclose(P0.sum(axis=1), 1)
        ):
            raise ValueError("`P0` matrix must be doubly stochastic")

    order = rng.permutation(m) if shuffle_input else None
    problem = _Problem(A, B, partial_match, maximize, order)
    if m == 0:
        return problem.result(np.empty(0, dtype=np.int64), 0)

    # Internally FAQ always minimizes; maximization is folded into B and L.
    A, B, L = problem.A, problem.B, problem.L
    vertex_gradient = _VertexGradient(A, B)

    first = None
    prices, cols = np.zeros(m), np.arange(m)
    if isinstance(P0, str) and P0 == "barycenter":
        P = np.full((m, m), 1.0 / m)
        gradient, first = _barycenter(A, B, L, prices=prices)
    else:
        if isinstance(P0, str):  # "randomized"
            P = (np.full((m, m), 1.0 / m) + _doubly_stochastic(rng.uniform(size=(m, m)))) / 2
        else:
            P = np.array(P0, dtype=np.float64)
        gradient = A @ P @ B.T + A.T @ P @ B
    if L is not None:
        gradient += L
    P = np.ascontiguousarray(P)
    gradient = np.ascontiguousarray(gradient)

    for n_iter in range(1, maxiter + 1):
        if n_iter == 1 and first is not None:
            cols = first
        else:
            cols = _lap_cpp.linear_sum_assignment_warm(gradient, False, prices, cols)
        gradient_at_q = vertex_gradient.update(cols)
        if L is not None:
            gradient_at_q = gradient_at_q + L
        alpha, step_norm = _qap_cpp.faq_step(P, gradient, gradient_at_q, cols, False)
        if step_norm / np.sqrt(m) < tol:
            break

    if alpha == 0:
        perm = cols
    else:
        _, perm = linear_sum_assignment(P, maximize=True)
    return problem.result(perm, n_iter)


# ---------------------------------------------------------------------------------------------
# Alternating algorithm
# ---------------------------------------------------------------------------------------------


def _alternating(
    A,
    B,
    maximize=False,
    partial_match=None,
    rng=None,
    P0="barycenter",
    maxiter=100,
    local_search=True,
    **unknown_options,
):
    _check_unknown_options(unknown_options)
    maxiter = operator.index(maxiter)
    A, B, partial_match = _common_input_validation(A, B, partial_match)
    if maxiter <= 0:
        raise ValueError("'maxiter' must be a positive integer")
    if isinstance(P0, str) and P0 not in {"barycenter", "randomized"}:
        raise ValueError("Invalid 'P0' parameter string")

    if not isinstance(P0, str):
        perm = _validate_permutation(P0, len(A) - len(partial_match))
    problem = _Problem(A, B, partial_match, maximize)
    m = problem.m
    if m == 0:
        return problem.result(np.empty(0, dtype=np.int64), 0)
    A, B, L = problem.A, problem.B, problem.L
    half_L = None if L is None else 0.5 * L
    indices = np.arange(m)

    if isinstance(P0, str) and P0 == "randomized":
        perm = np.random.default_rng(rng).permutation(m)
    elif isinstance(P0, str):
        # The first Frank-Wolfe vertex from the barycenter.
        gradient, perm = _barycenter(A, B, L)
        if perm is None:
            if L is not None:
                gradient += L
            _, perm = linear_sum_assignment(gradient)

    # Bilinear relaxation: minimize over two permutations s, t
    #     g(s, t) = sum_ij A[i,j] B[s(i), t(j)] + (L[i, s(i)] + L[i, t(i)]) / 2,
    # which equals f when s == t. Fixing one permutation leaves a linear assignment problem.
    #     cost of s given t:  A @ B^T[t] + L/2       (row i, value u)
    #     cost of t given s:  A^T @ B[s] + L/2       (row j, value v)
    # Both cost matrices change by a rank-k product when k entries of the fixed permutation
    # change, so they are updated incrementally, and each LAP sequence is warm-started.
    Bt, At = np.ascontiguousarray(B.T), np.ascontiguousarray(A.T)
    rows_side = _IncrementalProduct(A, Bt)  # A @ Bt[t]
    cols_side = _IncrementalProduct(At, B)  # At @ B[s]
    prices_s, prices_t = np.zeros(m), np.zeros(m)

    s = t = perm
    best = np.inf
    for n_iter in range(1, maxiter + 1):  # noqa: B007 (n_iter is reported after the loop)
        cost_s = rows_side.update(t)
        if half_L is not None:
            cost_s = cost_s + half_L
        s = _lap_cpp.linear_sum_assignment_warm(cost_s, False, prices_s, s)
        cost_t = cols_side.update(s)
        if half_L is not None:
            cost_t = cost_t + half_L
        t = _lap_cpp.linear_sum_assignment_warm(cost_t, False, prices_t, t)
        value = cost_t[indices, t].sum()
        if half_L is not None:
            value += 0.5 * L[indices, s].sum()
        if value >= best:
            break
        best = value

    candidates = [s, t]
    values = [_objective(A, B, L, c) for c in candidates]
    perm = np.ascontiguousarray(candidates[int(np.argmin(values))], dtype=np.int64)
    if local_search:
        _local_search(A, B, L, perm)
    return problem.result(perm, n_iter)


def _local_search(A, B, L, perm, batch=64):
    """Improve `perm` in place until no swap of two entries lowers the objective.

    The gradient at `perm` gives the gain of every swap. The solver keeps it up to date for a
    batch of swaps; recomputing it with matrix products after that is cheaper than going on.
    """
    vertex_gradient = _VertexGradient(A, B)
    tolerance = 1e-12 * (1 + abs(_objective(A, B, L, perm)))  # rounding noise
    for _ in range(len(perm) ** 2):  # a safeguard; every batch but the last is full
        gradient = vertex_gradient.update(perm)
        if L is not None:
            gradient = gradient + L
        moves = _qap_cpp.local_search(
            A, B, vertex_gradient.At, vertex_gradient.Bt, gradient, perm, batch, tolerance
        )
        if moves < batch:
            break


class _IncrementalProduct:
    """X @ Y[perm], recomputed fully or updated by a rank-k product when k entries change."""

    def __init__(self, X, Y):
        self.X, self.Y = X, Y
        self.perm = None
        self.value = None

    def update(self, perm):
        if self.perm is None or 2 * np.count_nonzero(perm != self.perm) > len(perm):
            self.value = self.X @ self.Y[perm]
        else:
            changed = np.flatnonzero(perm != self.perm)
            if len(changed):
                self.value += self.X[:, changed] @ (
                    self.Y[perm[changed]] - self.Y[self.perm[changed]]
                )
        self.perm = perm.copy()
        return self.value


def _objective(A, B, L, perm):
    value = np.sum(A * B[np.ix_(perm, perm)])
    if L is not None:
        value += L[np.arange(len(perm)), perm].sum()
    return value


# ---------------------------------------------------------------------------------------------
# Brute force
# ---------------------------------------------------------------------------------------------


def _worker_count(workers, size):
    if workers is None:
        # Starting threads costs more than enumerating small search trees.
        if size < 8:
            return 1
        cpus = os.cpu_count() or 1
        return min(cpus, 4) if size == 8 else cpus
    workers = operator.index(workers)
    if workers <= 0:
        raise ValueError("'workers' must be a positive integer")
    return workers


def _brute_force(A, B, maximize=False, partial_match=None, workers=None, **unknown_options):
    _check_unknown_options(unknown_options)
    A, B, partial_match = _common_input_validation(A, B, partial_match)
    workers = _worker_count(workers, len(A) - len(partial_match))

    problem = _Problem(A, B, partial_match, maximize, exact=True)
    m = problem.m
    if m == 0:
        return problem.result(np.empty(0, dtype=np.int64), 0)
    perm, _ = _qap_cpp.brute_force(problem.A, problem.B, problem.L, workers)
    return problem.result(perm, math.factorial(m))


# ---------------------------------------------------------------------------------------------
# Branch and bound
# ---------------------------------------------------------------------------------------------


def _branch_and_bound(
    A, B, maximize=False, partial_match=None, workers=None, P0=None, **unknown_options
):
    _check_unknown_options(unknown_options)
    A, B, partial_match = _common_input_validation(A, B, partial_match)
    workers = _worker_count(workers, len(A) - len(partial_match))

    if P0 is not None:
        perm = _validate_permutation(P0, len(A) - len(partial_match))
    problem = _Problem(A, B, partial_match, maximize, exact=True)
    m = problem.m
    if m == 0:
        return problem.result(np.empty(0, dtype=np.int64), 0)

    if P0 is None:
        if m <= 10:
            perm = np.arange(m, dtype=np.int64)
        else:
            start = _faq(A, B, maximize=maximize, partial_match=partial_match).col_ind
            perm = np.searchsorted(problem.nonseed_B, start[problem.nonseed_A]).astype(np.int64)
        _local_search(problem.A, problem.B, problem.L, perm)

    A, B, L = problem.A, problem.B, problem.L
    if m < 8:
        symmetries = np.empty((0, m), dtype=np.int64)
        _, nodes = _qap_cpp.branch_and_bound(A, B, L, symmetries, perm, workers)
        return problem.result(perm, nodes)

    # The search skips equivalent values, so the more symmetric matrix belongs in the role of B.
    # Swapping the roles of A and B inverts the permutation.
    Lt = None if L is None else np.ascontiguousarray(L.T)
    symmetries, other = _qap_cpp.value_symmetries(B, L), _qap_cpp.value_symmetries(A, Lt)
    swap = _distinct_values(other) < _distinct_values(symmetries)
    if swap:
        A, B, L, symmetries, perm = B, A, Lt, other, np.argsort(perm)

    # Fix positions with unusually strong or weak interactions early
    # so the remaining assignment bounds can prune more branches.
    order = _branch_order(A)
    start = perm[order]
    _, nodes = _qap_cpp.branch_and_bound(
        A[np.ix_(order, order)], B, None if L is None else L[order], symmetries, start, workers
    )
    perm[order] = start
    return problem.result(np.argsort(perm) if swap else perm, nodes)


def _distinct_values(symmetries):
    """Number of values that no symmetry maps to a smaller one."""
    m = symmetries.shape[1]
    return np.count_nonzero(symmetries.min(axis=0, initial=m) >= np.arange(m))


def _branch_order(A):
    off_diagonal = A.copy()
    np.fill_diagonal(off_diagonal, 0)
    mean = off_diagonal.sum() / (A.size - len(A))
    with np.errstate(under="ignore"):
        deviation = (A - mean) ** 2
    np.fill_diagonal(deviation, 0)
    return np.argsort(-(deviation.sum(axis=0) + deviation.sum(axis=1)), kind="stable")
