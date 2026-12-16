# Quadratic assignment

{func}`~assignite.quadratic_assignment` searches for a permutation $\sigma$
that minimizes or maximizes

$$
f(\sigma) = \sum_{i,j} A_{ij} B_{\sigma(i),\sigma(j)}.
$$

For facility layout, $A$ can represent flows between facilities and $B$
the distances between locations. Minimizing the objective places facilities
that exchange large flows closer together. For graph matching, maximize
the overlap of two adjacency matrices.

## Choosing a method

| Method | Strategy | When to use it |
|---|---|---|
| `"faq"` (default) | Frank–Wolfe heuristic | Start here for a quick candidate solution. |
| `"aa"` | Alternating heuristic | Try a second approach with optional pairwise swap refinement. |
| `"bb"` | Branch and bound | Search for the optimum when the number of unmatched nodes is small. |
| `"bf"` | Brute force | Check small instances by evaluating every feasible permutation. |

Neither heuristic guarantees a global optimum. Both exact search algorithms
can take factorial time. Their numerical limits are described below.

```python
import numpy as np
from assignite import quadratic_assignment

rng = np.random.default_rng(0)
flows, distances = rng.integers(0, 10, size=(2, 8, 8))
candidate = quadratic_assignment(flows, distances)
search = quadratic_assignment(flows, distances, method="bb")
assert search.fun <= candidate.fun
```

The result maps node `i` in A to `col_ind[i]` in B. Its `fun` is the score
of that mapping, including all fixed pairs. For the heuristics, `nit`
counts iterations. For brute force it counts permutations evaluated.
For branch and bound it counts visited search nodes, including nodes
within enumerated subtrees. It can be zero if all prefixes are pruned.
All methods report zero when every node is fixed.

## Numerical limits

Supply two equally sized square arrays of finite real numbers or booleans.
QAP rejects infinities, including those used to forbid pairs in linear
assignment. All methods use `float64` during the search. Rounding can affect
comparisons between close scores and the decision to prune a branch.
Finite entries can still produce overflowing products or sums.

**Integer search.** When both inputs have integer or boolean dtypes and
at least two nodes remain unmatched, `"bf"` and `"bb"` check the bound

$$
n^2 \max_{i,j}|A_{ij}| \max_{i,j}|B_{ij}| \leq 2^{49}.
$$

Here $n$ includes the fixed nodes. If the check fails, the solver tries
removing separate diagonal and off-diagonal offsets and dividing each
matrix by a common factor. These transformations preserve the ordering
of permutations. If the reduced matrices still exceed the bound, the
solver raises `OverflowError`. This conservative check can reject some
solvable problems. Casting large integers to floats bypasses the check
and can erase differences between scores.

**Reported score.** The solver recomputes `fun` from the original inputs.
For two integer or boolean arrays it uses integer arithmetic, falling back
to Python integers when the sum might overflow `int64`. If either input
is floating point, the score uses at least double precision. An accurate
score for the returned permutation alone cannot establish optimality.

## Fixed pairs and initial permutations

Every method accepts zero-based `partial_match` pairs. Each column must
contain unique indices. Use integer arrays or finite, integer-valued
floats. Fractional indices raise `ValueError`.

```python
options = {"partial_match": [[0, 2]], "P0": [1, 0, 2]}
res = quadratic_assignment(flows[:4, :4], distances[:4, :4], method="bb", options=options)
assert res.col_ind[0] == 2
```

Here the remaining A nodes are `[1, 2, 3]` and the remaining B nodes are
`[0, 1, 3]`. For `"bb"` and `"aa"`, the entries of `P0` index that sorted
list of B nodes. The example starts with the full mapping `[2, 1, 0, 3]`.
Only the fixed pair must survive the search. FAQ accepts a doubly
stochastic matrix as its array-valued `P0`.

## Graph matching

FAQ follows the same algorithm as {func}`scipy.optimize.quadratic_assignment`
with `method="faq"`. Tie-breaking and rounding can change the final
objective. For graphs with many ties, try several randomized starts and
keep the highest score.

```python
edges = np.triu(rng.random((10, 10)) < 0.3, k=1)
A = edges | edges.T
order = rng.permutation(len(A))
B = A[np.ix_(order, order)]
results = [
    quadratic_assignment(A, B, options={"maximize": True, "P0": "randomized", "rng": seed})
    for seed in range(10)
]
best = max(results, key=lambda res: res.fun)
shared_edges = best.fun // 2  # Each undirected edge contributes twice.
```

## How the methods work

**FAQ** relaxes the permutation to a doubly stochastic matrix. It updates
the gradient incrementally and reuses column prices across successive
linear assignment problems. The gradients determine the step size.

**The alternating algorithm** fixes one side of a bilinear relaxation and
solves for the other. By default, a local search then tries pairwise swaps
and updates the swap gains in $O(n^2)$ per move.

**Branch and bound** uses a Gilmore–Lawler lower bound computed with the
linear assignment solver. By default, FAQ and local search supply the
initial solution. Passing `P0` replaces that initialization.

**Brute force** enumerates all $k!$ permutations of the $k$ unmatched
nodes. Both search methods accept a positive `workers` count to control
parallelism.
