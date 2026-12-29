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
For branch and bound it counts visited search nodes. A small subtree that
the search enumerates counts as one node. The count can be zero if all
prefixes are pruned.
All methods report zero when every node is fixed.

## Inputs and precision

Use equally sized square matrices of finite real numbers or booleans.
The solvers search in `float64`, so rounding can affect close decisions.
They scale very large values for the search and compute `fun` on the
original inputs. If the score overflows, rescale the matrices before solving.

For integer and boolean matrices, `fun` uses integer arithmetic. Brute force
and branch and bound also check that the search fits their supported
integer range. See the {func}`API reference <assignite.quadratic_assignment>`
for the bound.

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

This is a short overview. [Inside the solvers](../internals/index.md) has the
details, including derivations and measurements.

**FAQ** relaxes the permutation to a doubly stochastic matrix. It updates
the gradient incrementally. Each linear assignment problem starts from the
column prices and the assignment of the previous one. The gradients
determine the step size.

**The alternating algorithm** fixes one side of a bilinear relaxation and
solves for the other. By default, a local search then makes the best
pairwise swap until no swap improves the score. It gets the gains of all
swaps from the gradient with matrix products, then updates only the rows
that may contain the next best swap.

**Branch and bound** uses a Gilmore–Lawler lower bound, the optimum of a
linear assignment problem. Solving it stops as soon as the node cannot
improve on the best solution found so far. Its reduced costs also bound the
children of the node, which rules out many of them before they are
evaluated. When relabeling the nodes of A or B leaves the matrix unchanged,
as reflecting a grid does for its distances, the search explores only one
of the equivalent branches. Local search starts from the identity permutation
for up to ten unmatched nodes and from the FAQ solution for larger problems.
Passing `P0` replaces that initialization.

**Brute force** enumerates all $k!$ permutations of the $k$ unmatched
nodes. The interactions among the last four positions are computed in
advance, so it scores 24 permutations at a time. Both search methods accept a
positive `workers` count to control parallelism.
