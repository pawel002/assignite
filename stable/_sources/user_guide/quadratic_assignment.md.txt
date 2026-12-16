# Quadratic assignment

{func}`~assignite.quadratic_assignment` finds a permutation $\sigma$ that
minimizes (or maximizes)

$$
f(\sigma) = \sum_{i,j} A_{ij} \, B_{\sigma(i), \sigma(j)},
$$

the Koopmans-Beckmann form used by {func}`scipy.optimize.quadratic_assignment`.
Two classic instances: placing facilities ($A$ holds the flows between them,
$B$ the distances between locations), and graph matching ($A$ and $B$ are
adjacency matrices, and maximizing $f$ maximizes the number of shared edges).

The problem is NP-hard, so there are two kinds of methods: fast heuristics
that usually find a good solution, and exact methods for small problems.

## Choosing a method

| method | kind | use it for |
|---|---|---|
| `"faq"` (default) | heuristic | most problems, any size. Same results as SciPy's FAQ, 2–20 times faster |
| `"aa"` | heuristic | a different heuristic, e.g. as a second opinion or for restarts |
| `"bb"` | exact | the proven optimum when it is within reach: about 16 nodes for dense random matrices, larger for structured ones |
| `"bf"` | exact | tiny problems (up to about 12 nodes) and checking other methods |

```python
import numpy as np
from assignite import quadratic_assignment

rng = np.random.default_rng(0)
A, B = rng.random((10, 10)), rng.random((10, 10))

heuristic = quadratic_assignment(A, B)  # FAQ
exact = quadratic_assignment(A, B, method="bb")  # proven optimum
heuristic.fun >= exact.fun  # True
```

Every method returns an `OptimizeResult` with the permutation `col_ind`, its
value `fun`, and `nit`: iterations, or the number of permutations (`"bf"`) or
branching nodes (`"bb"`) examined.

## Graph matching

Pass `maximize=True`. FAQ from its default starting point depends heavily on
how ties are broken in graph problems, so run a few randomized restarts and
keep the best:

```python
results = [
    quadratic_assignment(A, B, options={"maximize": True, "P0": "randomized", "rng": seed})
    for seed in range(10)
]
best = max(results, key=lambda res: res.fun)
```

## Fixed pairs

`partial_match` fixes some of the matches, given as rows of
`(node in A, node in B)`. Every method supports it.

```python
seeds = [[0, 3], [5, 1]]  # A's node 0 goes to B's node 3, A's node 5 to B's node 1
quadratic_assignment(A, B, method="bb", options={"partial_match": seeds})
```

## Methods in detail

**FAQ** (Fast Approximate QAP, Vogelstein et al. 2015) relaxes the permutation
to a doubly stochastic matrix and runs Frank-Wolfe on it. assignite takes the
same steps as SciPy but each costs far less: the gradient is updated
incrementally instead of recomputed (2 matrix products per step instead of 6,
and fewer when the step changes little), the step size comes for free from
those gradients, and every linear assignment subproblem is warm-started.

**Alternating algorithm** fixes one side of the bilinear relaxation and solves
for the other, alternating until nothing improves, then polishes the result
with a 2-exchange local search that updates all swap gains in $O(n^2)$ per move.

**Branch and bound** searches over partial assignments, pruning with the
Gilmore-Lawler bound computed with assignite's own linear assignment solver,
in parallel, starting from the FAQ solution.

**Brute force** enumerates all $n!$ permutations in constant time per
permutation, in parallel.
