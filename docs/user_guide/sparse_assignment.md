# Sparse linear assignment

Often only a few pairs are possible. A courier can reach some of the orders,
and a detection can match some of the tracks. A sparse matrix stores just
these pairs, and {func}`~assignite.min_weight_full_bipartite_matching` solves
the assignment problem without looking at the others.

```python
import numpy as np
from scipy.sparse import coo_array
from assignite import min_weight_full_bipartite_matching

rows = [0, 0, 1, 1, 2]
cols = [0, 1, 0, 2, 1]
costs = [4, 1, 2, 5, 3]
graph = coo_array((costs, (rows, cols)), shape=(3, 3)).tocsr()

row_ind, col_ind = min_weight_full_bipartite_matching(graph)
assert col_ind.tolist() == [0, 2, 1]
assert graph[row_ind, col_ind].sum() == 12
```

The input is a SciPy sparse array or matrix. SciPy is not needed for anything
else, so it is not installed with assignite.

## Sparse or dense?

Use the sparse function if fewer than about half of the pairs are allowed.
Otherwise {func}`~assignite.linear_sum_assignment` with `np.inf` for forbidden
pairs is faster. With 1% of the pairs in a 2000 × 2000 matrix, the sparse
function is about 8 times faster, and it needs far less memory.

## Full matchings

The function assigns every row of a wide matrix and every column of a tall one.
It raises `ValueError` if the allowed pairs do not permit this. To leave rows
unassigned at a price, add one extra column per row with that price as its only
entry.

```python
from scipy.sparse import eye_array, hstack

graph = coo_array(([1, 9, 2], ([0, 1, 2], [0, 0, 1])), shape=(3, 2))
row_ind, col_ind = min_weight_full_bipartite_matching(hstack([graph, 5 * eye_array(3)]))
assigned = col_ind < graph.shape[1]
assert row_ind[assigned].tolist() == [0, 2]
assert col_ind[assigned].tolist() == [0, 1]
```

## Differences from SciPy

The function accepts the same arguments as
{func}`scipy.sparse.csgraph.min_weight_full_bipartite_matching`, with one
difference. A stored zero is a pair with cost 0. SciPy removes stored zeros
with a warning.

As in SciPy, a pair that appears more than once in a COO matrix gets the sum of
its costs. Infinite costs forbid a pair in the same way as in the
[dense solver](#forbidden-pairs). Costs are
converted to `float64`.

## Performance

CSR input is used as it is, and so is CSC input with more rows than columns.
Other formats are converted first.

On most graphs the function is several times faster than SciPy, and the
advantage grows with the size. SciPy can take very long when many rows prefer
the same columns, for example if each point may only be matched with its nearest
neighbors. [Inside the solvers](../internals/sparse_assignment.md) explains how
the solver works and shows measurements.
