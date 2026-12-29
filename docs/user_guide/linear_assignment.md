# Linear assignment

Given an $m \times n$ cost matrix, {func}`~assignite.linear_sum_assignment`
selects $\min(m,n)$ pairs with minimum total cost. Each row and column
appears at most once. The function accepts the same arguments as
{func}`scipy.optimize.linear_sum_assignment`. Ties and numerical precision
can affect which pairs the solvers choose.

```python
import numpy as np
from assignite import linear_sum_assignment

cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
rows, cols = linear_sum_assignment(cost)
assert cost[rows, cols].sum() == 5
```

## Rectangular matrices

Every row of a wide matrix is assigned, and every column of a tall one.
The pairs always come sorted by row. An entire column can be unavailable
in a wide matrix if the remaining columns can cover every row.

```python
cost = np.array([[10, 3, np.inf, 2], [6, 4, np.inf, 8]])
rows, cols = linear_sum_assignment(cost)
assert rows.tolist() == [0, 1]
assert cols.tolist() == [3, 1]
```

(forbidden-pairs)=
## Forbidden pairs and maximization

| Mode | Forbidden pair | Invalid entries |
|---|---|---|
| Minimize (default) | `np.inf` | `-np.inf`, `np.nan` |
| Maximize | `-np.inf` | `np.inf`, `np.nan` |

Invalid entries raise `ValueError`. The solver also raises `ValueError` if
no matching covers the smaller side using only allowed pairs. For example,
two required rows might both have access to just the same one column.

If most pairs are forbidden, the [sparse solver](sparse_assignment.md) is faster
and needs less memory.

```python
scores = np.array([[1, -np.inf], [3, 2]])
rows, cols = linear_sum_assignment(scores, maximize=True)
assert scores[rows, cols].sum() == 3
```

## Precision and ties

The solver uses single precision for `float32` input. It converts other
supported inputs to `float64` using NumPy's safe casting rule. Even if each
input is representable, rounding during the search can change the selected
assignment. For costs with very different magnitudes, convert to `float64`
before solving. Increasing the precision of the final sum alone cannot
change the selected pairs.

```python
cost = np.array([[2, 0, 3], [0, 1e9, 1e9], [-1e9, 1e9, 2]], dtype=np.float32)
wide_cost = cost.astype(np.float64)
rows, cols = linear_sum_assignment(wide_cost)
assert wide_cost[rows, cols].sum() == 0
```

Integers beyond $2^{53}$ in magnitude can lose precision on conversion to
`float64`. When several assignments tie, compare their total costs.
Different solvers may return different column indices.

## Performance

The Jonker–Volgenant solver uses column reduction for square matrices and
augmenting row reduction for both square and rectangular matrices. It
vectorizes the search for shortest augmenting paths. Each row keeps a
shortlist of its cheapest columns and a lower bound on the others, so most
search steps read a small part of the row. The result stays exact because
the solver reads the rest whenever the bound does not rule it out. This
helps most on large matrices. When many columns cost nearly the same, the
search falls back to full rows. Problems with up to 40 columns use a compact
solver with very little setup. [Inside the solvers](../internals/linear_assignment.md)
explains each step in depth.

Performance depends on matrix shape, dtype, cost distribution and hardware. Run the
[community benchmarks](https://github.com/pawel002/assignite/blob/main/CONTRIBUTING.md#community-benchmarks)
to compare assignite with SciPy and lapx and share your results.
