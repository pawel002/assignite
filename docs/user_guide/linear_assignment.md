# Linear assignment

Given a cost matrix $C$, {func}`~assignite.linear_sum_assignment` matches rows
to columns, each at most once, so that the total cost $\sum C_{i, \sigma(i)}$
is minimal. It is a drop-in replacement for
{func}`scipy.optimize.linear_sum_assignment`: same arguments, same results and
same errors.

```python
import numpy as np
from assignite import linear_sum_assignment

cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
row_ind, col_ind = linear_sum_assignment(cost)
# row_ind = [0, 1, 2], col_ind = [1, 0, 2], total cost 5
```

## Rectangular matrices

Every row of a wide matrix is assigned, and every column of a tall one; the
rest stay unmatched. The pairs always come sorted by row.

```python
cost = np.array([[10, 3, 7, 2], [6, 4, 9, 8]])  # 2 workers, 4 jobs
linear_sum_assignment(cost)  # rows [0, 1], columns [3, 1]
```

## Forbidden pairs and maximization

`np.inf` marks a pair that may not be used. If no assignment avoids all of
them, a `ValueError` is raised. `NaN` and `-inf` are invalid.

```python
cost = np.array([[1.0, np.inf], [np.inf, 2.0]])
linear_sum_assignment(cost)  # the diagonal: rows [0, 1], columns [0, 1]
linear_sum_assignment(cost, maximize=True)  # ValueError: +inf becomes unbounded
```

With `maximize=True` the roles flip: `-inf` marks a forbidden pair and `+inf`
is invalid, as in SciPy.

## Data types

`float32` input is solved in single precision, which is faster: the result is
then optimal up to `float32` rounding. Any other input is converted to
`float64`, which is exact for integers up to $2^{53}$.

## Ties

When several assignments have the same optimal cost, assignite may return a
different one than SciPy; the total cost is the same. A constant matrix gives
the identity assignment, as in SciPy.

## How it works and how fast it is

The solver follows Jonker and Volgenant: a cheap initialization assigns most
rows, and the remaining ones are assigned along shortest augmenting paths. The
shortest path search is branch-free and vectorized with SIMD, and the
initialization is extended to rectangular matrices.

Measured on an Apple M4 against SciPy 1.18, it is 4.5–8 times faster on
1000 × 1000 matrices and up to 9 times on wide ones; the larger the matrix, the
larger the gain. `float32` input adds up to another 1.6 times.
