# assignite

Assignment solvers with C++ kernels and a SciPy-style Python API.

- **Linear assignment** ({func}`~assignite.linear_sum_assignment`) uses a vectorized
  Jonker-Volgenant solver for square and rectangular matrices.
- **Sparse linear assignment** ({func}`~assignite.min_weight_full_bipartite_matching`)
  solves large problems in which most pairs are forbidden.
- **Quadratic assignment** ({func}`~assignite.quadratic_assignment`) offers FAQ, an
  alternating algorithm, brute force and branch and bound.

```python
import numpy as np
from assignite import linear_sum_assignment

cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
row_ind, col_ind = linear_sum_assignment(cost)
cost[row_ind, col_ind].sum()  # 5
```

```{toctree}
:maxdepth: 2
:hidden:

installation
user_guide/index
internals/index
api
benchmarks
```
