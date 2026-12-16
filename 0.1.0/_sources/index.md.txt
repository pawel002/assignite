# assignite

Fast solvers for assignment problems, with a SciPy-compatible API.

- **Linear assignment** ({func}`~assignite.linear_sum_assignment`): a vectorized
  Jonker-Volgenant solver, several times faster than SciPy's.
- **Quadratic assignment** ({func}`~assignite.quadratic_assignment`): FAQ, an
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
api
```
