# assignite

Assignment solvers with C++ kernels and a SciPy-style Python API.

- {func}`~assignite.lap` solves **linear assignment** problems with square and
  rectangular cost matrices. It uses a vectorized Jonker-Volgenant solver.
- {func}`~assignite.lap_sparse` solves **sparse linear assignment** problems, in
  which most pairs are forbidden.
- {func}`~assignite.qap` solves **quadratic assignment** problems. It offers FAQ, an
  alternating algorithm, brute force and branch and bound.

```python
import numpy as np
from assignite import lap

cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
row_ind, col_ind = lap(cost)
cost[row_ind, col_ind].sum()  # 5
```

The [user guide](user_guide/index.md) explains how to use each function.
[Inside the solvers](internals/index.md) explains how they work and where their
speed comes from.

```{toctree}
:maxdepth: 2
:hidden:

installation
user_guide/index
internals/index
api
benchmarks
```
