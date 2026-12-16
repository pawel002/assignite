# assignite

Fast solvers for assignment problems, implemented in C++ with a SciPy-compatible
Python API.

- **Linear assignment** (`linear_sum_assignment`): a vectorized Jonker-Volgenant
  solver, a drop-in replacement for SciPy's that is 4.5–9 times faster on large
  matrices.
- **Quadratic assignment** (`quadratic_assignment`): FAQ (same results as
  SciPy's, 2–20 times faster), an alternating algorithm, and exact brute force
  and branch and bound.

**Documentation:** https://pawel002.github.io/assignite/

## Installation

```bash
pip install assignite
```

Wheels are available for Python 3.13 and newer, including the free-threaded
builds, on Linux, macOS and Windows.

## Example

```python
import numpy as np
from assignite import linear_sum_assignment, quadratic_assignment

cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
row_ind, col_ind = linear_sum_assignment(cost)  # col_ind = [1, 0, 2], cost 5

rng = np.random.default_rng(0)
A, B = rng.random((10, 10)), rng.random((10, 10))
res = quadratic_assignment(A, B, method="bb")  # proven optimum
res.col_ind, res.fun
```

## Contributing

See [CONTRIBUTING.md](https://github.com/pawel002/assignite/blob/main/CONTRIBUTING.md)
for the development setup, tests, benchmarks and the release process.

## License

MIT. Some tests are adapted from SciPy (BSD-3-Clause); see
[LICENSES_bundled.txt](https://github.com/pawel002/assignite/blob/main/LICENSES_bundled.txt).
