# assignite

Assignment solvers with C++ kernels and a SciPy-style Python API.

| Function | Problem | Similar function in SciPy |
|---|---|---|
| `lap` | Linear assignment | `scipy.optimize.linear_sum_assignment` |
| `lap_sparse` | Linear assignment in which most pairs are forbidden | `scipy.sparse.csgraph.min_weight_full_bipartite_matching` |
| `qap` | Quadratic assignment, with two heuristics and two exact methods | `scipy.optimize.quadratic_assignment` |

`lap` and `lap_sparse` take the same arguments as the SciPy functions.

**Documentation:** https://pawel002.github.io/assignite/

## Installation

```bash
pip install assignite
```

Wheels are available for Python 3.11 and newer, including the free-threaded
builds, on Linux, macOS and Windows.

## Example

```python
import numpy as np
from assignite import lap, qap

cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
row_ind, col_ind = lap(cost)  # col_ind = [1, 0, 2], cost 5

rng = np.random.default_rng(0)
A, B = rng.integers(0, 10, size=(2, 8, 8))
res = qap(A, B, method="bb")
res.col_ind, res.fun
```

## Performance

How many times faster assignite is than [SciPy](https://scipy.org) and
[lapx](https://github.com/rathaROG/lapx):

| Problem | assignite | vs. SciPy | vs. lapx |
|---|---|---|---|
| Dense, 10 × 10 | 0.6 µs | 3× | 3× |
| Dense, 1,000 × 1,000 | 1.5 ms | 14× | 10× |
| Dense, 1,000 × 1,000, distances between points | 6 ms | 6× | 12× |
| Sparse, 1,000 rows | 0.2 ms | 6× | 4× |
| Sparse, 10,000 rows | 4 ms | 20× | 15× |
| Sparse, 100,000 rows | 60 ms | 70× | 60× |
| Quadratic (FAQ), 100 nodes | 1 ms | 8× | not supported |

Measured on one thread of an Apple M4 with random costs. Sparse problems have
about 10 allowed pairs per row. All solvers find optimal linear assignments, so
only the time differs. The lead is smaller when many costs are equal, and in a
few such cases lapx is slightly faster. See the
[community benchmarks](https://pawel002.github.io/assignite/stable/benchmarks.html)
for results from other machines.

### Where the speed comes from

- **`lap`** keeps a shortlist of the cheapest columns of each row, so it reads a
  small part of a large matrix. If the costs have a lot of structure, a few auction
  rounds come first and shorten the search.
- **`lap_sparse`** uses auction rounds on almost every square problem. The searches
  that follow stay short, even on large graphs.
- **`qap`** updates its gradient from step to step and starts each linear problem
  from the previous solution.
- The hot loops of `lap` and `qap` use SIMD instructions.

The docs [explain each algorithm](https://pawel002.github.io/assignite/stable/internals/index.html)
and measure how much every technique contributes.

## Choosing a solver

Use `lap_sparse` if fewer than about half of the pairs are allowed. It takes a
SciPy sparse matrix with the costs of the allowed pairs.

`lap` uses single precision for `float32` input. Use `float64` when small cost
differences matter. Ties can produce different assignments from SciPy. Both
libraries use the same FAQ algorithm, but tie-breaking and rounding can lead to
different final scores.

For `qap`, start with FAQ for speed. Use branch and bound for small problems
where you need to search for the optimum. Both search methods use `float64`
internally and check the range of integer problems.
See the [quadratic assignment guide](https://pawel002.github.io/assignite/stable/user_guide/quadratic_assignment.html)
for numerical limits.

## Community benchmarks

Anyone can [run the benchmarks and contribute a report](https://github.com/pawel002/assignite/blob/main/CONTRIBUTING.md#community-benchmarks).
Each report compares assignite with SciPy and lapx on the same inputs and helps
others see how solver performance varies across hardware.

## Contributing

See [CONTRIBUTING.md](https://github.com/pawel002/assignite/blob/main/CONTRIBUTING.md)
for the development setup, tests, benchmarks and the release process.

## License

MIT. Some tests are adapted from SciPy. see
[LICENSES_bundled.txt](https://github.com/pawel002/assignite/blob/main/LICENSES_bundled.txt).
