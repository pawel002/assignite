# Community benchmarks

These reports come from contributors running assignite, SciPy and
[lapx](https://github.com/rathaROG/lapx) on their own hardware. [Submit your results](https://github.com/pawel002/assignite/blob/main/CONTRIBUTING.md#community-benchmarks)
to help others compare performance across systems.

Reports are grouped by assignite version, newest first. **Current version**
refers to the package used to build this documentation. Check the commit
shown on each report because performance can change between releases.

Expand a report to compare solvers on the same inputs. **Speedup** divides
SciPy's median time by the solver's median time. Values above 1× mean a faster
solve. LAP and SPARSE cases have dense and sparse cost matrices. lapx solves
them with `lapjv` and `lapmod`. It has no quadratic solver, and reports before
0.3.0 do not include it. QAP uses SciPy FAQ as its baseline. Even with the same FAQ algorithm,
tie-breaking and rounding can lead to different final scores.

Times are median microseconds per solve across the batches in each report.
Compare matching cases across reports, since the suite can change over time.
Numeric case names identify random seeds. Named cases come from verified datasets.
Lower scores are better. The QAPLIB gap measures the percentage above the
known optimum.
