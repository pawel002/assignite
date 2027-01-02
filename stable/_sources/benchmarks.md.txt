# Community benchmarks

These reports come from contributors running assignite, SciPy and
[lapx](https://github.com/rathaROG/lapx) on their own hardware. [Submit your results](https://github.com/pawel002/assignite/blob/main/CONTRIBUTING.md#community-benchmarks)
to help others compare performance across systems.

Reports are grouped by assignite version, newest first. **Current version**
refers to the package used to build this documentation. Check the commit
shown on each report because performance can change between releases.

Expand a report to compare solvers on the same inputs. **Speedup** divides
SciPy's median time by the solver's median time. Values above 1× mean a faster
solve. Each case starts with the function it measures. `lap` and `lap_sparse` are
compared with SciPy and with `lapjv` and `lapmod` from lapx. `qap` is compared with
FAQ from SciPy, because lapx has no quadratic solver. Even with the same FAQ
algorithm, tie-breaking and rounding can lead to different final scores. Reports
before 0.3.0 do not include lapx.

Times are median microseconds per solve across the batches in each report.
Compare matching cases across reports, since the suite can change over time.
Numeric case names identify random seeds. Named cases come from verified datasets.
Lower scores are better. The QAPLIB gap measures the percentage above the
known optimum.
