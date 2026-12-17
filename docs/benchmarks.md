# Community benchmarks

These reports come from contributors running assignite and SciPy on their
own hardware. [Submit your results](https://github.com/pawel002/assignite/blob/main/CONTRIBUTING.md#community-benchmarks)
to help others compare performance across systems.

Expand a report to compare solvers on the same inputs. **Speedup** divides
SciPy's median time by the solver's median time. Values above 1× mean a faster
solve. QAP uses SciPy FAQ as its baseline. Check the score too, since a faster
heuristic may give a worse assignment.

Times are medians of seven batches in microseconds per solve. Memory is the
peak resident size of a fresh process, including imports and inputs. Numeric
case names identify random seeds. Named cases come from verified datasets.
Lower scores are better. The QAPLIB gap measures the percentage above the
known optimum.
