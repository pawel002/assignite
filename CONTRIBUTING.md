# Contributing to assignite

## Development setup

You need a C++17 compiler and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/pawel002/assignite
cd assignite
uv sync --no-install-project   # build tools first: the project is built without isolation
uv sync                        # then assignite itself, as an editable install
uv run pytest
```

The editable install rebuilds the C++ extensions on `import assignite` whenever
their sources change. If a build setting changes (for example in
`pyproject.toml`), start over with `rm -rf build && uv sync`.

Formatting and lint checks (ruff, clang-format, workflow security, version
consistency) run with [pre-commit](https://pre-commit.com):

```bash
uvx pre-commit install          # run the checks on every commit
uvx pre-commit run --all-files  # or run them once
```

## Documentation

The docs are written in Markdown under `docs/`. The API reference is generated
from the docstrings. Build them with warnings as errors, as CI does:

```bash
uv run --group docs sphinx-build -W -b html docs docs/_build/html
open docs/_build/html/index.html   # xdg-open on Linux
```

While writing, a live preview rebuilds and reloads the page on every save, in
`docs/` and in the docstrings:

```bash
uv run --group docs sphinx-autobuild docs docs/_build/html --watch assignite --open-browser
```

The examples in docstrings are tests too:

```bash
uv run pytest --doctest-modules --pyargs assignite._lap assignite._qap
```

## Benchmarks

### Community benchmarks

Start from a clean branch with uv and a C++17 compiler installed.
Close other workloads and run from the repository root. Make sure that your computer doesn't run in power-saving mode.

```bash
uv run --locked --group bench benchmarks/community.py
```

uv builds the checkout in the project environment with locked dependencies.
The benchmark downloads verified instances and compares assignite with SciPy. Set
`ASSIGNITE_DATA_DIR` to an external cache directory or use `--synthetic` to
skip downloads. Each run replaces the local files in `benchmarks/results/community/`.

- Open `summary.md` or `summary.csv` for timings, peak process memory and scores.
- Review `report.json` for samples, revision, hardware and software details.
- Check `errors.log` if a case fails. Keep this log private as it may contain local paths.

To contribute, copy only a successful full `report.json` to
`benchmarks/submissions/<cpu>-<short-commit>.json`. Run
`uv run python benchmarks/dashboard.py` to validate submissions. Open a PR
with the JSON and mention the hardware, power mode and any custom build flags.
The docs dashboard includes accepted submissions after deployment.

Pull requests run the seeded cases on the base and proposed merge using
one environment. CI warns when the median of the three per-seed runtime
ratios shows a slowdown of at least 20%. Recheck warnings on a quiet machine.
Run the offline tool tests with `uv run --group bench pytest benchmarks/tests`.

### ASV suite

Benchmarks use [asv](https://asv.readthedocs.io) and time assignite side by
side with SciPy's `linear_sum_assignment` and `quadratic_assignment` as
baselines.

```bash
uv sync --group bench
cd benchmarks
uv run asv machine --yes                      # once per machine

uv run asv run --python=same --quick          # quick run against the dev environment
uv run asv continuous main HEAD               # compare two commits, each built from scratch
uv run asv run --python=same -b optimize_qap  # all quadratic assignment benchmarks
uv run asv publish && uv run asv preview      # browse the results
```

`LapSeeded` and `QapSeeded` use seeds 42, 1234 and 2026. The community run
uses their uniform 256 × 256 LAP and grid-based 64 × 64 QAP cases. It requests
one BLAS thread and measures seven batches after warmup. `ParallelLinearAssignment`
times a batch of 20 independent solves including thread pool creation.
`QapExactSearch` varies the native worker count for one solve.

To run a focused linear assignment benchmark, filter by group name.

```bash
uv run asv run --python=same --quick -b LapScaling
```

| Group            | Workload                                                                          |
| ---------------- | --------------------------------------------------------------------------------- |
| `LapScaling`     | Square matrices from 2 × 2 through 1024 × 1024                                    |
| `LapPadding`     | Widths around multiples of eight, in single and double precision                  |
| `LapRectangular` | Tall and wide matrices with 10,000 rows or columns, minimizing and maximizing     |
| `LapInput`       | Four input dtypes with C-order, Fortran-order and sliced arrays                   |
| `LapInstances`   | Fixed LAP matrices from vOptLib and the floating-point regression case from `lap` |

Set `ASSIGNITE_XSLOW=1` to include sizes 2048, 4096 and 8192 in `LapScaling`
and 1000 and 2000 in `LinearAssignment`. The 8192 × 8192 input alone uses 512 MiB.

For quadratic assignment, use the same `-b` filter with these groups.

| Group               | Workload                                                                                   |
| ------------------- | ------------------------------------------------------------------------------------------ |
| `QapGraphMatching`  | Runtime and percentage of unmatched edges on relabeled graphs. Zero means optimal overlap. |
| `QapExactSearch`    | Brute force and branch and bound on dense and grid problems with 1, 2, 4 and 8 workers     |
| `QapBranchBound`    | Runtime and nodes visited with the default or identity start, using one worker             |
| `QapLocalSearch`    | Assignite AA with local search and SciPy 2-opt from the same starting permutation          |
| `QapLibHeuristics`  | Runtime and percentage gap to the published optimum on six QAPLIB instances                |
| `QapLibBranchBound` | Single-worker runtime and visited nodes on four 12-node QAPLIB instances                   |

From `benchmarks/`, download the optional instances once. Use `--problem lap`
or `--problem qap` to select one family. The downloader checks the
[manifest](benchmarks/datasets/manifest.toml)
and reuses verified files in `benchmarks/data/`. ASV skips missing instances
and never downloads data during a run.

```bash
uv run python download.py
uv run asv run --python=same --quick -b 'LapInstances|QapLib'
```

The LAP benchmarks minimize the first objective of five [vOptLib](https://voptsolver.github.io/vOptLib/)
instances and check the [lap floating-point case](https://github.com/gatagat/lap/blob/1eb651b14b94a426e5c6db834b4b657c7aaea7f8/lap/tests/test_utils.py).
The QAP benchmarks use [QAPLIB](https://qaplib.mgi.polymtl.ca/).

To include the optional LAP solvers in the current environment, run

```bash
uv run --group bench --with lap --with ortools asv run --python=same --quick -b 'Lap.*Solvers'
```

`LapDenseSolvers` includes `lap.lapjv`. `LapIntegerSolvers` also includes
OR-Tools. `LapSparseSolvers` compares `lap.lapmod` and SciPy's sparse matcher
with the dense solvers. Each timing starts from the same dense matrix and
includes any graph conversion and assignment extraction. Missing optional
solvers are skipped.

### Peak memory

From `benchmarks/`, run `uv run asv run --python=same --quick -b peakmem`.
Add `--with lap --with ortools` before `asv` for the optional solvers.

| Group               | Comparison                                                                               |
| ------------------- | ---------------------------------------------------------------------------------------- |
| `LapMemory`         | Square inputs in float32 and float64 at 512 and 2048, plus 4096 with `ASSIGNITE_XSLOW=1` |
| `LapMemoryLayout`   | Minimization and maximization with 32 MiB square, tall and wide inputs                   |
| `LapIntegerSolvers` | Dense integer inputs including graph construction for OR-Tools                           |
| `QapMemory`         | FAQ and AA on dense matrices at 256 and 768                                              |
| `QapExactSearch`    | Brute force and branch and bound with 1, 2, 4 and 8 workers                              |

ASV reports peak resident memory for the whole process, including imports,
inputs, NumPy and C++ allocations. Use the `input-only` cases as a baseline
for the same size and dtype. Small allocations can fall below the peak
already reached during setup, especially for exact QAP solvers.

### Python and C++ overhead

`LapOverhead` and `QapOverhead` report median seconds per solve across five
batches. The public API includes validation, conversion and result handling.
The binding receives prepared arrays. The optional native timer measures
the C++ solver with preallocated outputs. Branch and bound starts from the
identity permutation on every call, with the reset included in the timing.

To enable all three layers, start at the repository root after installing
the development tools.

```bash
uv sync --group bench --reinstall-package assignite -Csetup-args=-Dbenchmark_kernels=true
cd benchmarks
uv run --no-sync asv run --python=same -b Overhead
```

Use the same sync command with `benchmark_kernels=false` to restore the
default build. Without the extension, ASV skips only the native timings.

## Pull requests

`main` is protected: every change goes through a pull request from a branch, and
is squash-merged once all required checks pass.

- **CI** (`.github/workflows/ci.yml`) runs the pre-commit checks and the tests on
  Linux, macOS and Windows with Python 3.13 to 3.15, including the free-threaded
  builds, plus once with the oldest supported NumPy.
- **Docs** (`.github/workflows/docs.yml`) builds the documentation and runs the
  docstring examples.
- **Build and publish** (`.github/workflows/publish.yml`) builds the sdist and the
  wheels for every platform and Python version, and tests each wheel.

The required checks are listed by name in the `main` ruleset (Settings → Rules).
When a job is renamed, or a test matrix changes, update the list in the same
change, or pull requests will wait for checks that never run.

## Releasing

1. In a pull request, set the new version in both `pyproject.toml` and
   `meson.build`; pre-commit checks that they agree.
2. After merging, tag the merge commit on `main` and push the tag:

   ```bash
   git switch main && git pull
   git tag v0.1.0 && git push origin v0.1.0
   ```

3. Approve the deployment in the Actions tab. The workflow checks that the tag
   matches the version, publishes to PyPI and creates a GitHub release with
   generated notes. The docs for the tag are published as `0.1.0/` and
   `stable/` right away, without waiting for the approval.

To build the distributions locally, use `pypa/build` (not `uv build`, which
skips build isolation for this project):

```bash
uvx --from 'build[uv]' pyproject-build --installer uv
```
