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

`docs/internals/` explains the algorithms and quotes parts of the source. Update
it when you change how a solver works.

The examples in docstrings are tests too:

```bash
uv run pytest --doctest-modules --pyargs assignite._lap assignite._qap
```

## Benchmarks

### Community benchmarks

Anyone can contribute a benchmark report without changing the library.
Start from a clean checkout with uv and a C++17 compiler installed.
Close other workloads and run from the repository root.

```bash
uv run --locked --group bench benchmarks/community.py
```

The runner downloads and verifies [LAP, OR-Library and QAPLIB inputs](benchmarks/datasets/manifest.toml)
and caches them in `benchmarks/data/`. The benchmarks take about a minute. Open
`benchmarks/results/community/summary.md` to compare runtime and scores
with SciPy and lapx. Keep `errors.log` private because it may contain local paths.

#### Share your results

1. After a successful run, review the hardware and software details in
   `benchmarks/results/community/report.json`. These details will be public.
2. Copy the file to `benchmarks/submissions/` with a unique name such as
   `<github-handle>-<cpu>-<short-commit>.json`.
3. Validate the new file with
   `uv run --group bench benchmarks/dashboard.py benchmarks/submissions/<filename>.json`.
4. Commit only your JSON file on a branch and open a pull request. Mention
   your hardware, power settings and any custom compiler flags.

Accepted reports appear on the community benchmark dashboard.

### ASV suite

From `benchmarks/`, use [ASV](https://asv.readthedocs.io) for focused runs.
Use `-b` to filter benchmarks and `ASSIGNITE_XSLOW=1` for larger inputs.
Use `-b peakmem` to measure peak process memory. ASV skips uncached datasets
and unavailable optional solvers.

```bash
uv run --group bench asv machine --yes
uv run python download.py
uv run --group bench asv run --python=same --quick -b LapScaling
uv run --group bench --with ortools asv run --python=same --quick -b 'Lap.*Solvers'
uv run --group bench asv continuous main HEAD
```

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
