# Assignite

Assignment problem solvers implemented in C++, exposed to Python.
Built with [Meson](https://mesonbuild.com) via
[meson-python](https://mesonpy.readthedocs.io).

## Development

Requires a C++17 compiler and [uv](https://docs.astral.sh/uv/).

```bash
# First time: install build tools, then the project (editable, no build isolation)
uv sync --no-install-project
uv sync

uv run pytest
```

The editable install rebuilds the C++ extension automatically on
`import assignite` whenever sources change.

Formatting and lint checks (ruff, clang-format, workflow security) run with
[pre-commit](https://pre-commit.com):

```bash
uvx pre-commit install          # run the checks on every commit
uvx pre-commit run --all-files  # or run them once
```

## Continuous integration and releases

- **CI** (`.github/workflows/ci.yml`) runs the checks above and the tests on
  Linux, macOS and Windows with Python 3.13, 3.14 and free-threaded 3.14t,
  plus once with the oldest supported NumPy.
- **Build and publish** (`.github/workflows/publish.yml`) builds the sdist and
  wheels for every pull request and tests each wheel.
- **Releasing:** set the same version in `pyproject.toml` and `meson.build`,
  merge to `main`, then push a tag:

  ```bash
  git tag v0.1.0 && git push origin v0.1.0
  ```

  The workflow checks that the tag matches the version, publishes to PyPI
  after approval in the `pypi` environment, and creates a GitHub release with
  generated notes.

To build a wheel: `uv build --wheel`.

## Benchmarks

Benchmarks use [asv](https://asv.readthedocs.io) and time assignite side by
side with `scipy.optimize.linear_sum_assignment` as a baseline.

```bash
uv sync --group bench
cd benchmarks
uv run asv machine --yes                     # once per machine

# Quick run against the current dev environment (no rebuild)
uv run asv run --python=same --quick

# Compare two commits (each is built in a clean virtualenv)
uv run asv continuous main HEAD

# Only a subset of benchmarks (regex on the name)
uv run asv run --python=same -b "LinearAssignment.time_evaluation"
```

Set `ASSIGNITE_XSLOW=1` to add 1000 and 2000 sizes.
