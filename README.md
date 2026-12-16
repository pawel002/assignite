# Assignite

Assignment problem solvers implemented in C++, exposed to Python.
Built with [Meson](https://mesonbuild.com) via
[meson-python](https://mesonpy.readthedocs.io).

## Layout

```
.
├── pyproject.toml
├── meson.build
├── assignite/
│   ├── meson.build
│   ├── __init__.py               # public API
│   ├── _assignment.py            # linear_sum_assignment: validation, docstrings
│   ├── _qap.py                   # quadratic_assignment: FAQ, alternating, brute force, B&B
│   ├── _assignment_cpp.cpp       # pybind11 bindings
│   ├── _assignment_core/         # C++ solvers (header-only, no Python dependency)
│   │   ├── lap_solver.h          # linear sum assignment solver
│   │   ├── qap.h                 # quadratic assignment kernels
│   │   └── simd.h                # portable fixed-width vector type
│   └── tests/
│       ├── meson.build
│       ├── __init__.py
│       ├── test_assignment.py
│       └── test_qap.py
└── benchmarks/                   # asv benchmarks
    ├── asv.conf.json
    └── benchmarks/
        ├── common.py
        ├── optimize_assignment.py
        └── optimize_qap.py
```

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
