# Assignite

Assignment problem solvers implemented in C++, exposed to Python.
Built with [Meson](https://mesonbuild.com) via
[meson-python](https://mesonpy.readthedocs.io).

## Layout

```
.
├── pyproject.toml
├── meson.build
└── assignite/
    ├── meson.build
    ├── __init__.py               # public API
    ├── _assignment.py            # Python interface: validation, docstrings
    ├── _assignment_cpp.cpp       # pybind11 bindings
    ├── _assignment_core/         # C++ solvers (no Python dependency)
    │   ├── assignment.h
    │   └── assignment.cpp
    └── tests/
        ├── meson.build
        ├── __init__.py
        └── test_assignment.py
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
