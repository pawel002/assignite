# Installation

```bash
pip install assignite
```

Prebuilt wheels are available for Python 3.13 and newer (including the
free-threaded builds) on Linux (x86-64 and ARM, glibc and musl), macOS (Apple
silicon) and Windows (x64). The only runtime dependency is NumPy.

## From source

Building needs a C++17 compiler; pip fetches the build tools
([meson-python](https://mesonpy.readthedocs.io) and pybind11) automatically:

```bash
pip install git+https://github.com/pawel002/assignite
```

## For development

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/pawel002/assignite
cd assignite
uv sync --no-install-project   # build tools first
uv sync                        # then assignite itself, as an editable install
uv run pytest
```

The editable install rebuilds the C++ extensions on `import assignite`
whenever their sources change. To build this documentation:

```bash
uv run --group docs sphinx-build -W -b html docs docs/_build/html
```
