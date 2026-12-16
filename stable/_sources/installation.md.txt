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

See the
[contributing guide](https://github.com/pawel002/assignite/blob/main/CONTRIBUTING.md)
for the development setup, tests, benchmarks and building this documentation.
