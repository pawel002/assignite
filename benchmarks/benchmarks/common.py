"""Airspeed Velocity benchmark utilities."""

import os

SEEDS = [42, 1234, 2026]
WORKERS = [1, 2, 4, 8]


class Benchmark:
    """Base class with sensible options."""


def is_xslow():
    """Whether to run the slow, large-size benchmarks (ASSIGNITE_XSLOW=1)."""
    try:
        return int(os.environ.get("ASSIGNITE_XSLOW", "0"))
    except ValueError:
        return False


class safe_import:
    """Context manager that lets a benchmark module load even if an import
    fails, so one missing dependency does not break the whole suite.

    Set ASSIGNITE_ALLOW_BENCH_IMPORT_ERRORS=0 to make import errors fatal.
    """

    def __enter__(self):
        self.error = False
        return self

    def __exit__(self, type_, value, traceback):
        if type_ is not None:
            self.error = True
            allow = os.getenv("ASSIGNITE_ALLOW_BENCH_IMPORT_ERRORS", "1").lower()
            return allow not in ("0", "false") and issubclass(type_, ImportError)
