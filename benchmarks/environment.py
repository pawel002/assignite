"""Collect machine and software details for benchmark reports."""

import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import psutil
from benchmarks._datasets import ROOT

SOURCE = ROOT.parent


def command(*args):
    try:
        return subprocess.check_output(args, text=True, cwd=SOURCE, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_model():
    fallback = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        return command("sysctl", "-n", "machdep.cpu.brand_string") or fallback

    cpuinfo = Path("/proc/cpuinfo")
    if sys.platform == "linux" and cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip() or fallback
    return fallback


def blas_info():
    # Load both libraries after the runner has set the thread limits.
    import numpy
    import scipy.linalg  # noqa: F401
    from threadpoolctl import threadpool_info

    dependencies = numpy.show_config(mode="dicts").get("Build Dependencies", {})
    fields = ("internal_api", "version", "num_threads")
    return {
        "numpy_blas": dependencies.get("blas", {}).get("name"),
        "blas": [
            {key: pool.get(key) for key in fields}
            for pool in threadpool_info()
            if pool["user_api"] == "blas"
        ],
    }


def collect_environment():
    compiler = command(os.environ.get("CXX", "c++"), "--version")
    return {
        "revision": command("git", "rev-parse", "HEAD"),
        "clean": command("git", "status", "--porcelain") == "",
        "utc": datetime.now(UTC).isoformat(),
        "cpu": cpu_model(),
        "architecture": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "physical_cores": psutil.cpu_count(logical=False),
        "ram_gib": round(psutil.virtual_memory().total / 2**30, 2),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "assignite": version("assignite"),
        "numpy": version("numpy"),
        "scipy": version("scipy"),
        "compiler_hint": compiler.splitlines()[0] if compiler else None,
        **blas_info(),
    }
