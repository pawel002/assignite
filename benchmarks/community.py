"""Orchestrate independent benchmark processes and write local reports."""

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import traceback
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median

from benchmarks._datasets import CACHE, LAP, QAPLIB, ROOT
from download import download
from suite import cases


def command(*args, cwd=ROOT):
    try:
        return subprocess.check_output(args, text=True, cwd=cwd, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment(source):
    import numpy
    import psutil
    import scipy.linalg  # noqa: F401 - load SciPy's BLAS before inspecting thread pools
    from threadpoolctl import threadpool_info

    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        cpu = command("sysctl", "-n", "machdep.cpu.brand_string") or cpu
    elif sys.platform == "linux" and Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    compiler = command(os.environ.get("CXX", "c++"), "--version")
    status = command("git", "status", "--porcelain", cwd=source)
    return {
        "revision": command("git", "rev-parse", "HEAD", cwd=source),
        "clean": status == "",
        "utc": datetime.now(UTC).isoformat(),
        "cpu": cpu,
        "architecture": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "physical_cores": psutil.cpu_count(logical=False),
        "ram_gib": round(psutil.virtual_memory().total / 2**30, 2),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "assignite": version("assignite"),
        "numpy": numpy.__version__,
        "scipy": version("scipy"),
        "compiler_hint": compiler.splitlines()[0] if compiler else None,
        "numpy_blas": numpy.show_config(mode="dicts")
        .get("Build Dependencies", {})
        .get("blas", {})
        .get("name"),
        "blas": [
            {k: pool.get(k) for k in ("internal_api", "version", "num_threads")}
            for pool in threadpool_info()
            if pool["user_api"] == "blas"
        ],
    }


def write_reports(output, report):
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    meta = report["environment"]
    lines = [
        "# Assignment benchmarks",
        "",
        f"{meta['cpu']} · {meta['os']} · {meta['ram_gib']} GiB · {meta['revision']}",
        "",
        f"Failed cases: {report['failures']}",
        "",
        "| Family | Instance or seed | Solver | Median µs | Peak MiB | Score | Gap % |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["family", "instance_or_seed", "solver", "median_us", "peak_mib", "score", "gap_pct"]
        )
        for row in report["results"]:
            gap = row["gap_pct"]
            values = [
                row["family"],
                row["instance"],
                row["solver"],
                f"{median(row['samples']) * 1e6:.3f}",
                f"{row['peak_bytes'] / 2**20:.2f}",
                str(row["score"]),
                "" if gap is None else f"{gap:.3f}",
            ]
            writer.writerow(values)
            lines.append("| " + " | ".join(values) + " |")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--source", type=Path, default=ROOT.parent)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "community")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for prefix in ("OPENBLAS", "MKL", "OMP", "BLIS", "NUMEXPR"):
        os.environ[prefix + "_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    report = dict(schema=1, environment=environment(args.source), failures=0, results=[])
    missing = set()
    if not args.synthetic:
        CACHE.mkdir(parents=True, exist_ok=True)
        for family, group in [("lap", LAP), ("qap", QAPLIB)]:
            for name, spec in group["instances"].items():
                try:
                    print(name, download(family, name, spec), flush=True)
                except Exception:
                    print(f"Download failed for {name}", file=sys.stderr)
                    traceback.print_exc()
                    missing.add(name)
    for family, instance, solver in cases(args.synthetic):
        if instance in missing:
            report["failures"] += 1
            continue
        print(family, instance, solver, flush=True)
        try:
            raw = subprocess.check_output(
                [sys.executable, ROOT / "suite.py", family, instance, solver], timeout=120
            )
            report["results"].append(
                dict(family=family, instance=instance, solver=solver, **json.loads(raw))
            )
        except (subprocess.SubprocessError, ValueError, OSError):
            print(f"Failed {family} {instance} {solver}", file=sys.stderr)
            traceback.print_exc()
            report["failures"] += 1
    write_reports(args.output, report)
    return int(bool(report["failures"]))


if __name__ == "__main__":
    sys.exit(main())
