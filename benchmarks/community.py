"""Orchestrate independent benchmark processes and write local reports."""

import argparse
import csv
import json
import os
import subprocess
import sys
import traceback
from contextlib import redirect_stderr
from statistics import median

from benchmarks._datasets import ROOT
from download import download_all
from environment import collect_environment
from suite import cases
from tabulate import tabulate

OUTPUT = ROOT / "results" / "community"


def write_reports(output, report):
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    rows = [
        (
            row["family"],
            row["instance"],
            row["solver"],
            f"{median(row['samples']) * 1e6:.3f}",
            f"{row['peak_bytes'] / 2**20:.2f}",
            row["score"],
            "" if row["gap_pct"] is None else f"{row['gap_pct']:.3f}",
        )
        for row in report["results"]
    ]

    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["family", "instance_or_seed", "solver", "median_us", "peak_mib", "score", "gap_pct"]
        )
        writer.writerows(rows)

    headers = ["Family", "Instance or seed", "Solver", "Median µs", "Peak MiB", "Score", "Gap %"]
    table = tabulate(rows, headers=headers, tablefmt="github", disable_numparse=True)
    meta = report["environment"]
    summary = f"""# Assignment benchmarks

{meta["cpu"]} · {meta["os"]} · {meta["ram_gib"]} GiB · {meta["revision"]}

Failed cases: {report["failures"]}

{table}
"""
    (output / "summary.md").write_text(summary, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    print(f"Writing results to {OUTPUT}", flush=True)
    log = OUTPUT / "errors.log"

    with log.open("w", encoding="utf-8") as errors, redirect_stderr(errors):
        failures = run(args.synthetic)

    if failures:
        print(log.read_text(encoding="utf-8"), file=sys.stderr)

    return int(bool(failures))


def run(synthetic):
    for prefix in ("OPENBLAS", "MKL", "OMP", "BLIS", "NUMEXPR"):
        os.environ[prefix + "_NUM_THREADS"] = "1"

    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    report = dict(schema=1, environment=collect_environment(), failures=0, results=[])
    missing = set() if synthetic else download_all()
    for family, instance, solver in cases(synthetic):
        if instance in missing:
            report["failures"] += 1
            continue
        print(family, instance, solver, flush=True)
        try:
            raw = subprocess.check_output(
                [sys.executable, ROOT / "suite.py", family, instance, solver],
                stderr=sys.stderr,
                timeout=120,
            )
            report["results"].append(
                dict(family=family, instance=instance, solver=solver, **json.loads(raw))
            )
        except (subprocess.SubprocessError, ValueError, OSError):
            print(f"Failed {family} {instance} {solver}", file=sys.stderr)
            traceback.print_exc()
            report["failures"] += 1
    write_reports(OUTPUT, report)
    return report["failures"]


if __name__ == "__main__":
    sys.exit(main())
