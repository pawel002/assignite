"""Orchestrate independent benchmark processes and write local reports."""

import argparse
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

OUTPUT = ROOT / "results" / "community"


def write_reports(output, report):
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    meta = report["environment"]
    lines = [
        f"# assignite {meta['assignite']} benchmarks",
        "",
        f"{meta['cpu']} · {meta['os']} · {meta['ram_gib']} GiB · {meta['revision']}",
        "",
        f"Failed cases: {report['failures']}",
        "",
        "| Family | Instance or seed | Solver | Median µs | Score | Gap % |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in report["results"]:
        micros = median(row["samples"]) * 1e6
        gap = "" if row["gap_pct"] is None else f"{row['gap_pct']:.3f}"
        lines.append(
            f"| {row['family']} | {row['instance']} | {row['solver']} "
            f"| {micros:.3f} | {row['score']} | {gap} |"
        )
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    print(f"Writing results to {OUTPUT}", flush=True)
    log = OUTPUT / "errors.log"

    with log.open("w", encoding="utf-8") as errors, redirect_stderr(errors):
        failures = run()

    if failures:
        print(log.read_text(encoding="utf-8"), file=sys.stderr)

    return int(bool(failures))


def run():
    for prefix in ("OPENBLAS", "MKL", "OMP", "BLIS", "NUMEXPR"):
        os.environ[prefix + "_NUM_THREADS"] = "1"

    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    # Set thread limits before the suite imports NumPy and SciPy.
    from suite import SCHEMA, cases

    report = dict(schema=SCHEMA, environment=collect_environment(), failures=0, results=[])
    missing = download_all()
    for family, instance, solver in cases():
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
    argparse.ArgumentParser(description=__doc__).parse_args()
    sys.exit(main())
