"""Flag broad timing regressions on the seeded CI cases."""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from suite import cases

THRESHOLD = 1.20


def timings(report):
    values = {
        (r["family"], r["instance"], r["solver"]): median(r["samples"]) for r in report["results"]
    }
    if report["failures"] or set(values) != set(cases(synthetic=True)):
        raise ValueError("Incomplete synthetic run")
    return values


def compare(base, candidate):
    before, after = timings(base), timings(candidate)
    ratios = defaultdict(list)
    for key in before:
        solver = key[2]
        if solver.startswith("assignite"):
            ratios[solver].append(after[key] / before[key])
    return {solver: median(samples) for solver, samples in ratios.items()}


def main():
    base, candidate = [json.loads(Path(path).read_text()) for path in sys.argv[1:]]
    lines = ["## Median runtime change across seeds", ""]
    for solver, ratio in compare(base, candidate).items():
        message = f"{solver} {ratio - 1:+.1%}"
        lines.append(f"- {message}")
        if ratio >= THRESHOLD:
            print(f"::warning::Possible performance regression for {message}")
    print(*lines, sep="\n")
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            print(*lines, sep="\n", file=summary)


if __name__ == "__main__":
    main()
