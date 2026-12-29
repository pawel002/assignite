"""Validate community submissions and render them on the Sphinx benchmarks page."""

import argparse
import json
import math
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import median

from benchmarks._datasets import FAMILIES, QAPLIB, ROOT
from packaging.version import InvalidVersion, Version
from suite import SAMPLES, SCHEMA, cases

SUBMISSIONS = ROOT / "submissions"


def validate(report):
    """Check a new submission against the current benchmark suite."""
    if report["schema"] != SCHEMA or report["failures"]:
        raise ValueError(f"Expected a complete schema {SCHEMA} run")

    results = report["results"]
    keys = [(r["family"], r["instance"], r["solver"]) for r in results]
    if sorted(keys) != sorted(cases()):
        raise ValueError("Missing, duplicate or unexpected benchmark cases")

    scores = {}
    for row in results:
        family, instance = row["family"], row["instance"]
        samples = row["samples"]
        if len(samples) != SAMPLES or any(not math.isfinite(x) or x <= 0 for x in samples):
            raise ValueError(f"Invalid timing for {instance}")

        score, gap = row["score"], row["gap_pct"]
        if not math.isfinite(score):
            raise ValueError(f"Invalid score for {instance}")
        if family != "qap":
            reference = scores.setdefault((family, instance), score)
            if instance in FAMILIES[family]["instances"]:
                reference = FAMILIES[family]["instances"][instance]["optimum"]
            if not math.isclose(score, reference, rel_tol=1e-12):
                raise ValueError(f"Wrong {family} score for {instance}")

        if family == "qap" and instance in QAPLIB["instances"]:
            optimum = QAPLIB["instances"][instance]["optimum"]
            expected = 100 * (score - optimum) / optimum
            if gap is None or expected < 0 or not math.isclose(gap, expected):
                raise ValueError(f"Invalid gap for {instance}")
        elif gap is not None:
            raise ValueError(f"Unexpected gap for {instance}")


def render(name, report):
    meta = report.get("environment", {})
    revision = str(meta.get("revision") or "unknown")[:8]
    title = f"{name} · {meta.get('cpu', '?')} · {meta.get('os', '?')} · {revision}"
    packages = ("python", "numpy", "scipy", "lapx")
    versions = " · ".join(f"{k} {meta[k]}" for k in packages if k in meta)
    html = [
        f"<details><summary>{escape(title)}</summary><p>{escape(versions)}</p>",
        '<div style="overflow-x:auto"><table class="table"><thead><tr>',
        "<th>Case</th><th>Solver</th><th>µs</th><th>Speedup</th>",
        "<th>Score</th><th>Gap</th></tr></thead><tbody>",
    ]
    baselines = {
        (r["family"], r["instance"]): median(r["samples"])
        for r in report["results"]
        if r["solver"].startswith("scipy")
    }
    for row in report["results"]:
        family, instance = row["family"], row["instance"]
        seconds = median(row["samples"])
        baseline = baselines.get((family, instance))
        gap = row["gap_pct"]
        cells = [
            f"{family.upper()} {instance}",
            row["solver"],
            f"{seconds * 1e6:.2f}",
            "—" if baseline is None else f"{baseline / seconds:.2f}×",
            f"{row['score']:.8g}",
            "—" if gap is None else f"{gap:.2f}%",
        ]
        html.append("<tr>" + "".join(f"<td>{escape(c)}</td>" for c in cells) + "</tr>")
    return "".join(html) + "</tbody></table></div></details>"


def add_results(app, pagename, templatename, context, doctree):
    if pagename != "benchmarks":
        return

    current = Version(app.config.release)
    groups = defaultdict(list)
    for path in sorted(SUBMISSIONS.glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        try:
            version = Version(report.get("environment", {}).get("assignite", ""))
        except (InvalidVersion, TypeError):
            version = None
        groups[version].append(render(path.stem, report))

    unknown = groups.pop(None, [])
    for version in sorted(set(groups) | {current}, reverse=True):
        label = "Current version" if version == current else "Historical"
        if version > current:
            label = "Newer than this documentation"
        context["body"] += f"<h2>assignite {version} · {label}</h2>"
        context["body"] += "".join(groups[version]) or "<p>No reports for this version yet.</p>"
    if unknown:
        context["body"] += "<h2>Unknown version</h2>" + "".join(unknown)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate new community reports.")
    parser.add_argument("reports", nargs="+", type=Path)
    for path in parser.parse_args().reports:
        try:
            validate(json.loads(path.read_text(encoding="utf-8")))
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            parser.error(f"{path}: {exc}")
        print(f"Validated {path}")
