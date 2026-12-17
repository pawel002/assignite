"""Validate community submissions and render them on the Sphinx benchmarks page."""

import json
import math
import re
from html import escape
from statistics import median

from benchmarks._datasets import LAP, QAPLIB, ROOT
from suite import SAMPLES, cases

SUBMISSIONS = ROOT / "submissions"


def validate(report):
    if report["schema"] != 1 or report["failures"] != 0:
        raise ValueError("Expected a complete schema 1 run")
    meta = report["environment"]
    if meta["clean"] is not True or not re.fullmatch("[0-9a-f]{40}", meta["revision"]):
        raise ValueError("Run from a clean checkout before submitting")
    for field in ("cpu", "os", "architecture", "python", "assignite", "numpy", "scipy", "utc"):
        if not isinstance(meta[field], str) or not meta[field].strip():
            raise ValueError(f"Missing {field}")
    if not math.isfinite(meta["ram_gib"]) or meta["ram_gib"] <= 0:
        raise ValueError("Invalid memory size")

    remaining = set(cases())
    scores = {}
    for row in report["results"]:
        key = family, instance, solver = row["family"], row["instance"], row["solver"]
        if key not in remaining:
            raise ValueError(f"Unexpected or duplicate case {key}")
        remaining.remove(key)
        samples = row["samples"]
        if len(samples) != SAMPLES or any(not math.isfinite(x) or x <= 0 for x in samples):
            raise ValueError(f"Invalid timing for {key}")
        for field in ("iterations", "peak_bytes"):
            if type(row[field]) is not int or row[field] <= 0:
                raise ValueError(f"Invalid {field} for {key}")
        score = row["score"]
        if not math.isfinite(score):
            raise ValueError(f"Invalid score for {key}")
        gap = row["gap_pct"]
        if family == "lap":
            reference = (
                scores.setdefault(instance, score)
                if instance.isdecimal()
                else LAP["instances"][instance]["optimum"]
            )
            if not math.isclose(score, reference, rel_tol=1e-12):
                raise ValueError(f"Wrong LAP score for {key}")
        if family == "qap" and not instance.isdecimal():
            optimum = QAPLIB["instances"][instance]["optimum"]
            if score < optimum or not math.isclose(gap, 100 * (score - optimum) / optimum):
                raise ValueError(f"Invalid gap for {key}")
        elif gap is not None:
            raise ValueError(f"Unexpected gap for {key}")
    if remaining:
        raise ValueError(f"Missing {len(remaining)} cases")


def render(name, report):
    meta = report["environment"]
    title = (
        f"{name} · {meta['cpu']} · {meta['os']} · {meta['ram_gib']} GiB · {meta['revision'][:8]}"
    )
    versions = " · ".join(f"{key} {meta[key]}" for key in ("python", "assignite", "numpy", "scipy"))
    html = [
        f"<details><summary>{escape(title)}</summary><p>{escape(versions)}</p>",
        '<div style="overflow-x:auto"><table class="table"><thead><tr>',
        "<th>Case</th><th>Solver</th><th>µs</th><th>Speedup</th><th>MiB</th>",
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
        ratio = baselines[family, instance] / seconds
        gap = row["gap_pct"]
        cells = [
            f"{family.upper()} {instance}",
            row["solver"],
            f"{seconds * 1e6:.2f}",
            f"{ratio:.2f}×",
            f"{row['peak_bytes'] / 2**20:.1f}",
            f"{row['score']:.8g}",
            "—" if gap is None else f"{gap:.2f}%",
        ]
        html.append("<tr>" + "".join(f"<td>{escape(c)}</td>" for c in cells) + "</tr>")
    return "".join(html) + "</tbody></table></div></details>"


def submissions():
    for path in sorted(SUBMISSIONS.glob("*.json")):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            validate(report)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid submission {path.name}: {exc}") from exc
        yield path.stem, report


def add_results(app, pagename, templatename, context, doctree):
    if pagename == "benchmarks":
        tables = "".join(render(name, report) for name, report in submissions())
        context["body"] += tables or "<p>No community results yet.</p>"


def comparison():
    """Compare median solver times across community submissions."""
    from tabulate import tabulate

    rows = []
    for name, report in submissions():
        meta = report["environment"]
        row = [name, meta["cpu"], meta["revision"][:8]]
        for solver in ("assignite", "assignite-faq", "assignite-aa"):
            timings = [
                median(r["samples"])
                for r in report["results"]
                if r["instance"].isdecimal() and r["solver"] == solver
            ]
            row.append(median(timings) * 1e6)
        rows.append(row)
    headers = ["Submission", "CPU", "Commit", "LAP µs", "FAQ µs", "AA µs"]
    return tabulate(rows, headers=headers, floatfmt=".2f") if rows else "No community results yet."


if __name__ == "__main__":
    print(comparison())
