"""Offline checks for community reports and the regression job."""

import csv
import json
import subprocess
import sys
from copy import deepcopy

import numpy as np
import pytest
from benchmarks._datasets import LAP, QAPLIB
from benchmarks.common import SEEDS
from benchmarks.optimize_lap import LapSeeded
from benchmarks.optimize_qap import QapSeeded
from community import main, write_reports
from compare import compare
from dashboard import render, validate
from suite import SAMPLES, cases


def report(synthetic=False):
    meta = dict(
        cpu="<cpu>",
        os="OS",
        architecture="arm64",
        python="3.13",
        assignite="1",
        numpy="2",
        scipy="1",
        utc="2026-01-01T00:00:00Z",
        revision="a" * 40,
        clean=True,
        ram_gib=16,
    )
    results = []
    for family, instance, solver in cases(synthetic):
        score = 1
        gap = None
        if not instance.isdecimal():
            group = LAP if family == "lap" else QAPLIB
            score = group["instances"][instance]["optimum"]
            if family == "qap":
                gap = 0
        results.append(
            dict(
                family=family,
                instance=instance,
                solver=solver,
                samples=[0.001] * SAMPLES,
                iterations=10,
                peak_bytes=1024,
                score=score,
                gap_pct=gap,
            )
        )
    return dict(schema=1, environment=meta, failures=0, results=results)


@pytest.mark.parametrize("seed", SEEDS)
def test_equal_inputs(seed):
    a, b = LapSeeded(), LapSeeded()
    a.setup("assignite", "uniform", seed)
    b.setup("scipy", "uniform", seed)
    np.testing.assert_array_equal(a.cost_matrix, b.cost_matrix)
    c, d = QapSeeded(), QapSeeded()
    c.setup("assignite-aa", "qaplib-like", seed)
    d.setup("scipy-faq", "qaplib-like", seed)
    np.testing.assert_array_equal(c.A, d.A)
    np.testing.assert_array_equal(c.B, d.B)
    assert c.track_score() == c.track_score()


def test_reports(tmp_path):
    data = report()
    write_reports(tmp_path, data)
    html = render(json.loads((tmp_path / "report.json").read_text()))
    assert "&lt;cpu&gt;" in html and "<cpu>" not in html
    assert "1.00×" in html
    with (tmp_path / "summary.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == len(data["results"])
    markdown = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "Failed cases: 0" in markdown
    assert "Median µs" in markdown
    assert markdown.count("1000.000") == len(data["results"])


@pytest.mark.parametrize(
    "field,value",
    [("samples", [float("nan")] * SAMPLES), ("peak_bytes", 0), ("gap_pct", 1), ("score", -1)],
)
def test_bad_row(field, value):
    data = report()
    data["results"][-1][field] = value
    with pytest.raises(ValueError):
        validate(data)


def test_missing_duplicate_and_dirty():
    data = report()
    row = data["results"].pop()
    with pytest.raises(ValueError, match="Missing"):
        validate(data)
    data["results"].extend([row, row])
    with pytest.raises(ValueError, match="duplicate"):
        validate(data)
    data["results"].pop()
    data["environment"]["clean"] = False
    with pytest.raises(ValueError, match="clean"):
        validate(data)


def test_regression_uses_paired_medians():
    base = report(True)
    candidate = deepcopy(base)
    candidate["results"][0]["samples"] = [0.01] * SAMPLES
    assert compare(base, candidate)["assignite"] == 1
    candidate["results"][2]["samples"] = [0.0015] * SAMPLES
    assert compare(base, candidate)["assignite"] == pytest.approx(1.5)
    candidate["results"].pop()
    with pytest.raises(ValueError):
        compare(base, candidate)


def test_failed_case_preserves_other_results(tmp_path, monkeypatch, capsys):
    def worker(command, **kwargs):
        if command[-1] == "assignite":
            raise subprocess.TimeoutExpired(command, 120)
        row = report(True)["results"][1]
        return json.dumps(
            {
                key: value
                for key, value in row.items()
                if key not in ("family", "instance", "solver")
            }
        )

    monkeypatch.setattr("community.collect_environment", lambda: report()["environment"])
    monkeypatch.setattr("community.subprocess.check_output", worker)
    monkeypatch.setattr("community.OUTPUT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["community.py", "--synthetic"])
    assert main() == 1
    assert "Failed lap 42 assignite" in capsys.readouterr().err
    assert "Failed lap 42 assignite" in (tmp_path / "errors.log").read_text()
    result = json.loads((tmp_path / "report.json").read_text())
    assert result["failures"] == len(SEEDS)
    assert len(result["results"]) == len(list(cases(True))) - len(SEEDS)
