"""Offline checks for community reports."""

import csv
import json
import subprocess

import pytest
from benchmarks._datasets import LAP, QAPLIB
from community import main, write_reports
from dashboard import comparison, render, validate
from suite import SAMPLES, cases


def report():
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
    for family, instance, solver in cases():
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


def test_reports(tmp_path):
    data = report()
    write_reports(tmp_path, data)
    html = render("alice-m4", json.loads((tmp_path / "report.json").read_text()))
    assert "&lt;cpu&gt;" in html and "<cpu>" not in html
    assert "1.00×" in html
    with (tmp_path / "summary.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == len(data["results"])
    markdown = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "Failed cases: 0" in markdown
    assert "Median µs" in markdown
    assert markdown.count("1000.000") == len(data["results"])


def test_compare_submissions(tmp_path, monkeypatch):
    monkeypatch.setattr("dashboard.SUBMISSIONS", tmp_path)
    data = report()
    (tmp_path / "alice-m4.json").write_text(json.dumps(data))
    for row in data["results"]:
        if row["instance"].isdecimal() and row["solver"] == "assignite":
            row["samples"] = [0.002] * SAMPLES
    (tmp_path / "sam-ryzen.json").write_text(json.dumps(data))
    table = comparison()
    assert "alice-m4" in table and "sam-ryzen" in table
    assert table.count("2000.00") == 1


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


def test_failed_case_preserves_other_results(tmp_path, monkeypatch, capsys):
    def worker(command, **kwargs):
        if command[-2:] == ["42", "assignite"]:
            raise subprocess.TimeoutExpired(command, 120)
        return json.dumps(dict(samples=[0.001] * SAMPLES, peak_bytes=1024, score=1, gap_pct=None))

    monkeypatch.setattr("community.download_all", set)
    monkeypatch.setattr("community.collect_environment", lambda: report()["environment"])
    monkeypatch.setattr("community.subprocess.check_output", worker)
    monkeypatch.setattr("community.OUTPUT", tmp_path)
    assert main() == 1
    assert "Failed lap 42 assignite" in capsys.readouterr().err
    assert "Failed lap 42 assignite" in (tmp_path / "errors.log").read_text()
    result = json.loads((tmp_path / "report.json").read_text())
    assert result["failures"] == 1
    assert len(result["results"]) == len(list(cases())) - 1
