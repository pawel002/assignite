"""Offline checks for community reports."""

import json
import subprocess
from types import SimpleNamespace

import pytest
from benchmarks._datasets import FAMILIES
from community import main, write_reports
from dashboard import add_results, render, validate
from suite import SAMPLES, SCHEMA, cases


def report():
    meta = dict(
        cpu="<cpu>",
        os="OS",
        architecture="arm64",
        python="3.13",
        assignite="1",
        numpy="2",
        scipy="1",
        lapx="1",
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
            score = FAMILIES[family]["instances"][instance]["optimum"]
            if family == "qap":
                gap = 0
        results.append(
            dict(
                family=family,
                instance=instance,
                solver=solver,
                samples=[0.001] * SAMPLES,
                iterations=10,
                score=score,
                gap_pct=gap,
            )
        )
    return dict(schema=SCHEMA, environment=meta, failures=0, results=results)


def test_reports(tmp_path):
    data = report()
    validate(data)
    write_reports(tmp_path, data)
    html = render("alice-m4", json.loads((tmp_path / "report.json").read_text()))
    assert "&lt;cpu&gt;" in html and "<cpu>" not in html
    assert "1.00×" in html
    assert "MiB" not in html
    assert not (tmp_path / "summary.csv").exists()
    markdown = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert f"assignite {data['environment']['assignite']}" in markdown
    assert "Failed cases: 0" in markdown
    assert "Median µs" in markdown and "MiB" not in markdown
    assert markdown.count("1000.000") == len(data["results"])


def dashboard_html(release):
    app = SimpleNamespace(config=SimpleNamespace(release=release))
    context = {"body": ""}
    add_results(app, "benchmarks", None, context, None)
    return context["body"]


def test_version_groups(tmp_path, monkeypatch):
    monkeypatch.setattr("dashboard.SUBMISSIONS", tmp_path)
    for name, version in [("a", "0.9.0"), ("b", "0.10.0"), ("c", "0.10.0"), ("d", None)]:
        data = report()
        data["environment"].update(assignite=version, revision=name * 40)
        (tmp_path / f"{name}.json").write_text(json.dumps(data))

    html = dashboard_html("0.10.0")
    assert html.count("0.10.0 · Current version") == 1
    assert html.index("0.10.0") < html.index("0.9.0 · Historical") < html.index("Unknown version")
    assert "bbbbbbbb</summary>" in html and "cccccccc</summary>" in html


def test_historical_report_renders_without_current_validation(tmp_path, monkeypatch):
    monkeypatch.setattr("dashboard.SUBMISSIONS", tmp_path)
    old = report()
    old["schema"] = 1
    old["results"] = [dict(old["results"][0], instance="retired", samples=[0.002])]
    (tmp_path / "historic.json").write_text(json.dumps(old))

    html = dashboard_html("2.0.0")
    assert "2.0.0 · Current version</h2><p>No reports" in html
    assert "1 · Historical" in html
    assert "retired" in html and "2000.00" in html
    with pytest.raises(ValueError, match="schema"):
        validate(old)


@pytest.mark.parametrize("timing", [0, -1, float("nan"), float("inf")])
def test_bad_timing(timing):
    data = report()
    data["results"][0]["samples"][0] = timing
    with pytest.raises(ValueError, match="timing"):
        validate(data)


@pytest.mark.parametrize(
    "family,seeded",
    [("lap", True), ("lap", False), ("lap_sparse", True), ("lap_sparse", False), ("qap", False)],
)
def test_wrong_objective(family, seeded):
    data = report()
    row = next(
        r for r in data["results"] if r["family"] == family and r["instance"].isdecimal() == seeded
    )
    row["score"] += 1
    with pytest.raises(ValueError, match="score|gap"):
        validate(data)


def test_missing_and_duplicate():
    data = report()
    row = data["results"].pop()
    with pytest.raises(ValueError, match="Missing"):
        validate(data)
    data["results"].extend([row, row])
    with pytest.raises(ValueError, match="duplicate"):
        validate(data)


def test_failed_case_preserves_other_results(tmp_path, monkeypatch, capsys):
    failed = next(cases())

    def worker(command, **kwargs):
        if tuple(command[-3:]) == failed:
            raise subprocess.TimeoutExpired(command, 120)
        return json.dumps(dict(samples=[0.001] * SAMPLES, score=1, gap_pct=None))

    monkeypatch.setattr("community.download_all", set)
    monkeypatch.setattr("community.collect_environment", lambda: report()["environment"])
    monkeypatch.setattr("community.subprocess.check_output", worker)
    monkeypatch.setattr("community.OUTPUT", tmp_path)
    assert main() == 1
    message = "Failed " + " ".join(failed)
    assert message in capsys.readouterr().err
    assert message in (tmp_path / "errors.log").read_text()
    result = json.loads((tmp_path / "report.json").read_text())
    assert result["failures"] == 1
    assert len(result["results"]) == len(list(cases())) - 1
