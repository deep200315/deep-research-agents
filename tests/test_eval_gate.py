"""The eval gate: it passes on the committed results and bites when they are changed."""

import json
import shutil
from pathlib import Path

import pytest

from app.config import ROOT
from app.core.evals.gate import (
    Bound,
    Thresholds,
    check_bounds,
    differences,
    gate,
    metric,
    rescore,
)
from app.schemas.study import StudyReport

STUDY = "3eb86321-4c31-4204-8bd2-ccfcbb97dc1f"
REPORT = StudyReport.model_validate_json(
    (ROOT / "results" / "study-reports" / STUDY / "report.json").read_text()
)


@pytest.mark.unit
def test_metric_paths() -> None:
    assert metric(REPORT, "comparison.strong.accuracy_delta") == pytest.approx(-0.28125)
    assert metric(REPORT, "comparison.independent.accuracy_delta_ci.low") == pytest.approx(1 / 34)
    assert metric(REPORT, "arm.multi.independent.accuracy") == pytest.approx(20 / 34)
    with pytest.raises(ValueError, match="unknown metric path"):
        metric(REPORT, "summary.all.accuracy")


@pytest.mark.unit
def test_bounds_fail_outside_and_on_missing_values() -> None:
    bounds = [
        Bound(metric="comparison.all.token_ratio", min=1.0, max=2.0, why="in range"),
        Bound(metric="comparison.all.token_ratio", max=1.5, why="too high"),
        Bound(metric="comparison.all.cost_ratio", min=0.0, why="unpriced: None fails"),
    ]
    assert [c.ok for c in check_bounds(REPORT, bounds, "t")] == [True, False, False]


@pytest.mark.unit
def test_differences_ignore_wall_clock_and_respect_tolerance() -> None:
    assert (
        differences({"latency_s_mean": 1.0, "a": 1.0}, {"latency_s_mean": 9.0, "a": 1.0}, 0) == []
    )
    assert differences({"a": 1.0}, {"a": 1.0 + 1e-12}, 1e-9) == []
    assert differences({"a": [1, 2]}, {"a": [1]}, 0) == [".a: 2 items expected, 1 found"]
    assert differences({"fake": False}, {"fake": True}, 0) == [".fake: False != True"]


def _copy_committed(dest: Path) -> None:
    for rel in (
        f"results/single-vs-multi/{STUDY}",
        f"results/study-reports/{STUDY}",
        "data/study/questions",
    ):
        shutil.copytree(ROOT / rel, dest / rel)


@pytest.mark.integration
def test_rescore_catches_a_changed_verdict(tmp_path: Path) -> None:
    _copy_committed(tmp_path)
    items = tmp_path / "results" / "single-vs-multi" / STUDY / "items.jsonl"
    lines = items.read_text().splitlines()
    first = json.loads(lines[0])
    flipped = "incorrect" if first["judge"]["verdict"] == "correct" else "correct"
    first["judge"]["verdict"] = flipped
    first["metrics"]["correct"] = flipped == "correct"
    items.write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n")
    committed, rebuilt = rescore(STUDY, tmp_path)
    found = differences(
        json.loads(committed.model_dump_json()), json.loads(rebuilt.model_dump_json()), 1e-9
    )
    assert any("accuracy" in d for d in found)


@pytest.mark.integration
def test_the_gate_passes_on_the_committed_results() -> None:
    checks = gate(Thresholds.load(ROOT / "evals" / "thresholds.yaml"))
    assert [c.name for c in checks if not c.ok] == []
    assert any(c.name == "fixture: report = expected" for c in checks)
