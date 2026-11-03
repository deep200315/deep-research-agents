"""Backfilled runs validate, and a backfilled study reproduces the live log's research calls."""

import asyncio
import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from runlog import Tokens
from runlog.core.validate import validate_run

from app.config import Settings
from app.core.backfill import backfill_smoke, backfill_study
from app.core.llm.budget import CallBudget, Ledger, LedgerEntry
from app.core.llm.models import ModelFactory
from app.core.research_service import ResearchService
from app.core.run_store import RunStore
from app.core.study.judge import Judge
from app.core.study_service import EXPERIMENT, StudyService
from app.core.tracing import Tracing
from app.db.session import Database
from tests.test_agents_fixtures import FakeTools
from tests.test_study_service import CORPUS, config, write_questions

pytestmark = pytest.mark.integration


def _lines(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def test_smoke_backfill_matches_the_ledger(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    at = datetime(2026, 11, 3, 11, 14, tzinfo=UTC)
    ledger = Ledger(
        calls_used=2,
        entries=[
            LedgerEntry(at=at, purpose="lead", model="gpt-4o", status=200),
            LedgerEntry(at=at + timedelta(seconds=15), purpose="judge", model="m2", status=200),
        ],
    )
    run_dir = backfill_smoke(
        settings,
        ledger,
        deployments={"lead": "gpt4o-dep", "judge": "judge-dep"},
        tokens={"lead": Tokens(input=14, output=1), "judge": Tokens(input=11, output=2)},
        replies={"lead": "ready", "judge": "ready"},
    )
    assert validate_run(run_dir).errors == []
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["started_at"].startswith("2026-11-03T11:14:00")
    assert (manifest["budget"]["ledger_before"], manifest["budget"]["ledger_after"]) == (0, 2)
    calls = _lines(run_dir / "calls.jsonl")
    assert [(c["role"], c["ledger_seq"], c["http_status"]) for c in calls] == [
        ("lead", 1, 200),
        ("judge", 2, 200),
    ]
    assert {n["field"] for n in manifest["nulls"]} >= {"calls.latency_ms", "calls.request_id"}


def test_study_backfill_reproduces_the_live_research_calls(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    models = ModelFactory(settings, CallBudget(0, settings.ledger_path))
    tracing = Tracing(settings)
    research = ResearchService(settings, FakeTools(), models, tracing)
    write_questions(settings)
    store = RunStore(Database(f"sqlite:///{tmp_path}/t.db"))
    study = StudyService(settings, research, Judge(models), CORPUS, store)
    report = asyncio.run(study.run(config(), fake=True, model="fake", judge_model="fake"))
    tracing.shutdown()

    live = settings.runs_dir / EXPERIMENT / report.run_id
    live_calls = [c for c in _lines(live / "calls.jsonl") if c["role"] != "judge"]
    shutil.move(live, tmp_path / "live")
    run_dir = backfill_study(
        settings, study.run_dir(report.run_id), settings.trace_path, ledger_calls=0
    )
    assert validate_run(run_dir).errors == []
    calls = _lines(run_dir / "calls.jsonl")

    def key(c: dict[str, object]) -> tuple[object, ...]:
        return (c["item_id"], c["arm"], c["role"], json.dumps(c["tokens"], sort_keys=True))

    assert sorted(map(key, calls)) == sorted(map(key, live_calls))
    items = _lines(run_dir / "items.jsonl")
    live_items = {(i["item_id"], i["arm"]): i for i in _lines(tmp_path / "live" / "items.jsonl")}
    for item in items:
        assert item["metrics"] == live_items[(item["item_id"], item["arm"])]["metrics"]
