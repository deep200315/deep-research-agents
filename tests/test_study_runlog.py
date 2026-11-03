"""Every study run is a runlog experiment log (ENGINEERING.md §11): calls, items, summary, manifest,
and `runlog validate` passes on it, also when the run stops early."""

import asyncio
import json
from collections import Counter
from pathlib import Path
from typing import Any

import httpx2
import pytest
from runlog.core.validate import validate_run

from app.config import Settings
from app.core.llm.budget import CallBudget
from app.core.llm.models import ModelFactory
from app.core.research_service import ResearchService
from app.core.run_store import RunStore
from app.core.study.judge import Judge
from app.core.study_service import EXPERIMENT, StudyService
from app.core.tracing import Tracing
from app.db.session import Database
from app.schemas.research import Mode
from tests.test_agents_fixtures import FakeTools
from tests.test_study_service import (
    CORPUS,
    QUESTIONS,
    FakeResearcher,
    config,
    make_service,
    write_questions,
)

pytestmark = pytest.mark.integration

KEYS = {"gpt4o": "k" * 32, "deepseek": "d" * 32}  # made up; must never reach a log file
ENV = f"""\
AZURE_GPT4O_BASE_URL=https://gpt4o-res.example.net/openai/v1
AZURE_GPT4O_API_KEY={KEYS["gpt4o"]}
AZURE_GPT4O_DEPLOYMENT=gpt4o-dep
AZURE_DEEPSEEK_BASE_URL=https://deepseek-res.example.net/openai/v1
AZURE_DEEPSEEK_API_KEY={KEYS["deepseek"]}
AZURE_DEEPSEEK_DEPLOYMENT=deepseek-dep
"""


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _only_run(runs_dir: Path) -> Path:
    [run_dir] = (runs_dir / EXPERIMENT).iterdir()
    return run_dir


def test_fake_study_logs_every_agent_call(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    models = ModelFactory(settings, CallBudget(settings.hard_limit, settings.ledger_path))
    research = ResearchService(settings, FakeTools(), models, Tracing(settings, in_memory=True))
    write_questions(settings)
    store = RunStore(Database(f"sqlite:///{tmp_path}/t.db"))
    study = StudyService(settings, research, Judge(models), CORPUS, store)
    report = asyncio.run(study.run(config(), fake=True, model="fake", judge_model="fake"))

    run_dir = _only_run(settings.runs_dir)
    assert run_dir.name == report.run_id
    assert validate_run(run_dir).errors == []
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "succeeded"
    assert manifest["dataset"]["item_count"] == len(QUESTIONS)
    assert set(manifest["models"]) == {"lead", "subagent", "citation", "single", "judge"}

    calls = _lines(run_dir / "calls.jsonl")
    assert all(c["item_id"] and c["arm"] in ("single", "multi") and not c["real"] for c in calls)
    assert {c["role"] for c in calls} == {"lead", "subagent", "citation", "single", "judge"}
    assert all(c["ledger_seq"] is None for c in calls)
    items = _lines(run_dir / "items.jsonl")
    assert len(items) == len(QUESTIONS) * 2
    per_item = Counter((c["item_id"], c["arm"]) for c in calls)
    by_id = {c["call_id"]: c for c in calls}
    for item in items:
        assert item["n_calls"] == per_item[(item["item_id"], item["arm"])]
        if item["output"]:  # an empty answer is graded without a model call
            assert by_id[item["judge"]["call_id"]]["role"] == "judge"
        assert item["input"] and item["reference"]
    summary = json.loads((run_dir / "summary.json").read_text())
    assert {a["arm"] for a in summary["arms"]} == {"single", "multi"}
    assert any(d["arm"] == "multi" and d["baseline"] == "single" for d in summary["deltas"])


def _azure_service(tmp_path: Path, handler: Any, limit: int) -> tuple[StudyService, ModelFactory]:
    (tmp_path / ".env.azure").write_text(ENV)
    service, _, settings = make_service(
        tmp_path,
        FakeResearcher(),
        llm_provider="azure",
        azure_env_file=tmp_path / ".env.azure",
        hard_limit=limit,
        log_payloads=True,
    )
    models = ModelFactory(
        settings,
        CallBudget(settings.hard_limit, settings.ledger_path),
        transport=httpx2.MockTransport(handler),
    )
    return StudyService(settings, service.researcher, Judge(models), CORPUS, service.store), models


def _judge_reply(request: httpx2.Request) -> httpx2.Response:
    body = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "deepseek",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": '{"label": "correct", "reason": "ok"}'},
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 9, "total_tokens": 129},
    }
    return httpx2.Response(200, json=body, headers={"apim-request-id": "req-123"})


def test_real_calls_match_the_ledger_and_leak_nothing(tmp_path: Path) -> None:
    study, models = _azure_service(tmp_path, _judge_reply, limit=10)
    asyncio.run(study.run(config(), fake=False, model="m", judge_model="j"))

    run_dir = _only_run(study.settings.runs_dir)
    assert validate_run(run_dir, secrets=list(KEYS.values())).errors == []
    manifest = json.loads((run_dir / "manifest.json").read_text())
    calls = [c for c in _lines(run_dir / "calls.jsonl") if c["real"]]
    budget = manifest["budget"]
    assert len(calls) == budget["ledger_after"] - budget["ledger_before"]
    assert len(calls) == models.budget.status().calls_used
    assert sorted(c["ledger_seq"] for c in calls) == list(range(1, len(calls) + 1))
    for call in calls:
        assert (call["http_status"], call["request_id"]) == (200, "req-123")
        assert call["tokens"]["input"] == 120
        assert call["cost_usd"] is None and call["cost_null_reason"]
        assert (run_dir / call["payload_path"]).is_file()
    stored = "".join(p.read_text() for p in run_dir.rglob("*") if p.is_file())
    assert not any(key in stored for key in KEYS.values())
    assert "example.net" not in stored


def test_a_provider_stop_leaves_a_valid_failed_run(tmp_path: Path) -> None:
    def rate_limited(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(429, json={"error": {"code": "429", "message": "slow down"}})

    study, models = _azure_service(tmp_path, rate_limited, limit=10)
    with pytest.raises(Exception, match="429"):
        asyncio.run(study.run(config(concurrency=1), fake=False, model="m", judge_model="j"))

    run_dir = _only_run(study.settings.runs_dir)
    assert validate_run(run_dir, secrets=list(KEYS.values())).errors == []
    assert json.loads((run_dir / "manifest.json").read_text())["status"] == "failed"
    [call] = _lines(run_dir / "calls.jsonl")
    assert (call["http_status"], call["ledger_seq"]) == (429, 1)
    assert call["error_type"]
    assert models.budget.status().stopped_reason == "HTTP 429"


@pytest.mark.parametrize("mode", [Mode.SINGLE, Mode.MULTI])
def test_runs_dir_follows_the_data_dir(tmp_path: Path, mode: Mode) -> None:
    _, _, settings = make_service(tmp_path, FakeResearcher())
    assert settings.runs_dir == tmp_path / "runs"
