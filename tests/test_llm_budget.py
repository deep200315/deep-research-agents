import asyncio
import json
from pathlib import Path

import httpx2
import pytest

from app.config import Settings
from app.core.llm.budget import BudgetExceededError, CallBudget, ProviderStoppedError
from app.core.llm.models import BudgetedTransport, ModelFactory, Role

pytestmark = pytest.mark.unit


def _ok(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, json={"ok": True})


def test_zero_limit_refuses_before_sending(tmp_path: Path) -> None:
    sent: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return _ok(request)

    budget = CallBudget(0, tmp_path / "ledger.json")
    transport = BudgetedTransport(budget, "lead", "m", inner=httpx2.MockTransport(handler))

    async def call() -> None:
        async with httpx2.AsyncClient(transport=transport) as client:
            await client.post("http://llm.invalid/v1/chat/completions", json={})

    with pytest.raises(BudgetExceededError):
        asyncio.run(call())
    assert sent == []
    assert budget.status().calls_used == 0


def test_limit_counts_every_request_and_survives_restart(tmp_path: Path) -> None:
    path = tmp_path / "ledger.json"
    budget = CallBudget(2, path)
    assert budget.reserve("lead", "m") == 0
    budget.record_status(0, 200)
    assert CallBudget(2, path).reserve("judge", "m") == 1
    with pytest.raises(BudgetExceededError):
        CallBudget(2, path).reserve("lead", "m")
    ledger = json.loads(path.read_text())
    assert ledger["calls_used"] == 2
    assert [e["purpose"] for e in ledger["entries"]] == ["lead", "judge"]


@pytest.mark.parametrize("status", [401, 403, 429])
def test_stop_status_stops_for_good(tmp_path: Path, status: int) -> None:
    budget = CallBudget(10, tmp_path / "ledger.json")
    index = budget.reserve("lead", "m")
    with pytest.raises(ProviderStoppedError):
        budget.record_status(index, status)
    with pytest.raises(ProviderStoppedError):
        budget.reserve("lead", "m")
    assert budget.status().stopped_reason == f"HTTP {status}"


def test_factory_gives_fakes_by_default(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    factory = ModelFactory(settings, CallBudget(settings.hard_limit, settings.ledger_path))
    assert factory.fake
    assert factory.model_name(Role.LEAD) == "fake-lead"
    assert settings.hard_limit == 0


def test_real_provider_needs_base_url() -> None:
    with pytest.raises(ValueError, match="DRA_LLM_BASE_URL"):
        Settings(llm_provider="openai")


def test_cost_uses_configured_prices(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, usd_per_m_input=0.5, usd_per_m_output=2.0)
    factory = ModelFactory(settings, CallBudget(0, settings.ledger_path))
    usage = factory.usage(requests=1, tool_calls=0, input_tokens=1_000_000, output_tokens=500_000)
    assert usage.cost_usd == pytest.approx(1.5)
    assert usage.total_tokens == 1_500_000
