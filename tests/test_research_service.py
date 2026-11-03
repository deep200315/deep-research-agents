"""The research service: event order, streaming, the citation switch and the real-model refusal."""

import asyncio
import re
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from app.core.llm.budget import BudgetExceededError, CallBudget
from app.schemas.research import (
    ClaimChecked,
    Mode,
    ResearchEvent,
    RunFailed,
    RunFinished,
    SubagentFinished,
    SubagentStarted,
)
from tests.test_agents_fixtures import FakeTools, make_service

pytestmark = pytest.mark.integration

QUESTION = (
    "What is the periodicity of KYC updation for high risk customers and what cooling-off "
    "period applies to digital loans?"
)


async def _collect(stream: AsyncIterator[ResearchEvent]) -> list[ResearchEvent]:
    return [event async for event in stream]


def test_stream_emits_events_in_order(tmp_path: Path) -> None:
    service, _, _, _ = make_service(tmp_path, FakeTools(barrier=3))
    events = asyncio.run(_collect(service.stream(QUESTION, Mode.MULTI)))

    kinds = [e.kind for e in events]
    assert kinds[:2] == ["run_started", "plan"]
    assert kinds[-1] == "run_finished"
    started = [i for i, e in enumerate(events) if isinstance(e, SubagentStarted)]
    finished = [i for i, e in enumerate(events) if isinstance(e, SubagentFinished)]
    tool_calls = [i for i, k in enumerate(kinds) if k == "tool_call"]
    drafted = kinds.index("answer_drafted")
    checked = [i for i, e in enumerate(events) if isinstance(e, ClaimChecked)]
    assert len(started) == len(finished) == 3
    assert max(started) < min(tool_calls) and max(started) < min(finished)
    assert max(finished) < drafted < min(checked) < len(events) - 1
    assert [e.t for e in events] == sorted(e.t for e in events)

    final = events[-1]
    assert isinstance(final, RunFinished)
    result = final.result
    # Hyphenated: runlog redacts a bare 32-hex string as a possible Azure key.
    assert re.fullmatch(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", result.run_id)
    assert result.trace_id and re.fullmatch(r"[0-9a-f]{32}", result.trace_id)
    assert result.model == "fake-lead" and result.fake
    assert len(checked) == len(result.checks) == len(result.draft_claims)
    assert all(e.run_id == result.run_id for e in events)


def test_citation_check_can_be_switched_off(tmp_path: Path) -> None:
    service, models, tracing, _ = make_service(tmp_path, citation_check=False)
    result = asyncio.run(service.run(QUESTION, Mode.SINGLE))
    assert result.checks == [] and result.claims == result.draft_claims and result.claims
    assert result.supported_rate is None
    assert "citation" not in {name for _, name, _ in models.calls}
    assert tracing.memory is not None
    assert "citation.check" not in {s.name for s in tracing.memory.get_finished_spans()}


@pytest.mark.parametrize("mode", [Mode.MULTI, Mode.SINGLE])
def test_real_model_path_refuses_at_hard_limit_zero(tmp_path: Path, mode: Mode) -> None:
    service, _, _, tools = make_service(
        tmp_path,
        llm_provider="openai",
        llm_base_url="http://127.0.0.1:9/v1",
        hard_limit=0,
    )
    assert not service.models.fake
    with pytest.raises(BudgetExceededError):
        asyncio.run(service.run(QUESTION, mode))
    status = CallBudget(0, service.settings.ledger_path).status()
    assert status.calls_used == 0 and status.stopped_reason is None
    assert tools.queries == []  # refused before the first model request, so no tool ran either

    events = asyncio.run(_collect(service.stream(QUESTION, mode)))
    assert events[0].kind == "run_started"
    assert isinstance(events[-1], RunFailed) and "HARD_LIMIT" in events[-1].error
