"""The single-agent baseline: same tools, same budget, one context with compaction."""

import asyncio
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelRequest, ToolReturnPart

from app.core.agents.outputs import Passage
from app.core.agents.text import sentences
from app.schemas.research import Budget, Mode, ResearchEvent, ToolCalled
from tests.test_agents_fixtures import PASSAGES, make_service

pytestmark = pytest.mark.integration

QUESTION = (
    "What is the periodicity of KYC updation for high risk customers and what cooling-off "
    "period applies to digital loans?"
)
FULL_TEXT = {cid: text for cid, _, _, text in PASSAGES}


def test_single_agent_plans_researches_and_cites(tmp_path: Path) -> None:
    service, models, tracing, tools = make_service(tmp_path)
    events: list[ResearchEvent] = []

    async def keep(event: ResearchEvent) -> None:
        events.append(event)

    result = asyncio.run(service.run(QUESTION, Mode.SINGLE, on_event=keep))

    assert result.mode == Mode.SINGLE and result.reports == []
    assert len(result.plans) == 1 and 3 <= len(result.plans[0].subtasks) <= 5
    assert "two years for high risk" in result.answer and "three days" in result.answer
    cited = {c.chunk_id for cl in result.draft_claims for c in cl.citations}
    assert cited <= tools.returned
    kinds = [e.kind for e in events]
    assert kinds[:2] == ["run_started", "plan"]
    assert "subagent_started" not in kinds
    assert {e.agent for e in events if isinstance(e, ToolCalled)} == {"single", "citation"}
    assert kinds[-1] == "run_finished"
    assert result.usage.requests == len(models.calls)
    assert tracing.memory is not None
    names = {s.name for s in tracing.memory.get_finished_spans()}
    assert {"research.run", "single.plan", "single.research", "citation.check"} <= names


def test_single_agent_sees_compacted_tool_results(tmp_path: Path) -> None:
    service, models, _, _ = make_service(tmp_path)
    asyncio.run(service.run(QUESTION, Mode.SINGLE))

    # the last request that carried tool results: the one that wrote the answer, not the revision
    last = next(
        m
        for m in reversed(models.seen("single"))
        if any(
            isinstance(p, ToolReturnPart) for r in m if isinstance(r, ModelRequest) for p in r.parts
        )
    )
    requests = [m for m in last if isinstance(m, ModelRequest)]
    shortened = 0
    for request in requests[:-1]:
        for part in request.parts:
            if isinstance(part, ToolReturnPart) and isinstance(part.content, list):
                for p in part.content:
                    assert isinstance(p, Passage) and p.chunk_id and p.title
                    assert len(sentences(p.text)) <= 2
                    shortened += p.text != " ".join(FULL_TEXT[p.chunk_id].split())
    assert shortened > 0


def test_both_arms_stay_within_the_same_budget(tmp_path: Path) -> None:
    budget = Budget(max_requests=20, max_tool_calls=10, max_tokens=60_000)
    for mode in (Mode.SINGLE, Mode.MULTI):
        service, _, _, _ = make_service(tmp_path / mode.value)
        result = asyncio.run(service.run(QUESTION, mode, budget=budget))
        assert result.budget == budget
        assert result.usage.requests <= budget.max_requests
        assert result.usage.tool_calls <= budget.max_tool_calls
        assert result.usage.total_tokens <= budget.max_tokens


def test_single_agent_out_of_budget_writes_up_what_it_read(tmp_path: Path) -> None:
    service, _, tracing, _ = make_service(tmp_path)
    budget = Budget(max_requests=8, max_tool_calls=3, max_tokens=60_000)
    result = asyncio.run(service.run(QUESTION, Mode.SINGLE, budget=budget))

    assert result.budget_exhausted
    assert len(result.plans) == 1  # the plan was made before the budget ran out
    assert result.draft_claims, "the write-up answers from the passages already found"
    seen = {c.chunk_id for claim in result.draft_claims for c in claim.citations}
    assert seen and all("#" in chunk_id for chunk_id in seen)
    assert result.usage.requests <= budget.max_requests
    assert result.usage.tool_calls <= budget.max_tool_calls
    names = [s.name for s in tracing.spans_for_trace(result.trace_id or "")]
    assert "single.write_up" in names


def test_single_agent_out_of_budget_before_reading_keeps_nothing(tmp_path: Path) -> None:
    service, _, _, _ = make_service(tmp_path)
    budget = Budget(max_requests=3, max_tool_calls=1, max_tokens=60_000)  # research gets 1 request
    result = asyncio.run(service.run(QUESTION, Mode.SINGLE, budget=budget))

    assert result.budget_exhausted
    assert result.claims == [] and result.checks == []
    assert result.usage.requests <= budget.max_requests


def test_claims_the_check_drops_are_listed_as_unconfirmed(tmp_path: Path) -> None:
    service, _, _, _ = make_service(tmp_path)
    result = asyncio.run(service.run(QUESTION, Mode.SINGLE))
    kept = {c.id for c in result.claims}
    assert all(c.id not in kept for c in result.unconfirmed_claims)
    assert len(result.claims) + len(result.unconfirmed_claims) == len(result.draft_claims)
    assert all(c.text not in result.answer for c in result.unconfirmed_claims)


def test_stepwise_single_agent_researches_each_part_in_order(tmp_path: Path) -> None:
    service, _, _, _ = make_service(tmp_path, single_style="stepwise")
    result = asyncio.run(service.run(QUESTION, Mode.SINGLE))

    assert len(result.plans) == 1
    assert len(result.reports) == len(result.plans[0].subtasks)  # one loop per planned part
    assert result.draft_claims, "every part's claims are merged into the answer"
    assert result.usage.requests <= result.budget.max_requests
    assert result.usage.tool_calls <= result.budget.max_tool_calls


def test_ensemble_merges_attempts_without_repeats_or_conflicts(tmp_path: Path) -> None:
    service, _, _, _ = make_service(tmp_path, single_style="ensemble", ensemble_k=2)
    result = asyncio.run(service.run(QUESTION, Mode.SINGLE))

    texts = [c.text for c in result.draft_claims]
    assert texts, "the attempts' claims are merged into the answer"
    assert len({" ".join(t.lower().split()) for t in texts}) == len(texts)  # no repeats
    assert result.budget.max_requests == 40 * 2  # every attempt gets the one-shot budget
    assert result.usage.requests <= result.budget.max_requests


def test_merge_attempts_drops_repeats_and_numeric_conflicts() -> None:
    from app.core.agents.ensemble import merge_attempts
    from app.schemas.research import Citation, Claim

    def claim(i: int, text: str) -> Claim:
        cite = Citation(
            chunk_id="doc-one#0001", doc_id="doc-one", title="T", url="https://example.org/d"
        )
        return Claim(id=f"c{i}", text=text, citations=[cite])

    first = [claim(1, "KYC is updated every two years for high risk customers.")]
    second = [
        claim(1, "For high risk customers KYC is updated every two years."),  # repeat
        claim(2, "KYC is updated every ten years for high risk customers."),  # conflict
        claim(3, "Records are kept for five years after the account closes."),  # new
    ]
    merged = merge_attempts([first, second])
    assert [c.text for c in merged] == [first[0].text, second[2].text]
    assert [c.id for c in merged] == ["c1", "c2"]
