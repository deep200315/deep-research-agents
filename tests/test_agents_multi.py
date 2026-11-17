"""The multi-agent arm end to end with fake models and an in-test corpus."""

import asyncio
import re
from pathlib import Path

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo

from app.core.agents import fake, prompts
from app.schemas.research import (
    Budget,
    Mode,
    PlanMade,
    ResearchEvent,
    SubagentFinished,
    SubagentStarted,
    ToolCalled,
    Verdict,
)
from tests.test_agents_fixtures import FakeTools, make_service

pytestmark = pytest.mark.integration

QUESTION = (
    "What is the periodicity of KYC updation for high risk customers and what cooling-off "
    "period applies to digital loans?"
)


def _prompts(messages: list[ModelMessage]) -> list[str]:
    return [
        p.content
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, UserPromptPart) and isinstance(p.content, str)
    ]


@pytest.mark.parametrize("n", [3, 5])
def test_subagents_run_concurrently_in_their_own_context(tmp_path: Path, n: int) -> None:
    tools = FakeTools(barrier=n)  # every web_search waits until all n subagents are in flight
    service, models, _, _ = make_service(tmp_path, tools, min_subagents=n, max_subagents=n)

    result = asyncio.run(asyncio.wait_for(service.run(QUESTION, Mode.MULTI), timeout=20))

    assert tools.max_in_flight == n
    subtasks = result.plans[0].subtasks
    assert len(subtasks) == len(result.reports) == n
    by_objective = {t.objective: t for t in subtasks}
    seen: set[str] = set()
    for messages in models.seen("subagent"):
        user_prompts = _prompts(messages)
        own = re.match(r"Objective: (.+)", user_prompts[0])
        assert own is not None
        # a fresh history: exactly its own subtask prompt, nothing from the lead or other subtasks
        assert user_prompts == [prompts.subagent_prompt(by_objective[own.group(1)])]
        seen.add(own.group(1))
    assert seen == set(by_objective)


def test_answer_cites_only_retrieved_chunks(tmp_path: Path) -> None:
    service, _, _, tools = make_service(tmp_path)
    result = asyncio.run(service.run(QUESTION, Mode.MULTI))

    assert result.claims and result.answer
    cited = {c.chunk_id for r in result.reports for cl in r.claims for c in cl.citations}
    cited |= {c.chunk_id for cl in result.draft_claims for c in cl.citations}
    assert cited <= tools.returned
    assert "two years for high risk" in result.answer
    assert "three days" in result.answer
    assert result.supported_rate == 1.0


def _hallucinating_review(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """The fake review plus one claim the cited text does not support and one citing a chunk
    nobody retrieved."""
    part = fake.lead_review(messages, info).parts[0]
    assert isinstance(part, ToolCallPart)
    args = part.args_as_dict()
    args["claims"] += [
        {
            "text": "Pool accounts of lending partners are mandatory.",
            "chunk_ids": ["rbi-kyc-md-2016#0012"],
        },
        {"text": "KYC never expires.", "chunk_ids": ["made-up-doc-2020#0001"]},
    ]
    return ModelResponse(parts=[ToolCallPart(part.tool_name, args)])


def test_unsupported_claims_are_dropped_but_kept_in_checks(tmp_path: Path) -> None:
    service, _, _, _ = make_service(tmp_path, scripted={"lead_review": _hallucinating_review})
    result = asyncio.run(service.run(QUESTION, Mode.MULTI))

    texts = [c.text for c in result.draft_claims]
    assert "Pool accounts of lending partners are mandatory." in texts
    assert "KYC never expires." not in texts  # its only citation was never retrieved
    bad = next(c for c in result.draft_claims if c.text.startswith("Pool accounts"))
    check = next(c for c in result.checks if c.claim_id == bad.id)
    assert check.verdict == Verdict.UNSUPPORTED
    assert bad.id not in {c.id for c in result.claims}
    assert len(result.claims) == len(result.draft_claims) - 1
    assert len(result.checks) == len(result.draft_claims)


def _review_with_follow_up(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    part = fake.lead_review(messages, info).parts[0]
    assert isinstance(part, ToolCallPart)
    args = part.args_as_dict()
    if any("Round: 1 of 2" in p for p in _prompts(messages)):
        args["follow_up"] = [
            {
                "objective": "Who determines the digital loan cooling-off period",
                "queries": ["cooling-off period determined by the Board"],
            }
        ]
    return ModelResponse(parts=[ToolCallPart(part.tool_name, args)])


def test_second_round_runs_follow_ups_in_order(tmp_path: Path) -> None:
    service, _, _, _ = make_service(tmp_path, scripted={"lead_review": _review_with_follow_up})
    events: list[ResearchEvent] = []

    async def keep(event: ResearchEvent) -> None:
        events.append(event)

    result = asyncio.run(service.run(QUESTION, Mode.MULTI, on_event=keep))

    assert [p.round for p in result.plans] == [1, 2]
    first = [t.id for t in result.plans[0].subtasks]
    assert [t.id for t in result.plans[1].subtasks] == [f"s{len(first) + 1}"]
    assert len(result.reports) == len(first) + 1
    kinds = [e.kind for e in events]
    plan_at = [i for i, e in enumerate(events) if isinstance(e, PlanMade)]
    assert len(plan_at) == 2
    round_one_done = max(
        i
        for i, e in enumerate(events)
        if isinstance(e, SubagentFinished) and e.report.subtask_id in first
    )
    assert round_one_done < plan_at[1] < kinds.index("answer_drafted")
    started = [e for e in events if isinstance(e, SubagentStarted)]
    assert [e.round for e in started] == [1] * len(first) + [2]


def test_usage_sums_and_spans(tmp_path: Path) -> None:
    service, models, tracing, _ = make_service(tmp_path)
    events: list[ResearchEvent] = []

    async def keep(event: ResearchEvent) -> None:
        events.append(event)

    result = asyncio.run(service.run(QUESTION, Mode.MULTI, on_event=keep))

    assert result.usage.requests == len(models.calls)
    reports_requests = sum(r.usage.requests for r in result.reports)
    lead_and_citation = len(
        [c for c in models.calls if c[1] in ("lead_plan", "lead_review", "citation")]
    )
    assert result.usage.requests == reports_requests + lead_and_citation
    agent_tool_calls = [e for e in events if isinstance(e, ToolCalled) and e.agent != "citation"]
    assert result.usage.tool_calls == len(agent_tool_calls)

    assert tracing.memory is not None
    spans = tracing.spans_for_trace(result.trace_id or "")
    assert len(spans) == len(tracing.memory.get_finished_spans())  # one trace, all on disk
    names = [s.name for s in spans]
    for name in ("research.run", "lead.plan", "subagent", "lead.synthesize", "citation.check"):
        assert name in names
    assert "invoke_agent lead" in names and "execute_tool web_search" in names
    chats = [s for s in spans if s.name.startswith("chat ")]
    assert len(chats) == result.usage.requests
    tokens = [s.attributes["gen_ai.usage.input_tokens"] for s in chats]
    assert sum(t for t in tokens if isinstance(t, int)) == result.usage.input_tokens
    invoked = [s for s in spans if s.name.startswith("invoke_agent ")]
    assert all("gen_ai.aggregated_usage.input_tokens" in s.attributes for s in invoked)
    assert all(s.attributes["gen_ai.tool.name"] for s in spans if s.name.startswith("execute_tool"))
    run_span = next(s for s in spans if s.name == "research.run")
    assert run_span.attributes["run_id"] == result.run_id
    assert run_span.parent_id is None and run_span.attributes["mode"] == "multi"
    subagent_span = next(s for s in spans if s.name == "subagent")
    assert subagent_span.parent_id == run_span.span_id
    assert subagent_span.attributes["subtask.id"] in {t.id for t in result.plans[0].subtasks}


def test_subagents_out_of_budget_report_budget_errors(tmp_path: Path) -> None:
    service, _, _, _ = make_service(tmp_path)
    budget = Budget(max_requests=12, max_tool_calls=3, max_tokens=150_000)
    # citation 2 + lead 4 requests leave 6 requests and 3 tool calls: 3 subagents, 1 tool call each
    result = asyncio.run(service.run(QUESTION, Mode.MULTI, budget=budget))

    assert result.budget_exhausted
    assert result.budget == budget
    assert len(result.reports) == 3
    # 2 requests each, all held back for a write-up: nothing is searched, so nothing is written up
    assert all(r.error == "budget" and r.claims == [] for r in result.reports)
    assert all(r.usage.requests <= 2 for r in result.reports)
    assert result.claims == []
    assert result.usage.requests <= budget.max_requests
    assert result.usage.tool_calls <= budget.max_tool_calls


def test_round_skipped_when_nothing_is_left_for_subagents(tmp_path: Path) -> None:
    service, models, _, _ = make_service(tmp_path)
    budget = Budget(max_requests=6, max_tool_calls=4, max_tokens=50_000)
    result = asyncio.run(service.run(QUESTION, Mode.MULTI, budget=budget))
    assert result.budget_exhausted
    assert result.plans == [] and result.reports == [] and result.claims == []
    assert [c[1] for c in models.calls] == ["lead_plan"]


def test_subagents_that_run_out_write_up_what_they_found(tmp_path: Path) -> None:
    service, _, tracing, _ = make_service(tmp_path)
    budget = Budget(max_requests=20, max_tool_calls=3, max_tokens=150_000)
    # citation 2 + lead 4 leave 14 requests and 3 tool calls: 4 and 1 per subagent; each searches
    # once, runs out on its second tool call, and writes up from the passages that search found
    result = asyncio.run(service.run(QUESTION, Mode.MULTI, budget=budget))

    assert result.budget_exhausted
    assert all(r.error == "budget" for r in result.reports)
    assert any(r.claims for r in result.reports), "a write-up keeps what the search found"
    assert result.usage.requests <= budget.max_requests
    assert result.usage.tool_calls <= budget.max_tool_calls
    names = [s.name for s in tracing.spans_for_trace(result.trace_id or "")]
    assert "subagent.write_up" in names
