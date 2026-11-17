"""The single-agent baseline: one agent, one context, the same tools and the same total budget.

Design choices, so the two arms differ only in orchestration:
- The agent plans its own sub-questions first (a structured `submit_plan` output), then continues
  in the same conversation to research them and answer.
- Context engineering instead of separate context windows: before each model request, tool
  results the model has already seen are compacted to chunk id, title and the 1-2 sentences most
  relevant to the question. The newest results stay whole until the model has read them once.
- It gets the whole budget minus the same citation share the multi-agent arm sets aside, and its
  answer goes through the same citation agent.
"""

from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

from pydantic_ai import Agent, ToolOutput
from pydantic_ai.capabilities.process_history import ProcessHistory
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelRequestPart, ToolReturnPart
from pydantic_ai.usage import RunUsage

from app.core.agents import fake, prompts
from app.core.agents.context import (
    MAX_CLAIMS,
    AgentDeps,
    Allowance,
    Outcome,
    RunState,
    build_plan,
    to_claims,
)
from app.core.agents.outputs import Findings, Passage, SubQuestions, SubtaskDraft
from app.core.agents.text import best_sentences, default_queries
from app.core.agents.tools import RESEARCH_TOOLS, TOOL_NAMES
from app.core.llm.models import Role
from app.schemas.research import Claim, PlanMade, ResearchPlan

History = list[ModelMessage]


def _compact_part(part: ModelRequestPart, question: str) -> ModelRequestPart:
    if not isinstance(part, ToolReturnPart) or part.tool_name not in TOOL_NAMES:
        return part
    items = part.content if isinstance(part.content, list) else [part.content]
    passages = [Passage.model_validate(i) for i in items if i is not None]
    short = [
        Passage(
            chunk_id=p.chunk_id, title=p.title, text=" ".join(best_sentences(p.text, question, 2))
        )
        for p in passages
    ]
    content = short if isinstance(part.content, list) else short[0]
    return replace(cast("ToolReturnPart[Any]", part), content=content)


def compactor(question: str) -> Callable[[History], History]:
    """A history processor that compacts every tool result except those in the newest request."""

    def compact(messages: History) -> History:
        last = len(messages) - 1
        return [
            replace(m, parts=[_compact_part(p, question) for p in m.parts])
            if isinstance(m, ModelRequest) and i < last
            else m
            for i, m in enumerate(messages)
        ]

    return compact


# Held back from research, so a run that uses its budget up still writes its answer from what it
# read (2026-11-17: a 3-part question read 14 passages, hit the tool-call limit and kept nothing).
WRITE_UP = Allowance(requests=2, tool_calls=0, tokens=16_000)
WRITE_UP_PASSAGES = 12  # the most recently read or found passages it gets
WRITE_UP_CHARS = 1500  # of each passage's text


async def write_up(
    state: RunState, deps: AgentDeps, usage: RunUsage, allowance: Allowance
) -> list[Claim]:
    """One tool-free turn: the question and the passages already seen -> claims. Its citations
    are checked against the seen passages like any others; nothing if even this runs out."""
    if not deps.seen:
        return []
    seen = list(deps.seen.values())[-WRITE_UP_PASSAGES:]
    passages = [
        Passage(chunk_id=h.chunk_id, title=h.title, text=h.text[:WRITE_UP_CHARS]) for h in seen
    ]
    agent = Agent(
        state.models.model(Role.SINGLE, fake.single),
        output_type=ToolOutput(Findings, name="submit_answer"),
        instructions=prompts.write_up_instructions(MAX_CLAIMS),
        name="single-write-up",
        capabilities=[state.tracing.instrumentation()],
    )
    with state.tracing.tracer.start_as_current_span(
        "single.write_up", attributes={"passages": len(passages)}
    ):
        try:
            result = await agent.run(
                prompts.write_up_prompt(state.question, passages),
                usage_limits=allowance.limits(),
                usage=usage,
            )
        except UsageLimitExceeded:
            return []
    return to_claims(result.output.claims, deps.seen)


async def run_single(state: RunState, allowance: Allowance) -> Outcome:
    s = state.settings
    question = state.question
    agent = Agent(
        state.models.model(Role.SINGLE, fake.single),
        output_type=ToolOutput(Findings, name="submit_answer"),
        instructions=prompts.single_instructions(s.min_subagents, s.max_subagents, MAX_CLAIMS),
        deps_type=AgentDeps,
        name="single",
        tools=RESEARCH_TOOLS,
        capabilities=[state.tracing.instrumentation(), ProcessHistory(compactor(question))],
    )
    deps = AgentDeps(run=state, agent="single")
    usage = RunUsage()  # shared by every phase, so the limits cap the whole conversation
    limits = allowance.minus(WRITE_UP).limits()  # research leaves the write-up its reserve
    tracer = state.tracing.tracer
    plan: ResearchPlan | None = None
    claims: list[Claim] = []
    try:
        with tracer.start_as_current_span("single.plan"):
            planned = await agent.run(
                prompts.question_prompt(question),
                output_type=ToolOutput(SubQuestions, name="submit_plan"),
                deps=deps,
                usage_limits=limits,
                usage=usage,
            )
        plan = build_plan(
            1,
            "Sub-questions planned by the single agent.",
            [
                SubtaskDraft(objective=q, queries=default_queries(q))
                for q in planned.output.sub_questions
            ],
            question,
            first_id=1,
            min_subtasks=s.min_subagents,
            max_subtasks=s.max_subagents,
        )
        await state.emit(PlanMade(run_id=state.run_id, t=state.t(), plan=plan))
        with tracer.start_as_current_span("single.research"):
            answered = await agent.run(
                prompts.single_research_prompt(plan),
                message_history=planned.all_messages(),
                deps=deps,
                usage_limits=limits,
                usage=usage,
            )
        claims = to_claims(answered.output.claims, deps.seen)
    except UsageLimitExceeded:
        state.exhausted = True
        claims = await write_up(state, deps, usage, allowance)
    return Outcome(
        plans=[plan] if plan else [],
        reports=[],
        claims=claims,
        usage=state.usage(usage, Role.SINGLE),
    )
