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

from collections.abc import Callable, Sequence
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
from app.core.agents.text import (
    asks_calculation,
    best_sentences_for,
    default_queries,
    uncovered,
)
from app.core.agents.tools import AGENT_TOOLS, RESEARCH_TOOLS, TOOL_NAMES
from app.core.agents.writeup import WRITE_UP, write_up
from app.core.llm.models import Role
from app.schemas.research import Claim, PlanMade, ResearchPlan

History = list[ModelMessage]


COMPACT_SENTENCES = 3  # kept per sub-question when an older tool result is shortened


def _compact_part(part: ModelRequestPart, queries: Sequence[str]) -> ModelRequestPart:
    if not isinstance(part, ToolReturnPart) or part.tool_name not in TOOL_NAMES:
        return part
    items = part.content if isinstance(part.content, list) else [part.content]
    passages = [Passage.model_validate(i) for i in items if i is not None]
    short = [
        Passage(
            chunk_id=p.chunk_id,
            title=p.title,
            text=" ".join(best_sentences_for(p.text, queries, COMPACT_SENTENCES)),
        )
        for p in passages
    ]
    content = short if isinstance(part.content, list) else short[0]
    return replace(cast("ToolReturnPart[Any]", part), content=content)


def compactor(question: str, parts: Sequence[str] = ()) -> Callable[[History], History]:
    """A history processor that compacts every tool result except those in the newest request.

    `parts` is read on every request, so the planned sub-questions are used once they exist."""

    def compact(messages: History) -> History:
        last = len(messages) - 1
        return [
            replace(m, parts=[_compact_part(p, [question, *parts]) for p in m.parts])
            if isinstance(m, ModelRequest) and i < last
            else m
            for i, m in enumerate(messages)
        ]

    return compact


async def run_single(state: RunState, allowance: Allowance) -> Outcome:
    s = state.settings
    question = state.question
    calc = asks_calculation(question)
    parts: list[str] = []  # the planned sub-questions, filled in below for the compactor
    agent = Agent(
        state.models.model(Role.SINGLE, fake.single),
        output_type=ToolOutput(Findings, name="submit_answer"),
        instructions=prompts.single_instructions(
            s.min_subagents, s.max_subagents, MAX_CLAIMS, calc
        ),
        deps_type=AgentDeps,
        name="single",
        tools=AGENT_TOOLS if calc else RESEARCH_TOOLS,
        capabilities=[state.tracing.instrumentation(), ProcessHistory(compactor(question, parts))],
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
        parts.extend(t.objective for t in plan.subtasks)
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
        part_texts = [t.objective for t in plan.subtasks]
        missing = uncovered(part_texts, [d.text for d in answered.output.claims])
        if missing or len(claims) < len(part_texts):  # a complete answer needs no second pass
            revised = await write_up(
                state,
                deps,
                usage,
                allowance,
                role=Role.SINGLE,
                fake_model=fake.single,
                task=prompts.revise_task(
                    question,
                    [(d.text, d.chunk_ids) for d in answered.output.claims],
                    missing or part_texts,
                ),
                heading="Question",
                output_name="submit_answer",
                name="single-revise",
                instructions=prompts.revise_instructions(MAX_CLAIMS),
                focus=[question, *part_texts],
            )
            claims = (to_claims(revised.claims, deps.seen) if revised else []) or claims
    except UsageLimitExceeded:
        state.exhausted = True
        found = await write_up(
            state,
            deps,
            usage,
            allowance,
            role=Role.SINGLE,
            fake_model=fake.single,
            task=question,
            heading="Question",
            output_name="submit_answer",
            name="single-write-up",
        )
        claims = to_claims(found.claims, deps.seen) if found else []
    return Outcome(
        plans=[plan] if plan else [],
        reports=[],
        claims=claims,
        usage=state.usage(usage, Role.SINGLE),
    )
