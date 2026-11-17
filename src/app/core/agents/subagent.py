"""A research subagent: one subtask, its own fresh context window, the three research tools."""

from time import perf_counter

from pydantic_ai import Agent, ToolOutput
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.usage import RunUsage

from app.core.agents import fake, prompts
from app.core.agents.context import AgentDeps, Allowance, RunState, to_claims
from app.core.agents.outputs import Findings
from app.core.agents.text import asks_calculation
from app.core.agents.tools import AGENT_TOOLS, RESEARCH_TOOLS
from app.core.agents.writeup import WRITE_UP, write_up
from app.core.llm.models import Role
from app.schemas.research import SubagentFinished, SubagentReport, SubTask


async def run_subagent(
    state: RunState, subtask: SubTask, round_: int, allowance: Allowance
) -> SubagentReport:
    """Run one subtask. Out of budget -> error "budget", with the findings a write-up makes from
    the passages already seen (empty if none); a model that cannot produce valid output -> empty
    claims with that error."""
    calc = asks_calculation(state.question) or asks_calculation(subtask.objective)
    agent = Agent(
        state.models.model(Role.SUBAGENT, fake.subagent),
        output_type=ToolOutput(Findings, name="submit_findings"),
        instructions=prompts.subagent_instructions(calc),
        deps_type=AgentDeps,
        name=f"subagent-{subtask.id}",
        tools=AGENT_TOOLS if calc else RESEARCH_TOOLS,
        capabilities=[state.tracing.instrumentation()],
    )
    deps = AgentDeps(run=state, agent=subtask.id)
    usage = RunUsage()
    findings: Findings | None = None
    error: str | None = None
    started = perf_counter()
    attrs: dict[str, str | int] = {
        "subtask.id": subtask.id,
        "round": round_,
        "objective": subtask.objective,
    }
    with state.tracing.tracer.start_as_current_span("subagent", attributes=attrs) as span:
        try:
            result = await agent.run(
                prompts.subagent_prompt(subtask),  # no message_history: a fresh context
                deps=deps,
                usage_limits=allowance.minus(WRITE_UP).limits(),  # leaves the write-up its share
                usage=usage,
            )
            findings = result.output
        except UsageLimitExceeded:
            state.exhausted = True
            error = "budget"
            findings = await write_up(
                state,
                deps,
                usage,
                allowance,
                role=Role.SUBAGENT,
                fake_model=fake.subagent,
                task=subtask.objective,
                heading="Objective",
                output_name="submit_findings",
                name=f"subagent-{subtask.id}-write-up",
            )
        except UnexpectedModelBehavior as e:
            error = f"model: {e}"
        report = SubagentReport(
            subtask_id=subtask.id,
            objective=subtask.objective,
            summary=findings.summary if findings else "",
            claims=to_claims(findings.claims, deps.seen) if findings else [],
            usage=state.usage(usage, Role.SUBAGENT),
            latency_s=perf_counter() - started,
            error=error,
        )
        span.set_attributes({"claims": len(report.claims), "error": error or ""})
    await state.emit(SubagentFinished(run_id=state.run_id, t=state.t(), report=report))
    return report
