"""The write-up: when an agent's research budget runs out, one tool-free turn turns the passages
it already saw into findings (2026-11-17: a 3-part question read 14 passages, hit the tool-call
limit and kept nothing). Research leaves `WRITE_UP` of the allowance for it."""

from collections.abc import Callable, Sequence
from typing import Any

from pydantic_ai import Agent, ToolOutput
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.usage import RunUsage

from app.core.agents import prompts
from app.core.agents.context import MAX_CLAIMS, AgentDeps, Allowance, RunState
from app.core.agents.outputs import Findings, Passage
from app.core.agents.text import best_sentences, overlap
from app.core.llm.models import Role

WRITE_UP = Allowance(requests=2, tool_calls=0, tokens=16_000)
WRITE_UP_PASSAGES = 12  # the most recently read or found passages it gets
WRITE_UP_CHARS = 1500  # of each passage's text
REVISE_PASSAGES = 16  # the revise pass picks the passages most relevant to the question parts
REVISE_CHARS = 2000


async def write_up(
    state: RunState,
    deps: AgentDeps,
    usage: RunUsage,
    allowance: Allowance,
    *,
    role: Role,
    fake_model: Callable[..., Any],
    task: str,
    heading: str,
    output_name: str,
    name: str,
    instructions: str | None = None,
    focus: Sequence[str] | None = None,
) -> Findings | None:
    """`task` is the question (heading "Question") or a subtask's objective ("Objective"). None
    when nothing was seen or even the write-up runs out of budget."""
    if not deps.seen:
        return None
    hits = list(deps.seen.values())
    if focus:  # the passages most relevant to any part of the question, not just the latest ones
        hits = sorted(hits, key=lambda h: -max(overlap(p, h.text) for p in focus))[:REVISE_PASSAGES]
        passages = [
            Passage(
                chunk_id=h.chunk_id,
                title=h.title,
                text=" ".join(best_sentences(h.text, " ".join(focus), 8))[:REVISE_CHARS],
            )
            for h in hits
        ]
    else:
        passages = [
            Passage(chunk_id=h.chunk_id, title=h.title, text=h.text[:WRITE_UP_CHARS])
            for h in hits[-WRITE_UP_PASSAGES:]
        ]
    agent = Agent(
        state.models.model(role, fake_model),
        output_type=ToolOutput(Findings, name=output_name),
        instructions=instructions or prompts.write_up_instructions(MAX_CLAIMS, output_name),
        name=name,
        model_settings=state.sampling,
        capabilities=[state.tracing.instrumentation()],
    )
    with state.tracing.tracer.start_as_current_span(
        f"{name.split('-')[0]}.write_up", attributes={"passages": len(passages)}
    ):
        try:
            result = await agent.run(
                prompts.write_up_prompt(task, passages, heading),
                usage_limits=allowance.limits(),
                usage=usage,
            )
        except UsageLimitExceeded:
            return None
    return result.output
