"""The citation agent: checks every claim against the full text of the chunks it cites.

The texts are fetched with `read_chunk` by code, not by the model, and put in the prompt, so the
check sees exactly what was cited and nothing else.
"""

from pydantic_ai import Agent, ToolOutput
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.usage import RunUsage

from app.core.agents import fake, prompts
from app.core.agents.context import Allowance, RunState
from app.core.agents.outputs import CheckItem, CheckReport, Passage
from app.core.llm.models import Role
from app.schemas.research import Claim, ClaimCheck, ToolCalled, Usage, Verdict


async def _cited_texts(state: RunState, claims: list[Claim]) -> dict[str, str]:
    texts: dict[str, str] = {}
    for chunk_id in dict.fromkeys(c.chunk_id for claim in claims for c in claim.citations):
        hit = await state.tools.read_chunk(chunk_id)
        texts[chunk_id] = hit.text if hit else ""
        await state.emit(
            ToolCalled(
                run_id=state.run_id,
                t=state.t(),
                agent="citation",
                tool="read_chunk",
                query=chunk_id,
                hits=1 if hit else 0,
            )
        )
    return texts


async def check_claims(
    state: RunState, claims: list[Claim], allowance: Allowance
) -> tuple[list[ClaimCheck] | None, Usage]:
    """One `ClaimCheck` per claim, in order; a claim the model skipped counts as unsupported.
    Returns None for the checks when the budget ran out before the check finished."""
    if not claims:
        return [], Usage()
    texts = await _cited_texts(state, claims)
    items = [
        CheckItem(
            claim_id=claim.id,
            text=claim.text,
            sources=[
                Passage(chunk_id=c.chunk_id, title=c.title, text=texts[c.chunk_id])
                for c in claim.citations
            ],
        )
        for claim in claims
    ]
    agent = Agent(
        state.models.model(Role.CITATION, fake.citation),
        output_type=ToolOutput(CheckReport, name="submit_checks"),
        instructions=prompts.citation_instructions(),
        name="citation",
        capabilities=[state.tracing.instrumentation()],
    )
    usage = RunUsage()
    with state.tracing.tracer.start_as_current_span(
        "citation.check", attributes={"claims": len(claims)}
    ) as span:
        try:
            result = await agent.run(
                prompts.citation_prompt(items), usage_limits=allowance.limits(), usage=usage
            )
        except UsageLimitExceeded:
            state.exhausted = True
            return None, state.usage(usage, Role.CITATION)
        by_id = {c.claim_id: c for c in result.output.checks}
        checks = [
            ClaimCheck(
                claim_id=claim.id,
                verdict=by_id[claim.id].verdict if claim.id in by_id else Verdict.UNSUPPORTED,
                chunk_ids=[c.chunk_id for c in claim.citations],
                reason=by_id[claim.id].reason if claim.id in by_id else "not checked",
            )
            for claim in claims
        ]
        span.set_attribute(
            "unsupported", sum(1 for c in checks if c.verdict == Verdict.UNSUPPORTED)
        )
    return checks, state.usage(usage, Role.CITATION)
