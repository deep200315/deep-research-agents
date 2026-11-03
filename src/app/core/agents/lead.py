"""The multi-agent arm: a lead plans, parallel subagents research, the lead reviews and synthesises.

Budget: the lead keeps a share for planning and reviews (`lead_share`); the subagents of each
round split what is left of the rest equally. A round that cannot give each subagent two requests
and one tool call is trimmed, or skipped with `budget_exhausted` set.
"""

import asyncio
from collections.abc import Sequence
from functools import reduce

from pydantic_ai import Agent, ToolOutput
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.usage import RunUsage

from app.core.agents import fake, prompts
from app.core.agents.context import (
    MAX_CLAIMS,
    Allowance,
    Outcome,
    RunState,
    build_plan,
    lead_share,
    to_claims,
)
from app.core.agents.outputs import DraftClaim, FindingView, PlanDraft, Review
from app.core.agents.subagent import run_subagent
from app.core.agents.text import merge_claims
from app.core.llm.models import Role
from app.schemas.research import (
    Claim,
    PlanMade,
    ResearchPlan,
    SubagentReport,
    SubagentStarted,
    Usage,
)


def _drafts(claims: Sequence[Claim]) -> list[DraftClaim]:
    return [DraftClaim(text=c.text, chunk_ids=[x.chunk_id for x in c.citations]) for c in claims]


def _view(report: SubagentReport) -> FindingView:
    return FindingView(
        subtask_id=report.subtask_id,
        objective=report.objective,
        summary=report.summary,
        claims=_drafts(report.claims),
        error=report.error,
    )


def _total(usages: Sequence[Usage]) -> Usage:
    return reduce(Usage.plus, usages, Usage())


async def _research_round(
    state: RunState, plan: ResearchPlan, pool: Allowance
) -> list[SubagentReport]:
    await state.emit(PlanMade(run_id=state.run_id, t=state.t(), plan=plan))
    for subtask in plan.subtasks:
        await state.emit(
            SubagentStarted(run_id=state.run_id, t=state.t(), round=plan.round, subtask=subtask)
        )
    share = pool.split(len(plan.subtasks))
    results = await asyncio.gather(
        *(run_subagent(state, st, plan.round, share) for st in plan.subtasks),
        return_exceptions=True,  # let every subagent finish, then re-raise the first error
    )
    reports: list[SubagentReport] = []
    for r in results:
        if isinstance(r, BaseException):
            raise r
        reports.append(r)
    return reports


async def run_multi(state: RunState, allowance: Allowance) -> Outcome:
    s = state.settings
    question = state.question
    tracer = state.tracing.tracer
    lead_cap = lead_share(allowance, s.max_rounds)
    pool = allowance.minus(lead_cap)
    lead_usage = RunUsage()  # shared by every lead call, so the lead share caps them together
    planner = Agent(
        state.models.model(Role.LEAD, fake.lead_plan),
        output_type=ToolOutput(PlanDraft, name="submit_plan"),
        instructions=prompts.lead_plan_instructions(s.min_subagents, s.max_subagents),
        name="lead",
        capabilities=[state.tracing.instrumentation()],
    )
    reviewer = Agent(
        state.models.model(Role.LEAD, fake.lead_review),
        output_type=ToolOutput(Review, name="submit_review"),
        instructions=prompts.lead_review_instructions(MAX_CLAIMS),
        name="lead",
        capabilities=[state.tracing.instrumentation()],
    )

    plan: ResearchPlan | None = None
    with tracer.start_as_current_span("lead.plan") as span:
        try:
            draft = await planner.run(
                prompts.question_prompt(question),
                usage_limits=lead_cap.limits(),
                usage=lead_usage,
            )
            plan = build_plan(
                1,
                draft.output.rationale,
                draft.output.subtasks,
                question,
                first_id=1,
                min_subtasks=s.min_subagents,
                max_subtasks=s.max_subagents,
            )
            span.set_attribute("subtasks", len(plan.subtasks))
        except UsageLimitExceeded:
            state.exhausted = True

    plans: list[ResearchPlan] = []
    reports: list[SubagentReport] = []
    claims: list[Claim] = []
    while plan is not None:
        remaining = pool.minus(Allowance.used(_total([r.usage for r in reports])))
        n = min(len(plan.subtasks), remaining.requests // 2, remaining.tool_calls)
        if n == 0:
            state.exhausted = True
            break
        plan = ResearchPlan(round=plan.round, rationale=plan.rationale, subtasks=plan.subtasks[:n])
        plans.append(plan)
        reports += await _research_round(state, plan, remaining)

        review: Review | None = None
        with tracer.start_as_current_span(
            "lead.synthesize", attributes={"round": plan.round}
        ) as span:
            try:
                result = await reviewer.run(
                    prompts.review_prompt(
                        question, plan.round, s.max_rounds, [_view(r) for r in reports]
                    ),
                    usage_limits=lead_cap.limits(),
                    usage=lead_usage,
                )
                review = result.output
            except UsageLimitExceeded:  # keep what the subagents found
                state.exhausted = True
            drafts = (
                review.claims
                if review
                else merge_claims(question, _drafts([c for r in reports for c in r.claims]))
            )
            claims = to_claims(drafts, state.retrieved)
            span.set_attributes(
                {"claims": len(claims), "follow_up": len(review.follow_up) if review else 0}
            )
        if review is None or not review.follow_up or plan.round >= s.max_rounds:
            break
        plan = build_plan(
            plan.round + 1,
            review.rationale,
            review.follow_up,
            question,
            first_id=sum(len(p.subtasks) for p in plans) + 1,
            min_subtasks=1,
            max_subtasks=s.max_subagents,
        )

    usage = state.usage(lead_usage, Role.LEAD).plus(_total([r.usage for r in reports]))
    return Outcome(plans=plans, reports=reports, claims=claims, usage=usage)
