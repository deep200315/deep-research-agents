"""The stepwise single agent: plan, then research each sub-question on its own, in order.

One agent doing everything in one conversation read the facts but left parts of the question out
(retrieved 87% of the facts, answered 70%). Here every planned part gets its own short search loop
and its own claims, so no part can be skipped; the parts run one after another, and each sees what
the earlier ones found, so a chain question ("the penalty under the circular that introduced X")
still works, which the parallel multi-agent arm cannot do. The answer is the parts' claims,
merged and de-duplicated: no extra model call. The same total budget as the other arms.
"""

from pydantic_ai import Agent, ToolOutput
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.usage import RunUsage

from app.core.agents import fake, prompts
from app.core.agents.context import Allowance, Outcome, RunState, build_plan, to_claims
from app.core.agents.outputs import DraftClaim, SubQuestions, SubtaskDraft
from app.core.agents.subagent import run_subagent
from app.core.agents.text import default_queries, merge_claims
from app.core.llm.models import Role
from app.schemas.research import (
    Budget,
    Claim,
    PlanMade,
    ResearchPlan,
    SubagentReport,
    SubTask,
    Usage,
)

PLAN = Allowance(requests=2, tool_calls=0, tokens=8_000)  # the planning call's share
KNOWN_CLAIMS = 6  # earlier findings passed to the next part
STEPWISE_MAX_CLAIMS = 12
# Four runs showed most parts ending "budget" (an even split of the one-shot budget left each part
# about 21k tokens): a stepwise answer gets this multiple, so every part has room to finish.
BUDGET_FACTOR = 2


def scaled(budget: Budget) -> Budget:
    return Budget(
        max_requests=budget.max_requests * BUDGET_FACTOR,
        max_tool_calls=budget.max_tool_calls * BUDGET_FACTOR,
        max_tokens=budget.max_tokens * BUDGET_FACTOR,
    )


def _known(reports: list[SubagentReport]) -> str:
    texts = [c.text for r in reports for c in r.claims][-KNOWN_CLAIMS:]
    return " | ".join(texts)


def _with_known(subtask: SubTask, known: str) -> SubTask:
    if not known:
        return subtask
    objective = (
        f"{subtask.objective}\n\nAlready established by earlier steps (use it to name the right "
        f"entity, date or circular; do not repeat it as a claim): {known}"
    )
    return subtask.model_copy(update={"objective": objective})


async def run_stepwise(state: RunState, allowance: Allowance) -> Outcome:
    s = state.settings
    question = state.question
    tracer = state.tracing.tracer
    planner = Agent(
        state.models.model(Role.SINGLE, fake.single),
        output_type=ToolOutput(SubQuestions, name="submit_plan"),
        instructions=prompts.plan_only_instructions(s.min_subagents, s.max_subagents),
        name="single",
        capabilities=[state.tracing.instrumentation()],
    )
    plan_usage = RunUsage()
    plan: ResearchPlan | None = None
    with tracer.start_as_current_span("single.plan"):
        try:
            planned = await planner.run(
                prompts.question_prompt(question), usage_limits=PLAN.limits(), usage=plan_usage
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
        except UsageLimitExceeded:
            state.exhausted = True
    reports: list[SubagentReport] = []
    if plan is not None:
        await state.emit(PlanMade(run_id=state.run_id, t=state.t(), plan=plan))
        pool = allowance.minus(PLAN)
        with tracer.start_as_current_span("single.research"):
            for i, subtask in enumerate(plan.subtasks):
                left = len(plan.subtasks) - i
                used = Allowance(
                    requests=sum(r.usage.requests for r in reports),
                    tool_calls=sum(r.usage.tool_calls for r in reports),
                    tokens=sum(r.usage.total_tokens for r in reports),
                )
                share = pool.minus(used).split(left)  # what is left, shared by the parts left
                if share.requests < 2 or share.tool_calls < 1:
                    state.exhausted = True
                    break
                reports.append(
                    await run_subagent(state, _with_known(subtask, _known(reports)), 1, share)
                )
    drafts = [
        DraftClaim(text=c.text, chunk_ids=[x.chunk_id for x in c.citations])
        for r in reports
        for c in r.claims
    ]
    merged = merge_claims(question, drafts, cap=STEPWISE_MAX_CLAIMS)
    # keep the order of the parts, not the order of relevance: the answer reads part by part
    order = {" ".join(d.text.split()): i for i, d in enumerate(drafts)}
    merged.sort(key=lambda d: order.get(" ".join(d.text.split()), 0))
    claims: list[Claim] = to_claims(merged, state.retrieved, cap=STEPWISE_MAX_CLAIMS)
    usage: Usage = state.usage(plan_usage, Role.SINGLE)
    for r in reports:
        usage = usage.plus(r.usage)
    return Outcome(plans=[plan] if plan else [], reports=reports, claims=claims, usage=usage)
