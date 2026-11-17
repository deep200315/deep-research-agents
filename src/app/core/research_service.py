"""Runs one research question in either arm, with live events, tracing and the citation pass."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from uuid import uuid4

from opentelemetry.trace import format_trace_id

from app.config import Settings
from app.core.agents.citation import check_claims
from app.core.agents.context import Allowance, RunState, citation_share
from app.core.agents.ensemble import run_ensemble
from app.core.agents.ensemble import scaled as ensemble_scaled
from app.core.agents.lead import run_multi
from app.core.agents.rescue import rescue
from app.core.agents.single import run_single
from app.core.agents.stepwise import run_stepwise, scaled
from app.core.llm.models import ModelFactory, Role
from app.core.retrieval.base import ResearchTools
from app.core.tracing import Tracing
from app.schemas.research import (
    AnswerDrafted,
    Budget,
    ClaimCheck,
    ClaimChecked,
    Mode,
    ResearchEvent,
    ResearchResult,
    RunFailed,
    RunFinished,
    RunStarted,
    Verdict,
)


class ResearchService:
    def __init__(
        self, settings: Settings, tools: ResearchTools, models: ModelFactory, tracing: Tracing
    ) -> None:
        self.settings = settings
        self.tools = tools
        self.models = models
        self.tracing = tracing

    def default_budget(self) -> Budget:
        s = self.settings
        return Budget(
            max_requests=s.budget_requests,
            max_tool_calls=s.budget_tool_calls,
            max_tokens=s.budget_tokens,
        )

    async def run(
        self,
        question: str,
        mode: Mode,
        *,
        budget: Budget | None = None,
        on_event: Callable[[ResearchEvent], Awaitable[None]] | None = None,
    ) -> ResearchResult:
        """Answer one question. Emits events in order and ends with RunFinished, or RunFailed
        before re-raising (budget and provider-stop errors from the real-model path included)."""
        budget = budget or self.default_budget()
        if mode == Mode.SINGLE and self.settings.single_style == "stepwise":
            budget = scaled(budget)
        if mode == Mode.SINGLE and self.settings.single_style == "ensemble":
            budget = ensemble_scaled(budget, self.settings.ensemble_k)
        state = RunState(
            run_id=str(uuid4()),
            question=question,
            settings=self.settings,
            tools=self.tools,
            models=self.models,
            tracing=self.tracing,
            on_event=on_event,
        )
        started_at = datetime.now(UTC)
        try:
            await state.emit(
                RunStarted(run_id=state.run_id, t=0.0, question=question, mode=mode, budget=budget)
            )
            result = await self._run(state, mode, budget, started_at)
        except Exception as e:
            await state.emit(
                RunFailed(run_id=state.run_id, t=state.t(), error=f"{type(e).__name__}: {e}")
            )
            raise
        await state.emit(RunFinished(run_id=state.run_id, t=state.t(), result=result))
        return result

    async def _run(
        self, state: RunState, mode: Mode, budget: Budget, started_at: datetime
    ) -> ResearchResult:
        attrs = {
            "run_id": state.run_id,
            "question": state.question,
            "mode": mode.value,
            # How Langfuse names, labels and shows this trace (ignored by the JSONL file).
            "langfuse.trace.name": f"research · {mode.value}",
            "langfuse.trace.input": state.question,
            "langfuse.trace.tags": [mode.value, "fake" if self.models.fake else "real"],
            "langfuse.trace.metadata.run_id": state.run_id,
        }
        with self.tracing.tracer.start_as_current_span("research.run", attributes=attrs) as span:
            cite_share = citation_share(budget, self.settings.citation_check)
            arm_allowance = Allowance.of(budget).minus(cite_share)
            if mode == Mode.MULTI:
                outcome = await run_multi(state, arm_allowance)
            else:
                if self.settings.single_style == "stepwise":
                    outcome = await run_stepwise(state, arm_allowance)
                elif self.settings.single_style == "ensemble":
                    outcome = await run_ensemble(state, arm_allowance)
                else:
                    outcome = await run_single(state, arm_allowance)
            draft = outcome.claims
            await state.emit(AnswerDrafted(run_id=state.run_id, t=state.t(), claims=draft))

            checks: list[ClaimCheck] = []
            kept, usage = draft, outcome.usage
            if self.settings.citation_check:
                found, cite_usage = await check_claims(state, draft, cite_share)
                usage = usage.plus(cite_usage)
                if found is not None:
                    rescued, checks = await rescue(state, draft, found)
                    kept = [
                        c
                        for c, k in zip(rescued, checks, strict=True)
                        if k.verdict != Verdict.UNSUPPORTED
                    ]
                    for claim, check in zip(rescued, checks, strict=True):
                        await state.emit(
                            ClaimChecked(run_id=state.run_id, t=state.t(), claim=claim, check=check)
                        )
            span.set_attributes(
                {
                    "requests": usage.requests,
                    "tool_calls": usage.tool_calls,
                    "input_tokens": usage.input_tokens,
                    "output_tokens": usage.output_tokens,
                    "claims.draft": len(draft),
                    "claims.kept": len(kept),
                    "budget_exhausted": state.exhausted,
                }
            )
            result = ResearchResult(
                run_id=state.run_id,
                question=state.question,
                mode=mode,
                model=self.models.model_name(Role.LEAD if mode == Mode.MULTI else Role.SINGLE),
                fake=self.models.fake,
                trace_id=format_trace_id(span.get_span_context().trace_id),
                plans=outcome.plans,
                reports=outcome.reports,
                draft_claims=draft,
                claims=kept,
                checks=checks,
                usage=usage,
                latency_s=state.t(),
                budget=budget,
                budget_exhausted=state.exhausted,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                calculations=list(state.calculations),
            )
            span.set_attribute("langfuse.trace.output", result.answer)
            return result

    async def stream(
        self, question: str, mode: Mode, *, budget: Budget | None = None
    ) -> AsyncIterator[ResearchEvent]:
        """The same run as `run`, as a stream of events ending with RunFinished or RunFailed."""
        queue: asyncio.Queue[ResearchEvent] = asyncio.Queue()
        task = asyncio.create_task(self.run(question, mode, budget=budget, on_event=queue.put))
        try:
            while True:
                event = await queue.get()
                yield event
                if isinstance(event, RunFinished | RunFailed):
                    return
        finally:
            task.cancel()  # a no-op once the run is done; stops it if the listener went away
            await asyncio.gather(task, return_exceptions=True)
