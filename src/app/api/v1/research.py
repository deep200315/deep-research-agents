from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from fastapi.sse import EventSourceResponse, ServerSentEvent

from app.api.deps import ServicesDep
from app.schemas.api import ResearchRunDetail
from app.schemas.research import Mode, ResearchRequest, ResearchResult, ResearchRunSummary
from app.schemas.trace import SpanRecord

router = APIRouter(prefix="/research", tags=["research"])


@router.post("")
async def ask(body: ResearchRequest, services: ServicesDep) -> ResearchResult:
    return await services.ask.ask(body.question, body.mode)


@router.get("/stream", response_class=EventSourceResponse)
async def stream(
    question: Annotated[str, Query(min_length=5, max_length=1000)],
    services: ServicesDep,
    mode: Mode = Mode.MULTI,
) -> AsyncIterator[ServerSentEvent]:
    async for event in services.ask.stream(question, mode):
        yield ServerSentEvent(raw_data=event.model_dump_json(), event=event.kind)


@router.get("")
def list_runs(
    services: ServicesDep, limit: Annotated[int, Query(gt=0, le=500)] = 50
) -> list[ResearchRunSummary]:
    return services.runs.list_research(limit)


@router.get("/{run_id}")
def get_run(run_id: str, services: ServicesDep) -> ResearchRunDetail:
    found = services.runs.get_research(run_id)
    if found is None:
        raise HTTPException(404, f"no research run {run_id}")
    result, events = found
    return ResearchRunDetail(result=result, events=events)


@router.get("/{run_id}/spans")
def get_spans(run_id: str, services: ServicesDep) -> list[SpanRecord]:
    found = services.runs.get_research(run_id)
    if found is None:
        raise HTTPException(404, f"no research run {run_id}")
    trace_id = found[0].trace_id
    return services.tracing.spans_for_trace(trace_id) if trace_id else []
