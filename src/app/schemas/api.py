"""Response shapes that only the API needs."""

from typing import Literal

from app.schemas.corpus import CorpusStats, DocumentRecord, Frozen
from app.schemas.research import ResearchEvent, ResearchResult


class Health(Frozen):
    status: Literal["ok"] = "ok"
    fake: bool


class BudgetStatus(Frozen):
    provider: Literal["fake", "openai", "azure"]
    model: str
    fake: bool
    hard_limit: int
    calls_used: int
    stopped_reason: str | None


class CorpusOverview(Frozen):
    stats: CorpusStats
    documents: list[DocumentRecord]


class ResearchRunDetail(Frozen):
    result: ResearchResult
    events: list[ResearchEvent]
