"""Per-run state, budget shares and the helpers both arms use to turn model output into results."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from time import perf_counter
from typing import Annotated

from pydantic import Field
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RunUsage, UsageLimits

from app.config import Settings
from app.core.agents.outputs import DraftClaim, Passage, SubtaskDraft
from app.core.agents.text import best_sentences, default_queries, padding_objectives
from app.core.llm.models import ModelFactory, Role
from app.core.retrieval.base import ResearchTools
from app.core.tracing import Tracing
from app.schemas.corpus import Frozen, SearchHit
from app.schemas.research import (
    Budget,
    Calculation,
    Citation,
    Claim,
    ResearchEvent,
    ResearchPlan,
    SubagentReport,
    SubTask,
    ToolCalled,
    Usage,
)

EventSink = Callable[[ResearchEvent], Awaitable[None]]
MAX_CLAIMS = 8
CITATION_TOKEN_SHARE = 0.15
LEAD_TOKEN_SHARE = 0.20


class Allowance(Frozen):
    """A slice of a `Budget`. Unlike `Budget`, any part may be zero."""

    requests: Annotated[int, Field(ge=0)]
    tool_calls: Annotated[int, Field(ge=0)]
    tokens: Annotated[int, Field(ge=0)]

    @classmethod
    def of(cls, budget: Budget) -> "Allowance":
        return cls(
            requests=budget.max_requests,
            tool_calls=budget.max_tool_calls,
            tokens=budget.max_tokens,
        )

    @classmethod
    def used(cls, usage: Usage) -> "Allowance":
        return cls(requests=usage.requests, tool_calls=usage.tool_calls, tokens=usage.total_tokens)

    def minus(self, other: "Allowance") -> "Allowance":
        return Allowance(
            requests=max(0, self.requests - other.requests),
            tool_calls=max(0, self.tool_calls - other.tool_calls),
            tokens=max(0, self.tokens - other.tokens),
        )

    def capped(self, other: "Allowance") -> "Allowance":
        return Allowance(
            requests=min(self.requests, other.requests),
            tool_calls=min(self.tool_calls, other.tool_calls),
            tokens=min(self.tokens, other.tokens),
        )

    def split(self, n: int) -> "Allowance":
        return Allowance(
            requests=self.requests // n, tool_calls=self.tool_calls // n, tokens=self.tokens // n
        )

    def limits(self) -> UsageLimits:
        return UsageLimits(
            request_limit=self.requests,
            tool_calls_limit=self.tool_calls,
            total_tokens_limit=self.tokens,
        )


def citation_share(budget: Budget, enabled: bool) -> Allowance:
    """Reserved for the citation pass, in both arms: one request plus one for an output retry."""
    if not enabled:
        return Allowance(requests=0, tool_calls=0, tokens=0)
    share = Allowance(
        requests=2, tool_calls=0, tokens=int(budget.max_tokens * CITATION_TOKEN_SHARE)
    )
    return share.capped(Allowance.of(budget))


def lead_share(allowance: Allowance, max_rounds: int) -> Allowance:
    """Reserved for the lead: one plan, one review per round, one spare for an output retry."""
    share = Allowance(
        requests=max_rounds + 2, tool_calls=0, tokens=int(allowance.tokens * LEAD_TOKEN_SHARE)
    )
    return share.capped(allowance)


@dataclass
class RunState:
    """Everything one research run shares across its agents."""

    run_id: str
    question: str
    settings: Settings
    tools: ResearchTools
    models: ModelFactory
    tracing: Tracing
    on_event: EventSink | None = None
    started: float = field(default_factory=perf_counter)
    retrieved: dict[str, SearchHit] = field(default_factory=dict)
    calculations: list[Calculation] = field(default_factory=list)
    exhausted: bool = False
    sampling: ModelSettings | None = None  # per-attempt temperature and seed (ensemble)

    def t(self) -> float:
        return perf_counter() - self.started

    async def emit(self, event: ResearchEvent) -> None:
        if self.on_event is not None:
            await self.on_event(event)

    def usage(self, run_usage: RunUsage, role: Role) -> Usage:
        """An agent's usage, priced for the model that role runs on."""
        return self.models.usage(
            requests=run_usage.requests,
            tool_calls=run_usage.tool_calls,
            input_tokens=run_usage.input_tokens,
            output_tokens=run_usage.output_tokens,
            role=role,
        )


@dataclass
class AgentDeps:
    """What one agent's tools see: the run, the agent's label, and what this agent retrieved."""

    run: RunState
    agent: str
    seen: dict[str, SearchHit] = field(default_factory=dict)

    async def record(self, tool: str, query: str, hits: Sequence[SearchHit]) -> list[Passage]:
        for hit in hits:
            self.seen[hit.chunk_id] = hit
            self.run.retrieved[hit.chunk_id] = hit
        await self.run.emit(
            ToolCalled(
                run_id=self.run.run_id,
                t=self.run.t(),
                agent=self.agent,
                tool=tool,
                query=query,
                hits=len(hits),
            )
        )
        return [Passage(chunk_id=h.chunk_id, title=h.title, text=h.text) for h in hits]


class Outcome(Frozen):
    """What an arm hands back before the citation pass."""

    plans: list[ResearchPlan]
    reports: list[SubagentReport]
    claims: list[Claim]
    usage: Usage


def to_claims(
    drafts: Sequence[DraftClaim], allowed: Mapping[str, SearchHit], cap: int = MAX_CLAIMS
) -> list[Claim]:
    """Model claims -> `Claim`s. Citations to chunks not in `allowed` are dropped, and so is a
    claim left with none. The quote is the cited chunk's sentence closest to the claim."""
    claims: list[Claim] = []
    for draft in drafts[:cap]:
        citations = [
            Citation(
                chunk_id=hit.chunk_id,
                doc_id=hit.doc_id,
                title=hit.title,
                url=str(hit.url),
                quote=" ".join(best_sentences(hit.text, draft.text, 1)),
            )
            for cid in dict.fromkeys(draft.chunk_ids)
            if (hit := allowed.get(cid)) is not None
        ]
        if citations and draft.text.strip():
            claims.append(
                Claim(id=f"c{len(claims) + 1}", text=draft.text.strip(), citations=citations)
            )
    return claims


def build_plan(
    round_: int,
    rationale: str,
    drafts: Sequence[SubtaskDraft],
    question: str,
    *,
    first_id: int,
    min_subtasks: int,
    max_subtasks: int,
) -> ResearchPlan:
    """Dedupe, cap at `max_subtasks`, then pad up to `min_subtasks` (entity-focused first)."""
    picked: dict[str, SubtaskDraft] = {}
    for d in drafts:
        picked.setdefault(d.objective.strip().lower(), d)
    subtasks = list(picked.values())[:max_subtasks]
    for objective in padding_objectives(question):
        if len(subtasks) >= min_subtasks:
            break
        if objective.lower() not in picked:
            picked[objective.lower()] = SubtaskDraft(
                objective=objective, queries=default_queries(objective)
            )
            subtasks.append(picked[objective.lower()])
    return ResearchPlan(
        round=round_,
        rationale=rationale,
        subtasks=[
            SubTask(id=f"s{first_id + i}", objective=d.objective, queries=d.queries[:4])
            for i, d in enumerate(subtasks)
        ],
    )
