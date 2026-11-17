"""Research contract: plans, subagent reports, claims, citation checks, results and live events.

An answer is a list of claims. Every claim cites at least one chunk; the citation agent checks each
one against the cited text, and unsupported claims are dropped from the rendered answer (they stay
in `checks` so nothing is hidden).
"""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, computed_field

from app.schemas.corpus import ChunkId, DocId, Frozen, link_allowed


class Mode(StrEnum):
    SINGLE = "single"
    MULTI = "multi"


class Budget(Frozen):
    """Per-answer budget. Both arms get the same one; the multi-agent arm splits it."""

    max_requests: Annotated[int, Field(gt=0)]
    max_tool_calls: Annotated[int, Field(gt=0)]
    max_tokens: Annotated[int, Field(gt=0)]


class Usage(Frozen):
    requests: Annotated[int, Field(ge=0)] = 0
    tool_calls: Annotated[int, Field(ge=0)] = 0
    input_tokens: Annotated[int, Field(ge=0)] = 0
    output_tokens: Annotated[int, Field(ge=0)] = 0
    cost_usd: Annotated[float, Field(ge=0)] = 0.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def plus(self, other: "Usage") -> "Usage":
        return Usage(
            requests=self.requests + other.requests,
            tool_calls=self.tool_calls + other.tool_calls,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
        )


class SubTask(Frozen):
    id: Annotated[str, Field(pattern=r"^s\d{1,2}$")]
    objective: Annotated[str, Field(min_length=3)]
    queries: Annotated[list[str], Field(min_length=1, max_length=4)]


class ResearchPlan(Frozen):
    round: Annotated[int, Field(ge=1, le=3)]
    rationale: str
    subtasks: Annotated[list[SubTask], Field(min_length=1, max_length=5)]


class Citation(Frozen):
    chunk_id: ChunkId
    doc_id: DocId
    title: str
    url: str
    quote: str = ""  # the supporting span, copied from the chunk text

    @computed_field  # type: ignore[prop-decorator]
    @property
    def link_allowed(self) -> bool:
        return link_allowed(self.url)


class Claim(Frozen):
    id: Annotated[str, Field(pattern=r"^c\d{1,3}$")]
    text: Annotated[str, Field(min_length=1)]
    citations: Annotated[list[Citation], Field(min_length=1)]


class SubagentReport(Frozen):
    subtask_id: str
    objective: str
    summary: str
    claims: list[Claim]
    usage: Usage
    latency_s: Annotated[float, Field(ge=0)]
    error: str | None = None


class Verdict(StrEnum):
    SUPPORTED = "supported"
    PARTIAL = "partial"
    UNSUPPORTED = "unsupported"


class ClaimCheck(Frozen):
    claim_id: str
    verdict: Verdict
    chunk_ids: list[ChunkId]
    reason: str


class Calculation(Frozen):
    """One use of the calculator: what it was for, the expression and the exact result."""

    label: str
    expression: str
    result: str
    # Where its numbers come from: "question", chunk ids read in the run, "calculation".
    sources: list[str] = Field(default_factory=list)


class ResearchResult(Frozen):
    run_id: str
    question: str
    mode: Mode
    model: str
    fake: bool
    trace_id: str | None = None
    plans: list[ResearchPlan] = Field(default_factory=list)
    reports: list[SubagentReport] = Field(default_factory=list)
    draft_claims: list[Claim] = Field(default_factory=list)  # before the citation check
    claims: list[Claim] = Field(default_factory=list)  # kept after the citation check
    checks: list[ClaimCheck] = Field(default_factory=list)
    usage: Usage
    latency_s: Annotated[float, Field(ge=0)]
    budget: Budget
    budget_exhausted: bool = False
    started_at: datetime
    finished_at: datetime
    error: str | None = None
    calculations: list[Calculation] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def answer(self) -> str:
        """The rendered answer: kept claims in order, each followed by its citation numbers."""
        numbers: dict[str, int] = {}
        parts: list[str] = []
        for claim in self.claims:
            refs = []
            for c in claim.citations:
                numbers.setdefault(c.chunk_id, len(numbers) + 1)
                refs.append(f"[{numbers[c.chunk_id]}]")
            parts.append(f"{claim.text} {''.join(dict.fromkeys(refs))}")
        text = " ".join(parts)
        if self.calculations:
            worked = "; ".join(
                f"{c.label}: {c.expression} = {c.result}"
                + (f" (from {', '.join(c.sources)})" if c.sources else "")
                for c in self.calculations
            )
            text = f"{text}\n\nWorked out with the calculator: {worked}." if text else worked
        return text

    @computed_field  # type: ignore[prop-decorator]
    @property
    def unconfirmed_claims(self) -> list[Claim]:
        """Draft claims the citation check did not keep: shown to readers as "not confirmed by
        the cited passages", never part of `answer` (which the study's judge grades)."""
        kept = {c.id for c in self.claims}
        return [c for c in self.draft_claims if c.id not in kept]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cited_chunk_ids(self) -> list[str]:
        return list(dict.fromkeys(c.chunk_id for claim in self.claims for c in claim.citations))

    @computed_field  # type: ignore[prop-decorator]
    @property
    def supported_rate(self) -> float | None:
        if not self.checks:
            return None
        ok = sum(1 for c in self.checks if c.verdict == Verdict.SUPPORTED)
        return ok / len(self.checks)


class ResearchRequest(Frozen):
    question: Annotated[str, Field(min_length=5, max_length=1000)]
    mode: Mode = Mode.MULTI


class ResearchRunSummary(Frozen):
    run_id: str
    question: str
    mode: Mode
    fake: bool
    created_at: datetime
    latency_s: float
    total_tokens: int
    claims: int
    supported_rate: float | None
    error: str | None


# Live events, streamed as server-sent events while a run is in progress.


class _Event(Frozen):
    run_id: str
    t: Annotated[float, Field(ge=0)]  # seconds since the run started


class RunStarted(_Event):
    kind: Literal["run_started"] = "run_started"
    question: str
    mode: Mode
    budget: Budget


class PlanMade(_Event):
    kind: Literal["plan"] = "plan"
    plan: ResearchPlan


class SubagentStarted(_Event):
    kind: Literal["subagent_started"] = "subagent_started"
    round: int
    subtask: SubTask


class ToolCalled(_Event):
    kind: Literal["tool_call"] = "tool_call"
    agent: str  # "lead", "single", "citation" or a subtask id such as "s2"
    tool: str
    query: str
    hits: int


class SubagentFinished(_Event):
    kind: Literal["subagent_finished"] = "subagent_finished"
    report: SubagentReport


class AnswerDrafted(_Event):
    kind: Literal["answer_drafted"] = "answer_drafted"
    claims: list[Claim]


class ClaimChecked(_Event):
    kind: Literal["claim_checked"] = "claim_checked"
    claim: Claim
    check: ClaimCheck


class RunFinished(_Event):
    kind: Literal["run_finished"] = "run_finished"
    result: ResearchResult


class RunFailed(_Event):
    kind: Literal["run_failed"] = "run_failed"
    error: str


ResearchEvent = Annotated[
    RunStarted
    | PlanMade
    | SubagentStarted
    | ToolCalled
    | SubagentFinished
    | AnswerDrafted
    | ClaimChecked
    | RunFinished
    | RunFailed,
    Field(discriminator="kind"),
]
