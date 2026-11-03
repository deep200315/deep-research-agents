"""Study contract: questions with gold answers, per-answer scores and the arm-vs-arm report."""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, model_validator

from app.schemas.corpus import DocId, Frozen
from app.schemas.research import Budget, Mode, Usage


class Dependency(StrEnum):
    """How much a question's subtasks depend on each other's results."""

    INDEPENDENT = "independent"  # subtasks can all run at once (breadth)
    PARTIAL = "partial"  # some subtasks need another one's answer first
    STRONG = "strong"  # a chain: each step needs the previous step's answer


class GoldFact(Frozen):
    """An atomic fact the answer must state. It counts if any alternative appears in the answer
    (case-insensitive, whitespace-normalised substring match)."""

    statement: str
    any_of: Annotated[list[Annotated[str, Field(min_length=1)]], Field(min_length=1)]


class GoldSource(Frozen):
    """A passage that supports the gold answer.

    Quoted (`passage`, verbatim from the document's text), or, where the publisher's terms forbid
    copies (RBI), located: a short paraphrase, the section and URL, and the passage's place in the
    document's whitespace-normalised text with its sha256, so the words can be recovered from the
    local corpus (`core.study.questions.resolve_sources`) and checked.
    """

    doc_id: DocId
    passage: Annotated[str, Field(min_length=20)] | None = None
    paraphrase: str | None = None
    section: str | None = None
    url: str | None = None
    start: Annotated[int, Field(ge=0)] | None = None
    end: Annotated[int, Field(gt=0)] | None = None
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None

    @model_validator(mode="after")
    def _quoted_or_located(self) -> "GoldSource":
        located = None not in (self.paraphrase, self.start, self.end, self.sha256)
        if self.passage is None and not located:
            raise ValueError("a source needs its passage, or a paraphrase with start, end, sha256")
        if located and self.end is not None and self.start is not None and self.end <= self.start:
            raise ValueError("end must be after start")
        return self


class StudyQuestion(Frozen):
    id: Annotated[str, Field(pattern=r"^q\d{3}$")]
    question: Annotated[str, Field(min_length=10)]
    dependency: Dependency
    topic: str
    subquestions: Annotated[list[str], Field(min_length=1)]  # gold decomposition
    gold_answer: str
    facts: Annotated[list[GoldFact], Field(min_length=1)]
    sources: Annotated[list[GoldSource], Field(min_length=1)]


JudgeLabel = Literal["correct", "partial", "incorrect"]


class JudgeVerdict(Frozen):
    label: JudgeLabel
    reason: str
    fake: bool  # True when the verdict came from the rule-based fake judge, not a model


class QuestionScore(Frozen):
    question_id: str
    mode: Mode
    dependency: Dependency
    fact_recall: Annotated[float, Field(ge=0, le=1)]
    facts_hit: list[str]
    judge: JudgeVerdict
    citation_precision: Annotated[float, Field(ge=0, le=1)] | None  # None when nothing was cited
    citation_recall: Annotated[float, Field(ge=0, le=1)]
    cited: int
    supported_rate: float | None
    usage: Usage
    latency_s: Annotated[float, Field(ge=0)]
    run_id: str
    error: str | None = None

    @property
    def correct(self) -> bool:
        return self.judge.label == "correct"


class StudyRunConfig(Frozen):
    name: Annotated[str, Field(min_length=1, max_length=80)]
    modes: Annotated[list[Mode], Field(min_length=1)] = Field(
        default_factory=lambda: [Mode.SINGLE, Mode.MULTI]
    )
    question_ids: list[str] | None = None  # None means all questions
    limit: Annotated[int, Field(gt=0)] | None = None
    concurrency: Annotated[int, Field(ge=1, le=16)] = 4
    budget: Budget

    @model_validator(mode="after")
    def _distinct_modes(self) -> "StudyRunConfig":
        if len(set(self.modes)) != len(self.modes):
            raise ValueError("modes must be distinct")
        return self


class Interval(Frozen):
    low: float
    high: float


class ArmSummary(Frozen):
    """One arm (mode) on one slice of questions ("all" or a dependency level)."""

    mode: Mode
    slice: Literal["all"] | Dependency
    n: int
    accuracy: float  # judge "correct" rate
    accuracy_ci: Interval  # 95% bootstrap interval
    fact_recall: float
    citation_precision: float | None
    citation_recall: float
    tokens_mean: float
    cost_usd_mean: float
    latency_s_mean: float
    latency_s_p95: float
    errors: int


class Comparison(Frozen):
    """Multi-agent vs single-agent on the same questions (paired)."""

    slice: Literal["all"] | Dependency
    n: int
    multi_wins: int  # multi correct, single not
    single_wins: int  # single correct, multi not
    ties: int
    accuracy_delta: float  # multi - single, in accuracy points (0..1 scale)
    accuracy_delta_ci: Interval  # 95% paired bootstrap interval
    relative_accuracy_change: float | None  # (multi - single) / single; None when single is 0
    token_ratio: float | None  # multi / single mean total tokens
    cost_ratio: float | None
    latency_ratio: float | None


class QuestionOutcome(Frozen):
    question_id: str
    dependency: Dependency
    question: str
    single: JudgeLabel
    multi: JudgeLabel
    single_tokens: int
    multi_tokens: int


class StudyReport(Frozen):
    run_id: str
    name: str
    created_at: datetime
    fake: bool  # True: produced with the fake LLM, so the numbers test the pipeline, not models
    model: str
    judge_model: str
    questions: int
    arms: list[ArmSummary]
    comparisons: list[Comparison]
    multi_wins: list[QuestionOutcome]
    multi_losses: list[QuestionOutcome]


class StudyRunSummary(Frozen):
    run_id: str
    name: str
    created_at: datetime
    status: Literal["running", "done", "failed"]
    fake: bool
    model: str
    questions: int
    error: str | None = None
