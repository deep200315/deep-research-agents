"""What the agents' models see from tools and must return. Internal to the agents package.

Models cite chunk ids only; the code turns them into full `Citation`s from what was retrieved,
so a model can never cite a passage nobody fetched.
"""

from typing import Annotated

from pydantic import Field

from app.schemas.corpus import Frozen
from app.schemas.research import Verdict


class Passage(Frozen):
    """One retrieved passage, as a tool returns it to a model."""

    chunk_id: str
    title: str
    text: str


class DraftClaim(Frozen):
    text: Annotated[
        str, Field(min_length=1, description="One short factual sentence, copied facts exact.")
    ]
    chunk_ids: Annotated[
        list[str],
        Field(min_length=1, description="chunk_id of every retrieved passage that states it."),
    ]


class SubtaskDraft(Frozen):
    objective: Annotated[
        str, Field(min_length=3, description="Self-contained goal for one researcher.")
    ]
    queries: Annotated[list[str], Field(min_length=1, max_length=4)]


class PlanDraft(Frozen):
    rationale: str
    subtasks: Annotated[list[SubtaskDraft], Field(min_length=1)]


class Findings(Frozen):
    summary: Annotated[str, Field(description='Two or three sentences, or "Not found".')]
    claims: list[DraftClaim]


class Review(Frozen):
    rationale: str
    claims: list[DraftClaim]
    follow_up: list[SubtaskDraft] = Field(
        default_factory=list, description="Further subtasks; empty when the answer is complete."
    )


class SubQuestions(Frozen):
    sub_questions: Annotated[list[Annotated[str, Field(min_length=3)]], Field(min_length=1)]


class CheckDraft(Frozen):
    claim_id: str
    verdict: Verdict
    reason: str


class CheckReport(Frozen):
    checks: list[CheckDraft]


class FindingView(Frozen):
    """One subagent report as the lead sees it."""

    subtask_id: str
    objective: str
    summary: str
    claims: list[DraftClaim]
    error: str | None = None


class CheckItem(Frozen):
    """One claim and the full text of the passages it cites, as the citation agent sees it."""

    claim_id: str
    text: str
    sources: list[Passage]
