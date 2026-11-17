"""Unit tests for the deterministic pieces: splitting, plan padding, claims, verdicts, budget
shares and the single agent's history compaction."""

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)

from app.core.agents.context import (
    Allowance,
    build_plan,
    citation_share,
    lead_share,
    to_claims,
)
from app.core.agents.fake import verdict
from app.core.agents.outputs import DraftClaim, Passage, SubtaskDraft
from app.core.agents.single import compactor
from app.core.agents.text import merge_claims, sentences, split_question
from app.schemas.corpus import HitSource, SearchHit
from app.schemas.research import Budget, Verdict

pytestmark = pytest.mark.unit

LONG = (
    "KYC is refreshed once in every two years for high risk customers. "
    "The Board shall approve the policy. Records shall be kept for five years. "
    "Rs. 10 lakh is the limit for small accounts."
)


def test_split_on_clauses_semicolons_and_question_words() -> None:
    q = "What is the KYC periodicity for high risk customers and what cooling-off period applies?"
    assert split_question(q) == [
        "What is the KYC periodicity for high risk customers",
        "what cooling-off period applies",
    ]
    assert len(split_question("Who issues the LODR rules; when was the KYC direction issued?")) == 2


def test_split_enumeration_respectively_and_comparison() -> None:
    q = "What is the KYC updation period for high, medium and low risk customers, respectively?"
    assert split_question(q) == [
        "What is the KYC updation period for high",
        "What is the KYC updation period for medium",
        "What is the KYC updation period for low risk customers",
    ]
    assert split_question("Compare the RBI balance sheet in 2022 with the one in 2023") == [
        "the RBI balance sheet in 2022",
        "the one in 2023",
    ]
    assert split_question("What is V-CIP?") == ["What is V-CIP"]


def test_sentences_keep_abbreviations_together() -> None:
    assert sentences(LONG)[-1] == "Rs. 10 lakh is the limit for small accounts."
    assert len(sentences(LONG)) == 4


def test_build_plan_pads_with_entity_focused_subtasks_and_caps() -> None:
    q = "What does Master Direction RBI/2016-17/11 say about KYC?"
    one = [SubtaskDraft(objective=q, queries=[q])]
    plan = build_plan(1, "r", one, q, first_id=1, min_subtasks=3, max_subtasks=5)
    assert [t.id for t in plan.subtasks] == ["s1", "s2", "s3"]
    assert "RBI/2016-17/11" in plan.subtasks[1].objective  # circular numbers first
    many = [SubtaskDraft(objective=f"objective number {i}", queries=["q"]) for i in range(7)]
    capped = build_plan(2, "r", many + many, q, first_id=4, min_subtasks=1, max_subtasks=5)
    assert [t.id for t in capped.subtasks] == ["s4", "s5", "s6", "s7", "s8"]


def _hit(cid: str, text: str) -> SearchHit:
    return SearchHit(
        chunk_id=cid,
        doc_id=cid.split("#")[0],
        title="KYC Direction",
        url="https://rbi.org.in/x",  # type: ignore[arg-type]
        text=text,
        score=1.0,
        via=HitSource.SEARCH,
    )


def test_to_claims_drops_unretrieved_citations_and_quotes_the_chunk() -> None:
    allowed = {"rbi-kyc-md-2016#0012": _hit("rbi-kyc-md-2016#0012", LONG)}
    drafts = [
        DraftClaim(
            text="High risk customers are updated every two years.",
            chunk_ids=["rbi-kyc-md-2016#0012", "made-up-doc#0001"],
        ),
        DraftClaim(text="Only an unretrieved source.", chunk_ids=["made-up-doc#0001"]),
    ]
    claims = to_claims(drafts, allowed)
    assert len(claims) == 1
    assert [c.chunk_id for c in claims[0].citations] == ["rbi-kyc-md-2016#0012"]
    assert claims[0].citations[0].quote.startswith("KYC is refreshed")


def test_merge_claims_dedupes_and_ranks_by_question() -> None:
    a = DraftClaim(text="KYC is updated every two years.", chunk_ids=["a-doc#0001"])
    b = DraftClaim(text="kyc is updated every two years", chunk_ids=["b-doc#0001"])
    c = DraftClaim(text="Unrelated sentence about pools.", chunk_ids=["c-doc#0001"])
    merged = merge_claims("How often is KYC updated?", [c, a, b])
    assert merged[0].chunk_ids == ["a-doc#0001", "b-doc#0001"]
    assert len(merged) == 2


def test_verdict_thresholds_and_numbers() -> None:
    text = "Updation is done at least once in every two years (2 years)."
    assert verdict("Updation is carried out once in every two years.", text)[0] == Verdict.SUPPORTED
    partial, reason = verdict("Updation is carried out once in every 3 years.", text)
    assert partial == Verdict.PARTIAL and "3" in reason
    assert verdict("Pool accounts are banned for lenders.", text)[0] == Verdict.UNSUPPORTED


def test_budget_shares_add_up() -> None:
    budget = Budget(max_requests=40, max_tool_calls=24, max_tokens=150_000)
    cite = citation_share(budget, enabled=True)
    arm = Allowance.of(budget).minus(cite)
    lead = lead_share(arm, max_rounds=2)
    pool = arm.minus(lead)
    assert (cite.requests, lead.requests, pool.requests) == (2, 4, 34)
    assert cite.tokens + lead.tokens + pool.tokens <= budget.max_tokens
    assert pool.tool_calls == 24
    assert pool.split(5).limits().request_limit == 6
    assert citation_share(budget, enabled=False).requests == 0


def test_compactor_shortens_seen_tool_results_only(monkeypatch: pytest.MonkeyPatch) -> None:
    old = [Passage(chunk_id="rbi-kyc-md-2016#0012", title="KYC", text=LONG)]
    new = [Passage(chunk_id="rbi-kyc-md-2016#0013", title="KYC", text=LONG)]
    messages: list[ModelMessage] = [
        ModelRequest.user_text_prompt("Question: how often is KYC updated for high risk?"),
        ModelResponse(parts=[ToolCallPart("web_search", {"query": "kyc"}, tool_call_id="a")]),
        ModelRequest(parts=[ToolReturnPart("web_search", old, tool_call_id="a")]),
        ModelResponse(parts=[ToolCallPart("graph_rag", {"query": "kyc"}, tool_call_id="b")]),
        ModelRequest(parts=[ToolReturnPart("graph_rag", new, tool_call_id="b")]),
    ]
    monkeypatch.setattr("app.core.agents.single.COMPACT_SENTENCES", 2)
    out = compactor("How often is KYC updated for high risk customers?")(messages)
    first = out[2].parts[0]
    last = out[4].parts[0]
    assert isinstance(first, ToolReturnPart) and isinstance(last, ToolReturnPart)
    assert isinstance(first.content, list)
    shortened = Passage.model_validate(first.content[0])
    assert shortened.chunk_id == "rbi-kyc-md-2016#0012" and shortened.title == "KYC"
    assert len(sentences(shortened.text)) == 2
    assert "two years for high risk" in shortened.text
    assert last.content == new  # not seen by the model yet
