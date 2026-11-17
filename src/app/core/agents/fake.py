"""Deterministic stand-ins for every model role, so the whole system runs with no model at all.

Each function is a PydanticAI `FunctionDef`: it reads the prompt and the tool results from the
message history and answers with tool calls or a structured output, by plain word overlap.
"""

import re

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo

from app.core.agents.outputs import (
    CheckDraft,
    CheckReport,
    DraftClaim,
    Findings,
    FindingView,
    Passage,
    PlanDraft,
    Review,
    SubQuestions,
    SubtaskDraft,
)
from app.core.agents.prompts import CHECK_ITEMS, FINDINGS, JSON_MARKER, PASSAGES
from app.core.agents.text import (
    content_words,
    default_queries,
    entities,
    keywords,
    merge_claims,
    numbers,
    overlap,
    sentences,
    split_question,
)
from app.core.agents.tools import TOOL_NAMES
from app.schemas.corpus import Frozen
from app.schemas.research import Verdict

_QUESTION = re.compile(r"^Question: (.+)$", re.M)
_OBJECTIVE = re.compile(r"^Objective: (.+)$", re.M)
_ROUND = re.compile(r"^Round: (\d+) of (\d+)", re.M)
_NUMBERED = re.compile(r"^\d+\. (.+)$", re.M)
SUPPORTED_AT = 0.6
PARTIAL_AT = 0.3


def _prompts(messages: list[ModelMessage]) -> list[str]:
    return [
        p.content
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, UserPromptPart) and isinstance(p.content, str)
    ]


def _find(messages: list[ModelMessage], pattern: re.Pattern[str]) -> re.Match[str]:
    for prompt in reversed(_prompts(messages)):
        if m := pattern.search(prompt):
            return m
    raise ValueError(f"no {pattern.pattern!r} in the prompt")


def _json_block(messages: list[ModelMessage]) -> str:
    return next(p for p in reversed(_prompts(messages)) if JSON_MARKER in p).split(JSON_MARKER)[1]


def _searches(messages: list[ModelMessage]) -> list[ToolCallPart]:
    return [
        p
        for m in messages
        if isinstance(m, ModelResponse)
        for p in m.parts
        if isinstance(p, ToolCallPart) and p.tool_name in TOOL_NAMES
    ]


def _passages(messages: list[ModelMessage]) -> list[Passage]:
    out: list[Passage] = []
    for m in messages:
        if not isinstance(m, ModelRequest):
            continue
        for p in m.parts:
            if isinstance(p, ToolReturnPart) and p.tool_name in TOOL_NAMES:
                items = p.content if isinstance(p.content, list) else [p.content]
                out += [Passage.model_validate(i) for i in items if i is not None]
    return out


def _call(tool: str, query: str) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(tool, {"query": query})])


def _output(info: AgentInfo, value: Frozen) -> ModelResponse:
    return ModelResponse(
        parts=[ToolCallPart(info.output_tools[0].name, value.model_dump(mode="json"))]
    )


def _answer(query: str, passages: list[Passage], n: int = 2) -> list[DraftClaim]:
    """The n sentences sharing most content words with the query, each citing its chunk."""
    words = content_words(query)
    need = min(2, len(words))
    seen: set[str] = set()
    scored: list[tuple[int, int, str, str]] = []
    for p in passages:
        for s in sentences(p.text):
            if s.lower() in seen:
                continue
            seen.add(s.lower())
            score = len(words & content_words(s))
            if score >= max(need, 1):
                scored.append((-score, len(scored), s, p.chunk_id))
    return [DraftClaim(text=s, chunk_ids=[cid]) for _, _, s, cid in sorted(scored)[:n]]


def lead_plan(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Split the question by its own structure; the caller pads and caps the plan."""
    subs = split_question(_find(messages, _QUESTION).group(1))
    plan = PlanDraft(
        rationale=f"The question has {len(subs)} part(s); each part is one subtask.",
        subtasks=[SubtaskDraft(objective=s, queries=default_queries(s)) for s in subs],
    )
    return _output(info, plan)


def subagent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """web_search(objective), then graph_rag(objective), then the best 1-2 sentences."""
    objective = _find(messages, _OBJECTIVE).group(1)
    if any("Passages you read" in p for p in _prompts(messages)):
        read = PASSAGES.validate_json(_json_block(messages))
        claims = _answer(objective, read)
        return _output(
            info, Findings(summary=f"Found {len(claims)} sentence(s) in time.", claims=claims)
        )
    done = {c.tool_name for c in _searches(messages)}
    for tool in ("web_search", "graph_rag"):
        if tool not in done:
            return _call(tool, objective)
    claims = _answer(objective, _passages(messages))
    summary = (
        f"Found {len(claims)} relevant sentence(s) in the retrieved passages."
        if claims
        else "Not found in the retrieved passages."
    )
    return _output(info, Findings(summary=summary, claims=claims))


def _follow_ups(findings: list[FindingView]) -> list[SubtaskDraft]:
    """Retry each empty subtask with entities that other findings turned up."""
    known = entities(" ".join(c.text for f in findings for c in f.claims))
    out: list[SubtaskDraft] = []
    for f in findings:
        new = [e for e in known if e.lower() not in f.objective.lower()][:3]
        if f.claims or f.error or not new:
            continue
        objective = f"{f.objective} (using: {', '.join(new)})"
        query = " ".join([*new, *keywords(f.objective, 5)])
        out.append(SubtaskDraft(objective=objective, queries=[query]))
    return out


def lead_review(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Dedupe the findings' claims, most relevant first; follow up on empty subtasks."""
    question = _find(messages, _QUESTION).group(1)
    round_, max_rounds = (int(g) for g in _find(messages, _ROUND).groups())
    findings = FINDINGS.validate_json(_json_block(messages))
    claims = merge_claims(question, [c for f in findings for c in f.claims])
    follow = _follow_ups(findings) if round_ < max_rounds else []
    rationale = f"{len(claims)} claim(s) from {len(findings)} finding(s)." + (
        f" {len(follow)} subtask(s) need another round." if follow else ""
    )
    return _output(info, Review(rationale=rationale, claims=claims, follow_up=follow))


def verdict(claim: str, cited_text: str) -> tuple[Verdict, str]:
    """Supported: >= 60% of the claim's content words and every number are in the cited text.
    Partial: >= 30% of the words. Otherwise unsupported."""
    ratio = overlap(claim, cited_text)
    missing = sorted(numbers(claim) - numbers(cited_text))
    reason = f"{ratio:.0%} of the claim's content words are in the cited text" + (
        f"; numbers not found: {', '.join(missing)}" if missing else ""
    )
    if ratio >= SUPPORTED_AT and not missing:
        return Verdict.SUPPORTED, reason
    if ratio >= PARTIAL_AT:
        return Verdict.PARTIAL, reason
    return Verdict.UNSUPPORTED, reason


def citation(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    checks: list[CheckDraft] = []
    for item in CHECK_ITEMS.validate_json(_json_block(messages)):
        v, reason = verdict(item.text, " ".join(s.text for s in item.sources))
        checks.append(CheckDraft(claim_id=item.claim_id, verdict=v, reason=reason))
    return _output(info, CheckReport(checks=checks))


def single(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Plan with the same splitter, then web_search + graph_rag per sub-question in order, then
    answer the same way the subagents and the lead do."""
    question = _find(messages, _QUESTION).group(1)
    if info.output_tools[0].name == "submit_plan":
        return _output(info, SubQuestions(sub_questions=split_question(question)))
    if any(p.startswith("Question: ") and "Passages you read" in p for p in _prompts(messages)):
        # The write-up after the budget ran out: answer from the passages it was given.
        read = PASSAGES.validate_json(_json_block(messages))
        subs = split_question(question)
        claims = merge_claims(question, [c for sq in subs for c in _answer(sq, read)])
        summary = f"Answered from {len(claims)} sentence(s) in the passages read in time."
        return _output(info, Findings(summary=summary, claims=claims))
    plan = next(p for p in reversed(_prompts(messages)) if p.startswith("Sub-questions:"))
    subs = _NUMBERED.findall(plan)
    calls = [c for c in _searches(messages) if c.tool_name in ("web_search", "graph_rag")]
    if len(calls) < 2 * len(subs):
        tool = "web_search" if len(calls) % 2 == 0 else "graph_rag"
        return _call(tool, subs[len(calls) // 2])
    passages = _passages(messages)
    claims = merge_claims(question, [c for sq in subs for c in _answer(sq, passages)])
    summary = (
        f"Answered from {len(claims)} sentence(s) across {len(subs)} sub-question(s)."
        if claims
        else "Not found in the retrieved passages."
    )
    return _output(info, Findings(summary=summary, claims=claims))
