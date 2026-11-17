"""Records every model call of an experiment run through runlog (ENGINEERING.md §11).

A runner opens a `CallScope` (run, item, arm) around each piece of work; every model call made
inside it, real or fake, becomes one `CallRecord`. For a real call the ledger slot is taken first,
so the record carries its `ledger_seq`, and the budgeted HTTP transport fills in what only it sees:
status, request id, usage and the raw bodies. Outside a scope (ad-hoc questions) nothing is logged.
"""

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from runlog import Run, Tokens
from runlog.core.writer import Call

from app.core.llm.budget import CallBudget


@dataclass
class CallScope:
    run: Run
    item_id: str | None
    arm: str | None
    call_ids: list[str] = field(default_factory=list)
    tokens: Tokens = field(default_factory=Tokens)


@dataclass
class HttpFacts:
    """What the transport saw for one real request."""

    ledger_index: int | None = None
    sent: bool = False
    status: int | None = None
    request_id: str | None = None
    request_body: Any = None
    response_body: Any = None
    tokens: Tokens | None = None
    usage_error: str | None = None
    fingerprint: str | None = None  # the backend build; a change can change the answers
    rate_limit: dict[str, str] = field(default_factory=dict)  # x-ratelimit-remaining-* headers


_scope: ContextVar[CallScope | None] = ContextVar("dra_call_scope", default=None)
http_facts: ContextVar[HttpFacts | None] = ContextVar("dra_http_facts", default=None)


@contextmanager
def call_scope(run: Run, *, item_id: str | None, arm: str | None) -> Iterator[CallScope]:
    scope = CallScope(run=run, item_id=item_id, arm=arm)
    token = _scope.set(scope)
    try:
        yield scope
    finally:
        _scope.reset(token)


@dataclass
class RecordedCall:
    call: Call
    facts: HttpFacts
    real: bool
    # For fake calls, or when a real reply's usage shape is unknown: what the model layer parsed.
    fallback_tokens: Tokens = field(default_factory=Tokens)
    fallback_request: Any = None
    fallback_response: Any = None


@asynccontextmanager
async def recorded_call(
    *, role: str, provider: str, deployment: str, real: bool, budget: CallBudget
) -> AsyncIterator[RecordedCall | None]:
    scope = _scope.get()
    if scope is None:
        yield None
        return
    facts = HttpFacts()
    if real:  # count before sending; refused calls never get a record
        facts.ledger_index = budget.reserve(role, deployment)
    token = http_facts.set(facts)
    try:
        async with scope.run.acall(
            role=role,
            provider=provider,
            deployment=deployment,
            api="chat",
            item_id=scope.item_id,
            arm=scope.arm,
            real=real,
            ledger_seq=None if facts.ledger_index is None else facts.ledger_index + 1,
        ) as call:
            scope.call_ids.append(call.call_id)
            handle = RecordedCall(call=call, facts=facts, real=real)
            try:
                yield handle
            finally:
                _finish(handle, scope)
    finally:
        http_facts.reset(token)


def _finish(handle: RecordedCall, scope: CallScope) -> None:
    facts, call = handle.facts, handle.call
    if facts.status is not None:
        call.set_http_status(facts.status)
    if facts.request_id:
        call.set_request_id(facts.request_id)
    if facts.fingerprint:
        scope.run.log(
            "debug", "system_fingerprint", call_id=call.call_id, fingerprint=facts.fingerprint
        )
    if facts.rate_limit:
        scope.run.log("debug", "rate_limit", call_id=call.call_id, **facts.rate_limit)
    if facts.usage_error:
        scope.run.log(
            "warning", "usage_shape_unknown", call_id=call.call_id, detail=facts.usage_error
        )
    tokens = facts.tokens if facts.tokens is not None else handle.fallback_tokens
    call.set_usage(tokens)
    scope.tokens = scope.tokens + tokens
    if scope.run.manifest.log_payloads:
        if handle.real:
            call.payload(facts.request_body, facts.response_body)
        else:
            call.payload(handle.fallback_request, handle.fallback_response)
