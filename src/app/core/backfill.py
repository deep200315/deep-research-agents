"""Backfills runs made before runlog (ENGINEERING.md §11) from what they left behind: the call
ledger, the OpenTelemetry trace file and the study results files. No model is called. A field that
cannot be recovered is null, with the reason in the manifest's `nulls`.
"""

import hashlib
import json
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from datetime import datetime
from pathlib import Path
from uuid import UUID

from runlog import (
    SCHEMA_VERSION,
    Api,
    CallRecord,
    DatasetInfo,
    ItemRecord,
    ModelRef,
    Tokens,
    cost_usd,
    start_run,
)
from runlog import Budget as LedgerBudget

from app.config import ROOT, Settings
from app.core.llm.budget import Ledger
from app.core.secret_scan import env_secrets
from app.core.study.questions import load_questions
from app.core.study_service import EXPERIMENT, StudyRunFile, study_item
from app.schemas.research import ResearchResult
from app.schemas.study import QuestionScore
from app.schemas.trace import SpanRecord

SMOKE_PROMPT = "Reply with the single word: ready"


def _clock(times: list[datetime]) -> Callable[[], datetime]:
    """Gives the run's real start first, then its real end for every later reading."""
    readings: Iterator[datetime] = iter(times[:1])

    def clock() -> datetime:
        return next(readings, times[-1])

    return clock


def _secrets(settings: Settings) -> list[str]:
    return [s.decode() for s in env_secrets(settings.azure_env_file)]


def _relative(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def backfill_smoke(
    settings: Settings,
    ledger: Ledger,
    deployments: Mapping[str, str],
    tokens: Mapping[str, Tokens],
    replies: Mapping[str, str],
) -> Path:
    """One run for the one-call smoke tests on the ledger. `tokens` and `replies` (per role) are
    what `dra smoke` printed: the ledger itself records only time, role, model and status."""
    entries = ledger.entries
    times = [entries[0].at, entries[-1].at]
    with start_run(
        root=settings.runs_dir,
        project="06-deep-research-agents",
        experiment="smoke",
        run_id=f"{times[0]:%Y%m%dT%H%M%SZ}-smoke-backfill",
        command=["dra", "smoke", "--role", "<role>"],
        config={
            "backfill": True,
            "source": "data/llm_ledger.json, plus tokens and replies as printed by `dra smoke`",
            "prompt": SMOKE_PROMPT,
        },
        models={
            e.purpose: ModelRef(provider="azure", deployment=deployments[e.purpose], model=e.model)
            for e in entries
        },
        budget=LedgerBudget(
            hard_limit=len(entries),
            ledger_path=_relative(settings.ledger_path),
            ledger_before=0,
            ledger_after=len(entries),
            note="one-call smoke tests run before runlog existed",
        ),
        secrets=_secrets(settings),
        clock=_clock(times),
    ) as run:
        run.note_null("calls.latency_ms", "not recorded before runlog existed")
        run.note_null("calls.request_id", "not recorded before runlog existed")
        for seq, entry in enumerate(entries, 1):
            role = entry.purpose
            cost, reason = cost_usd(tokens[role], None)
            run.add_call(
                CallRecord(
                    schema_version=SCHEMA_VERSION,
                    call_id=f"c{seq:06d}",
                    item_id=f"smoke-{role}",
                    arm=role,
                    role=role,
                    provider="azure",
                    deployment=deployments[role],
                    api=Api.CHAT,
                    real=True,
                    started_at=entry.at,
                    latency_ms=None,
                    http_status=entry.status,
                    tokens=tokens[role],
                    cost_usd=cost,
                    cost_null_reason=reason,
                    ledger_seq=seq,
                )
            )
            run.add_item(
                ItemRecord(
                    schema_version=SCHEMA_VERSION,
                    item_id=f"smoke-{role}",
                    arm=role,
                    input=SMOKE_PROMPT,
                    output=replies[role],
                    metrics={"replied": replies[role].strip().lower() == "ready"},
                    n_calls=1,
                    tokens=tokens[role],
                )
            )
        return run.dir


def _ids(path: Path) -> set[str]:
    return {json.loads(line)["id"] for line in path.read_text().splitlines() if line}


def _span_tokens(span: SpanRecord) -> Tokens:
    def count(key: str) -> int:
        value = span.attributes.get(key, 0)
        return int(value) if isinstance(value, int | float) else 0

    return Tokens(
        input=count("gen_ai.usage.input_tokens"), output=count("gen_ai.usage.output_tokens")
    )


def _read_lines[T](path: Path, parse: Callable[[str], T]) -> list[T]:
    return [parse(line) for line in path.read_text().splitlines() if line]


def backfill_study(settings: Settings, results_dir: Path, traces: Path, ledger_calls: int) -> Path:
    """One `single-vs-multi` run from a fake study's results files and its trace spans.
    `ledger_calls` is what the ledger showed while the study ran (a fake run spends none)."""
    run_file = StudyRunFile.model_validate_json((results_dir / "config.json").read_text())
    if not run_file.fake:
        raise ValueError("only fake studies are backfilled: a real one is logged as it runs")
    answers = _read_lines(results_dir / "answers.jsonl", ResearchResult.model_validate_json)
    scores = _read_lines(results_dir / "scores.jsonl", QuestionScore.model_validate_json)
    questions = {q.id: q for q in load_questions(settings.questions_dir)}
    by_text = {q.question: q.id for q in questions.values()}
    by_trace = {a.trace_id: a for a in answers if a.trace_id}
    by_item = {(by_text[a.question], a.mode): a for a in answers}

    spans: dict[tuple[str, str], list[SpanRecord]] = defaultdict(list)
    for span in _read_lines(traces, SpanRecord.model_validate_json):
        answer = by_trace.get(span.trace_id)
        if answer is not None and span.name.startswith("chat "):
            spans[(by_text[answer.question], answer.mode.value)].append(span)

    used = {s.question_id for s in scores}
    files = sorted(settings.questions_dir.glob("*.jsonl"))
    part = next(f for f in files if used <= _ids(f))
    times = [run_file.created_at, max(a.finished_at for a in answers)]
    with start_run(
        root=settings.runs_dir,
        project="06-deep-research-agents",
        experiment=EXPERIMENT,
        run_id=str(UUID(run_file.run_id)),
        command=["dra", "study", "run", "--name", run_file.config.name],
        config={
            "backfill": True,
            "source": f"{_relative(results_dir)} and {_relative(traces)}",
            "study": run_file.model_dump(mode="json"),
        },
        seed=0,
        dataset=DatasetInfo(
            name="dra-questions",
            version=part.stem,
            sha256=hashlib.sha256(part.read_bytes()).hexdigest(),
            item_count=len(used),
        ),
        models={
            role: ModelRef(provider="fake", deployment=f"fake-{role}")
            for role in ("lead", "subagent", "citation", "single", "judge")
        },
        budget=LedgerBudget(
            hard_limit=0,
            ledger_path=_relative(settings.ledger_path),
            ledger_before=ledger_calls,
            ledger_after=ledger_calls,
            note="fake LLM: no paid calls",
        ),
        secrets=_secrets(settings),
        clock=_clock(times),
        deltas=[("multi", "single")],
    ) as run:
        run.note_null(
            "calls (judge)",
            "the fake judge was not traced before runlog: its calls (one per non-empty answer) "
            "are not in calls.jsonl, and items' n_calls and tokens count research calls only",
        )
        n = 0
        for (item_id, arm), item_spans in sorted(spans.items()):
            for span in sorted(item_spans, key=lambda s: s.start):
                n += 1
                usage = _span_tokens(span)
                cost, reason = cost_usd(usage, None)
                run.add_call(
                    CallRecord(
                        schema_version=SCHEMA_VERSION,
                        call_id=f"c{n:06d}",
                        item_id=item_id,
                        arm=arm,
                        role=span.name.removeprefix("chat fake-"),
                        provider="fake",
                        deployment=span.name.removeprefix("chat "),
                        api=Api.CHAT,
                        real=False,
                        started_at=span.start,
                        latency_ms=span.duration_ms,
                        tokens=usage,
                        cost_usd=cost,
                        cost_null_reason=reason,
                    )
                )
        for score in sorted(scores, key=lambda s: (s.question_id, s.mode)):
            item_spans = spans[(score.question_id, score.mode.value)]
            totals = sum((_span_tokens(s) for s in item_spans), Tokens())
            run.add_item(
                study_item(
                    questions[score.question_id],
                    score.mode,
                    score,
                    by_item.get((score.question_id, score.mode)),
                    len(item_spans),
                    totals,
                    None,
                )
            )
        return run.dir
