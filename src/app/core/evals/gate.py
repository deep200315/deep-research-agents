"""The eval regression gate (ENGINEERING.md §13), driven by `evals/thresholds.yaml`.

1. Re-score each committed study: rebuild its report from the committed runlog records
   (`results/single-vs-multi/<run>/items.jsonl` and `calls.jsonl`) with the same metric code, and
   require it to equal the committed `results/study-reports/<run>/report.json`. Then check the
   committed real calls against the ledger delta, and every bound on the study's metrics.
2. Run the offline fixture study (fake LLM, `evals/fixtures/`), require its report to equal
   `evals/expected/fixture_report.json` apart from wall-clock fields, validate its runlog record,
   and check its bounds.
"""

import asyncio
import json
import shutil
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import pydantic_ai
import yaml
from pydantic import Field
from runlog import CallRecord, ItemRecord
from runlog.core.validate import validate_run

from app.config import ROOT, Settings
from app.core.corpus.chunk import chunk_text
from app.core.corpus.store import CorpusStore
from app.core.llm.budget import CallBudget
from app.core.llm.models import ModelFactory, Role
from app.core.research_service import ResearchService
from app.core.retrieval.index import load_toolbox
from app.core.run_store import RunStore
from app.core.study.judge import Judge
from app.core.study.questions import load_questions
from app.core.study.report import build_report
from app.core.study_service import EXPERIMENT, StudyService
from app.core.tracing import Tracing
from app.db.session import Database
from app.schemas.corpus import Frozen
from app.schemas.research import Budget, Mode, Usage
from app.schemas.study import (
    JudgeVerdict,
    QuestionScore,
    StudyQuestion,
    StudyReport,
    StudyRunConfig,
)

# Wall-clock and identity fields differ between runs of the same deterministic study.
VOLATILE = frozenset({"run_id", "created_at", "latency_s_mean", "latency_s_p95", "latency_ratio"})


class Bound(Frozen):
    metric: str  # "arm.<mode>.<slice>.<field>" or "comparison.<slice>.<field>", ".low"/".high"
    min: float | None = None
    max: float | None = None
    why: str


class CommittedStudy(Frozen):
    run_id: str
    bounds: list[Bound]


class FixtureStudy(Frozen):
    expected: str  # relative to the repository root
    bounds: list[Bound]


class SearchTest(Frozen):
    run: str  # results/retrieval/<run>: EVALS.md's search-test table must equal its table
    min_all_found: Annotated[float, Field(ge=0, le=1)]  # the default method's floor
    why: str


class Thresholds(Frozen):
    tolerance: Annotated[float, Field(ge=0)]
    scorecard_run_id: str  # whose results table EVALS.md must hold, exactly as generated
    committed: list[CommittedStudy]
    fixture: FixtureStudy
    search_test: SearchTest | None = None

    @classmethod
    def load(cls, path: Path) -> "Thresholds":
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


class Check(Frozen):
    name: str
    ok: bool
    detail: str


def metric(report: StudyReport, path: str) -> float | None:
    """A number in a report, by path: `arm.multi.independent.accuracy`,
    `comparison.strong.accuracy_delta_ci.high`, `comparison.all.token_ratio`."""
    kind, *rest = path.split(".")
    if kind == "arm":
        mode, slice_, *fields = rest
        node: Any = next(a for a in report.arms if a.mode.value == mode and str(a.slice) == slice_)
    elif kind == "comparison":
        slice_, *fields = rest
        node = next(c for c in report.comparisons if str(c.slice) == slice_)
    else:
        raise ValueError(f"unknown metric path {path!r}")
    for field in fields:
        node = getattr(node, field)
    return None if node is None else float(node)


def check_bounds(report: StudyReport, bounds: list[Bound], prefix: str) -> list[Check]:
    checks = []
    for bound in bounds:
        value = metric(report, bound.metric)
        ok = value is not None and (bound.min is None or value >= bound.min)
        ok = ok and (bound.max is None or (value is not None and value <= bound.max))
        limits = " and ".join(
            part
            for part in (
                f">= {bound.min}" if bound.min is not None else "",
                f"<= {bound.max}" if bound.max is not None else "",
            )
            if part
        )
        checks.append(
            Check(name=f"{prefix}: {bound.metric}", ok=ok, detail=f"{value} (needs {limits})")
        )
    return checks


def differences(expected: Any, actual: Any, tolerance: float, path: str = "") -> list[str]:
    """Where two report JSON trees differ, ignoring VOLATILE fields; numbers within tolerance."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        out: list[str] = []
        for key in sorted(expected.keys() | actual.keys()):
            if key in VOLATILE:
                continue
            out += differences(expected.get(key), actual.get(key), tolerance, f"{path}.{key}")
        return out
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f"{path}: {len(expected)} items expected, {len(actual)} found"]
        return [
            d
            for i, (e, a) in enumerate(zip(expected, actual, strict=True))
            for d in differences(e, a, tolerance, f"{path}[{i}]")
        ]
    numbers = (int, float)
    if (
        isinstance(expected, numbers)
        and isinstance(actual, numbers)
        and not isinstance(expected, bool)
        and not isinstance(actual, bool)
    ):
        return [] if abs(expected - actual) <= tolerance else [f"{path}: {expected} != {actual}"]
    return [] if expected == actual else [f"{path}: {expected!r} != {actual!r}"]


def _lines(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line]


@dataclass(frozen=True)
class Committed:
    """A committed study: its report, its runlog records and the question set it used."""

    report: StudyReport
    manifest: dict[str, Any]
    items: list[ItemRecord]
    research: dict[tuple[str, str], list[CallRecord]]  # (item, arm) -> non-judge calls
    questions: dict[str, StudyQuestion]


def load_committed(run_id: str, root: Path = ROOT) -> Committed:
    run_dir = root / "results" / EXPERIMENT / run_id
    report = StudyReport.model_validate_json(
        (root / "results" / "study-reports" / run_id / "report.json").read_text()
    )
    items = [ItemRecord.model_validate_json(line) for line in _lines(run_dir / "items.jsonl")]
    research: dict[tuple[str, str], list[CallRecord]] = defaultdict(list)
    for line in _lines(run_dir / "calls.jsonl"):
        call = CallRecord.model_validate_json(line)
        if call.role != Role.JUDGE.value and call.item_id and call.arm:
            research[(call.item_id, call.arm)].append(call)
    return Committed(
        report=report,
        manifest=json.loads((run_dir / "manifest.json").read_text()),
        items=items,
        research=research,
        questions={q.id: q for q in load_questions(root / "data" / "study" / "questions")},
    )


def scores_of(committed: Committed) -> list[QuestionScore]:
    """The per-answer scores, rebuilt from the committed records."""
    scores = []
    for item in committed.items:
        used = committed.research[(item.item_id, item.arm)]
        precision = item.metrics.get("citation_precision")
        supported = item.metrics.get("supported_rate")
        judge = item.judge
        if judge is None:
            raise ValueError(f"{item.item_id}/{item.arm}: no judge verdict recorded")
        scores.append(
            QuestionScore(
                question_id=item.item_id,
                mode=Mode(item.arm),
                dependency=committed.questions[item.item_id].dependency,
                fact_recall=float(item.metrics["fact_recall"] or 0.0),
                facts_hit=[],
                judge=JudgeVerdict(
                    label=judge.verdict,  # type: ignore[arg-type]
                    reason=judge.rationale or "",
                    fake=committed.report.fake,
                ),
                citation_precision=None if precision is None else float(precision),
                citation_recall=float(item.metrics["citation_recall"] or 0.0),
                cited=len(item.citations),
                supported_rate=None if supported is None else float(supported),
                usage=Usage(
                    requests=len(used),
                    input_tokens=sum(c.tokens.input for c in used),
                    output_tokens=sum(c.tokens.output for c in used),
                ),
                latency_s=(item.latency_ms or 0.0) / 1000,
                run_id="",
                error=item.error,
            )
        )
    return scores


def rescore(run_id: str, root: Path = ROOT) -> tuple[StudyReport, StudyReport]:
    """(committed report, report rebuilt from the committed runlog records)."""
    committed = load_committed(run_id, root)
    scores = scores_of(committed)
    report = committed.report
    rebuilt = build_report(
        scores,
        [committed.questions[qid] for qid in sorted({s.question_id for s in scores})],
        run_id=report.run_id,
        name=report.name,
        created_at=report.created_at,
        fake=report.fake,
        model=report.model,
        judge_model=report.judge_model,
    )
    return report, rebuilt


def ledger_check(run_id: str, root: Path = ROOT) -> Check:
    run_dir = root / "results" / EXPERIMENT / run_id
    manifest = json.loads((run_dir / "manifest.json").read_text())
    real = sum(1 for line in _lines(run_dir / "calls.jsonl") if json.loads(line)["real"] is True)
    budget = manifest["budget"]
    delta = budget["ledger_after"] - budget["ledger_before"]
    return Check(
        name=f"{run_id}: real calls = ledger delta",
        ok=real == delta,
        detail=f"{real} real call records, ledger {budget['ledger_before']} -> "
        f"{budget['ledger_after']}",
    )


def run_fixture_study(workdir: Path, root: Path = ROOT) -> tuple[StudyReport, Path]:
    """The offline fixture study: fake LLM, the fixture corpus and questions, both arms."""
    pydantic_ai.BANNER_ENABLED = False  # our own tracing is on; keep the gate's output plain
    fixtures = root / "evals" / "fixtures"
    settings = Settings(
        data_dir=workdir / "data",
        results_dir=workdir / "results",
        database_url=f"sqlite:///{workdir / 'gate.db'}",
        llm_provider="fake",
        hard_limit=0,
        log_payloads=False,
        retrieval="v1",  # the fixed expected numbers were measured on v1, offline
    )
    shutil.copytree(fixtures / "corpus", settings.corpus_dir)
    shutil.copytree(fixtures / "questions", settings.questions_dir)
    corpus = CorpusStore(settings.corpus_dir)
    chunks = [c for d in corpus.documents() for c in chunk_text(d.doc_id, corpus.text(d.doc_id))]
    (settings.corpus_dir / "chunks.jsonl").write_text(
        "".join(c.model_dump_json() + "\n" for c in chunks)
    )
    corpus = CorpusStore(settings.corpus_dir)
    models = ModelFactory(settings, CallBudget(0, settings.ledger_path))
    tracing = Tracing(settings)
    research = ResearchService(settings, load_toolbox(settings, corpus), models, tracing)
    study = StudyService(
        settings, research, Judge(models), corpus, RunStore(Database(settings.database_url))
    )
    config = StudyRunConfig(
        name="eval-gate-fixture",
        budget=Budget(
            max_requests=settings.budget_requests,
            max_tool_calls=settings.budget_tool_calls,
            max_tokens=settings.budget_tokens,
        ),
    )
    try:
        report = asyncio.run(
            study.run(
                config,
                fake=True,
                model=models.model_name(Role.LEAD),
                judge_model=models.model_name(Role.JUDGE),
            )
        )
    finally:
        tracing.shutdown()
    return report, settings.runs_dir / EXPERIMENT / report.run_id


def search_test_checks(test: SearchTest, root: Path) -> list[Check]:
    """The committed search test: its table in EVALS.md is the generated one, and the default
    method finds every gold source in the top 10 for at least the floor's share of questions."""
    from app.core.evals.retrieval import embedded_table, per_question, retrieval_table

    run_dir = root / "results" / "retrieval" / test.run
    table = retrieval_table(run_dir)
    found = per_question(run_dir)["hybrid-reranked"]
    share = sum(m["all@10"] for m in found.values()) / len(found)
    return [
        Check(
            name="EVALS.md search-test table = generated",
            ok=embedded_table(root / "EVALS.md") == table,
            detail="identical"
            if embedded_table(root / "EVALS.md") == table
            else "differs: regenerate it with `uv run dra retrieval-scorecard`",
        ),
        Check(
            name=f"search test {test.run[:15]}: all sources in top 10 >= {test.min_all_found}",
            ok=share >= test.min_all_found,
            detail=f"{share:.3f} ({test.why})",
        ),
    ]


def gate(thresholds: Thresholds, root: Path = ROOT, *, write_expected: bool = False) -> list[Check]:
    checks: list[Check] = []
    for study in thresholds.committed:
        committed, rebuilt = rescore(study.run_id, root)
        diff = differences(
            json.loads(committed.model_dump_json()),
            json.loads(rebuilt.model_dump_json()),
            thresholds.tolerance,
        )
        checks.append(
            Check(
                name=f"{study.run_id}: re-scored report = committed report",
                ok=not diff,
                detail="identical" if not diff else "; ".join(diff[:3]),
            )
        )
        checks.append(ledger_check(study.run_id, root))
        checks += check_bounds(rebuilt, study.bounds, study.run_id[:8])
    from app.core.evals.scorecard import embedded, table  # imports this module

    in_doc = embedded(root / "EVALS.md")
    checks.append(
        Check(
            name="EVALS.md results table = generated",
            ok=in_doc == table(thresholds.scorecard_run_id, root),
            detail="identical"
            if in_doc == table(thresholds.scorecard_run_id, root)
            else "differs: regenerate it with `uv run dra eval-scorecard`",
        )
    )
    if thresholds.search_test is not None:
        checks += search_test_checks(thresholds.search_test, root)
    with tempfile.TemporaryDirectory() as tmp:
        report, run_dir = run_fixture_study(Path(tmp), root)
        expected_path = root / thresholds.fixture.expected
        if write_expected:
            expected_path.parent.mkdir(parents=True, exist_ok=True)
            expected_path.write_text(report.model_dump_json(indent=2) + "\n")
        diff = differences(
            json.loads(expected_path.read_text()),
            json.loads(report.model_dump_json()),
            thresholds.tolerance,
        )
        checks.append(
            Check(
                name="fixture: report = expected",
                ok=not diff,
                detail="identical" if not diff else "; ".join(diff[:3]),
            )
        )
        errors = validate_run(run_dir).errors
        checks.append(
            Check(
                name="fixture: runlog validate",
                ok=not errors,
                detail="ok" if not errors else errors[0],
            )
        )
        checks += check_bounds(report, thresholds.fixture.bounds, "fixture")
    return checks
