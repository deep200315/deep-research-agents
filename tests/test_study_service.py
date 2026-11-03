import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from app.config import Settings
from app.core.llm.budget import BudgetExceededError, CallBudget, ProviderStoppedError
from app.core.llm.models import ModelFactory
from app.core.run_store import RunStore
from app.core.study.judge import Judge
from app.core.study.render import FAKE_BANNER
from app.core.study_service import StudyRunFile, StudyService, stops_study
from app.db.session import Database
from app.schemas.research import Budget, Citation, Claim, Mode, ResearchResult, Usage
from app.schemas.study import (
    Dependency,
    GoldFact,
    GoldSource,
    QuestionScore,
    StudyQuestion,
    StudyReport,
    StudyRunConfig,
)
from tests.test_study_metrics import MemoryCorpus

pytestmark = pytest.mark.integration

PASSAGES = {
    "q001": "Banks shall update the KYC of high-risk customers at least once every two years.",
    "q002": "Small accounts may receive credits of up to Rs. 1 lakh in a financial year.",
    "q003": "The listed entity shall disclose the outcome of the board meeting within 30 minutes.",
}
CORPUS = MemoryCorpus(
    {
        "rbi-kyc": [PASSAGES["q001"], PASSAGES["q002"], "Unrelated text about deposit rates."],
        "sebi-lodr": [PASSAGES["q003"]],
    }
)
CHUNKS = {"q001": "rbi-kyc#0000", "q002": "rbi-kyc#0001", "q003": "sebi-lodr#0000"}
QUESTIONS = [
    StudyQuestion(
        id="q001",
        question="How often must banks update KYC for high-risk customers?",
        dependency=Dependency.INDEPENDENT,
        topic="kyc",
        subquestions=["What is the period?"],
        gold_answer="At least once every two years.",
        facts=[GoldFact(statement="every two years", any_of=["every two years", "2 years"])],
        sources=[GoldSource(doc_id="rbi-kyc", passage=PASSAGES["q001"])],
    ),
    StudyQuestion(
        id="q002",
        question="What is the yearly credit limit for small accounts?",
        dependency=Dependency.PARTIAL,
        topic="kyc",
        subquestions=["What is a small account?", "What is its credit limit?"],
        gold_answer="Rs. 1 lakh in a financial year.",
        facts=[GoldFact(statement="Rs. 1 lakh", any_of=["Rs. 1 lakh", "100000"])],
        sources=[GoldSource(doc_id="rbi-kyc", passage=PASSAGES["q002"])],
    ),
    StudyQuestion(
        id="q003",
        question="How soon must a listed entity disclose a board meeting outcome?",
        dependency=Dependency.STRONG,
        topic="lodr",
        subquestions=["Which meeting?", "Which deadline applies to it?"],
        gold_answer="Within 30 minutes of the meeting closing.",
        facts=[GoldFact(statement="30 minutes", any_of=["30 minutes", "thirty minutes"])],
        sources=[GoldSource(doc_id="sebi-lodr", passage=PASSAGES["q003"])],
    ),
]
BUDGET = Budget(max_requests=40, max_tool_calls=24, max_tokens=150_000)
# What each arm says: multi gets q002 right and single does not; multi fails on q003.
ANSWERS = {
    ("q001", Mode.SINGLE): "KYC is updated every two years.",
    ("q001", Mode.MULTI): "High-risk KYC is refreshed every 2 years.",
    ("q002", Mode.SINGLE): "There is no limit.",
    ("q002", Mode.MULTI): "Credits are capped at ₹1 lakh a year.",
    ("q003", Mode.SINGLE): "Within 30 minutes.",
}


class FakeResearcher:
    def __init__(self, fail: dict[tuple[str, Mode], BaseException] | None = None) -> None:
        self.by_text = {q.question: q.id for q in QUESTIONS}
        self.fail = fail or {}
        self.calls: list[tuple[str, Mode]] = []

    async def run(
        self, question: str, mode: Mode, *, budget: Budget | None = None
    ) -> ResearchResult:
        qid = self.by_text[question]
        self.calls.append((qid, mode))
        await asyncio.sleep(0)
        if (qid, mode) in self.fail:
            raise self.fail[(qid, mode)]
        if (qid, mode) not in ANSWERS:
            raise RuntimeError("subagent crashed")
        chunk_id = CHUNKS[qid]
        now = datetime.now(UTC)
        tokens = 1000 if mode == Mode.SINGLE else 3000
        return ResearchResult(
            run_id=uuid4().hex,
            question=question,
            mode=mode,
            model="fake",
            fake=True,
            claims=[
                Claim(
                    id="c1",
                    text=ANSWERS[(qid, mode)],
                    citations=[
                        Citation(
                            chunk_id=chunk_id,
                            doc_id=chunk_id.split("#")[0],
                            title="t",
                            url="https://example.org/doc",
                        )
                    ],
                )
            ],
            usage=Usage(requests=2, input_tokens=tokens, output_tokens=100),
            latency_s=0.5 if mode == Mode.SINGLE else 1.5,
            budget=budget or BUDGET,
            started_at=now,
            finished_at=now,
        )


def write_questions(settings: Settings) -> None:
    settings.questions_dir.mkdir(parents=True)
    (settings.questions_dir / "part1.jsonl").write_text(
        "".join(q.model_dump_json() + "\n" for q in QUESTIONS)
    )


def make_service(
    tmp_path: Path, researcher: FakeResearcher, **overrides: object
) -> tuple[StudyService, RunStore, Settings]:
    settings = Settings.model_validate(
        {
            "data_dir": tmp_path / "data",
            "results_dir": tmp_path / "results",
            "llm_provider": "fake",
            "hard_limit": 0,
            **overrides,
        }
    )
    write_questions(settings)
    store = RunStore(Database(f"sqlite:///{tmp_path}/t.db"))
    models = ModelFactory(settings, CallBudget(settings.hard_limit, settings.ledger_path))
    return StudyService(settings, researcher, Judge(models), CORPUS, store), store, settings


def config(**changes: object) -> StudyRunConfig:
    return StudyRunConfig.model_validate({"name": "test", "budget": BUDGET, **changes})


def read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_study_end_to_end(tmp_path: Path) -> None:
    service, store, settings = make_service(tmp_path, FakeResearcher())
    report = asyncio.run(service.run(config(), fake=True, model="fake", judge_model="fake-judge"))

    assert report.questions == 3
    everything = report.comparisons[0]
    assert (everything.slice, everything.n) == ("all", 3)
    assert (everything.multi_wins, everything.single_wins, everything.ties) == (1, 1, 1)
    # The multi answer that raised has no usage, so it counts as 0 tokens.
    assert everything.token_ratio == pytest.approx((3100 * 2 / 3) / 1100)
    assert [o.question_id for o in report.multi_wins] == ["q002"]
    assert [o.question_id for o in report.multi_losses] == ["q003"]

    scores = {(s.question_id, s.mode): s for s in store.get_scores(report.run_id)}
    assert len(scores) == 6
    good = scores[("q001", Mode.MULTI)]
    assert (good.fact_recall, good.judge.label, good.judge.fake) == (1.0, "correct", True)
    assert (good.citation_precision, good.citation_recall, good.cited) == (1.0, 1.0, 1)
    assert good.usage.total_tokens == 3100
    assert good.latency_s == 1.5
    failed = scores[("q003", Mode.MULTI)]
    assert failed.error == "RuntimeError: subagent crashed"
    assert (failed.judge.label, failed.judge.fake, failed.run_id) == ("incorrect", False, "")

    [summary] = store.list_studies()
    assert (summary.status, summary.questions, summary.fake) == ("done", 3, True)
    assert store.get_report(report.run_id) == report
    assert store.get_research(scores[("q002", Mode.SINGLE)].run_id) is not None

    out = settings.results_dir / "study" / report.run_id
    assert StudyReport.model_validate_json((out / "report.json").read_text()) == report
    assert (out / "report.md").read_text().startswith(FAKE_BANNER)
    assert [QuestionScore.model_validate(s) for s in read_jsonl(out / "scores.jsonl")] == sorted(
        scores.values(), key=lambda s: (s.question_id, s.mode)
    )
    answers = [ResearchResult.model_validate(a) for a in read_jsonl(out / "answers.jsonl")]
    assert len(answers) == 5
    assert {a.run_id for a in answers} == {s.run_id for s in scores.values() if s.run_id}
    run_file = StudyRunFile.model_validate_json((out / "config.json").read_text())
    assert (run_file.run_id, run_file.fake, run_file.judge_model) == (
        report.run_id,
        True,
        "fake-judge",
    )
    assert run_file.config == config()


def test_study_respects_question_ids_and_modes(tmp_path: Path) -> None:
    researcher = FakeResearcher()
    service, _, _ = make_service(tmp_path, researcher)
    report = asyncio.run(
        service.run(
            config(question_ids=["q002"], modes=[Mode.MULTI], concurrency=1),
            fake=True,
            model="fake",
            judge_model="fake-judge",
        )
    )
    assert researcher.calls == [("q002", Mode.MULTI)]
    assert report.comparisons == []
    assert [(a.mode, a.slice, a.accuracy) for a in report.arms] == [
        (Mode.MULTI, "all", 1.0),
        (Mode.MULTI, Dependency.PARTIAL, 1.0),
    ]


@pytest.mark.parametrize(
    "error",
    [
        BudgetExceededError("HARD_LIMIT reached"),
        ProviderStoppedError("provider returned HTTP 429"),
    ],
)
def test_budget_errors_stop_the_study(tmp_path: Path, error: RuntimeError) -> None:
    researcher = FakeResearcher(fail={("q002", Mode.SINGLE): error})
    service, store, settings = make_service(tmp_path, researcher)
    with pytest.raises(type(error)):
        asyncio.run(
            service.run(config(concurrency=1), fake=True, model="fake", judge_model="fake-judge")
        )
    # One at a time, in question order: q002/single is the third call. The one that had already
    # been let in (q002/multi) is cancelled, and nothing after it starts.
    assert researcher.calls[:3] == [
        ("q001", Mode.SINGLE),
        ("q001", Mode.MULTI),
        ("q002", Mode.SINGLE),
    ]
    assert ("q003", Mode.SINGLE) not in researcher.calls
    [summary] = store.list_studies()
    assert summary.status == "failed"
    assert summary.error == f"{type(error).__name__}: {error}"
    assert store.get_report(summary.run_id) is None
    assert len(store.get_scores(summary.run_id)) == 2
    out = settings.results_dir / "study" / summary.run_id
    assert len(read_jsonl(out / "scores.jsonl")) == 2
    assert len(read_jsonl(out / "answers.jsonl")) == 2
    assert not (out / "report.json").exists()


def test_real_judge_at_hard_limit_zero_stops_the_study(tmp_path: Path) -> None:
    service, store, settings = make_service(
        tmp_path,
        FakeResearcher(),
        llm_provider="openai",
        llm_base_url="http://127.0.0.1:9/v1",
        llm_model="m",
    )
    with pytest.raises(BudgetExceededError):
        asyncio.run(service.run(config(), fake=False, model="m", judge_model="m"))
    [summary] = store.list_studies()
    assert summary.status == "failed"
    assert CallBudget(0, settings.ledger_path).status().calls_used == 0


def test_no_questions_marks_the_study_failed(tmp_path: Path) -> None:
    service, store, settings = make_service(tmp_path, FakeResearcher())
    (settings.questions_dir / "part1.jsonl").unlink()
    with pytest.raises(ValueError, match="no study questions"):
        asyncio.run(service.run(config(), fake=True, model="fake", judge_model="fake-judge"))
    assert store.list_studies()[0].status == "failed"


def test_stops_study_looks_through_wrapping_errors() -> None:
    try:
        try:
            raise ProviderStoppedError("HTTP 401")
        except ProviderStoppedError as inner:
            raise RuntimeError("model call failed") from inner
    except RuntimeError as outer:
        assert stops_study(outer)
    assert not stops_study(RuntimeError("other"))
