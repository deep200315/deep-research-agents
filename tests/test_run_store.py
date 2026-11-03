from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.core.run_store import RunStore
from app.db.session import Database
from app.schemas.research import (
    Budget,
    Citation,
    Claim,
    ClaimCheck,
    Mode,
    ResearchResult,
    RunStarted,
    Usage,
    Verdict,
)
from app.schemas.study import (
    Dependency,
    JudgeVerdict,
    QuestionScore,
    StudyRunConfig,
)

pytestmark = pytest.mark.integration

BUDGET = Budget(max_requests=10, max_tool_calls=10, max_tokens=1000)


def _result(run_id: str) -> ResearchResult:
    now = datetime.now(UTC)
    citation = Citation(chunk_id="rbi-kyc#0001", doc_id="rbi-kyc", title="KYC", url="https://x.in")
    claim = Claim(id="c1", text="Periodic updation is every two years.", citations=[citation])
    return ResearchResult(
        run_id=run_id,
        question="How often is KYC updated?",
        mode=Mode.MULTI,
        model="fake-lead",
        fake=True,
        draft_claims=[claim],
        claims=[claim],
        checks=[
            ClaimCheck(
                claim_id="c1", verdict=Verdict.SUPPORTED, chunk_ids=["rbi-kyc#0001"], reason="ok"
            )
        ],
        usage=Usage(requests=2, input_tokens=10, output_tokens=5),
        latency_s=0.5,
        budget=BUDGET,
        started_at=now,
        finished_at=now,
    )


def test_research_round_trip(tmp_path: Path) -> None:
    store = RunStore(Database(f"sqlite:///{tmp_path}/t.db"))
    result = _result("r1")
    event = RunStarted(run_id="r1", t=0.0, question=result.question, mode=Mode.MULTI, budget=BUDGET)
    store.save_research(result, [event])
    loaded = store.get_research("r1")
    assert loaded is not None
    assert loaded[0] == result
    assert loaded[0].answer == "Periodic updation is every two years. [1]"
    assert loaded[1] == [event]
    [summary] = store.list_research()
    assert summary.total_tokens == 15
    assert summary.supported_rate == 1.0


def test_study_runs_and_scores(tmp_path: Path) -> None:
    store = RunStore(Database(f"sqlite:///{tmp_path}/t.db"))
    store.start_study("s1", StudyRunConfig(name="t", budget=BUDGET), fake=True, model="fake")
    store.save_research(_result("r2"), study_run_id="s1")
    score = QuestionScore(
        question_id="q001",
        mode=Mode.SINGLE,
        dependency=Dependency.STRONG,
        fact_recall=0.5,
        facts_hit=["two years"],
        judge=JudgeVerdict(label="partial", reason="half", fake=True),
        citation_precision=None,
        citation_recall=0.0,
        cited=0,
        supported_rate=None,
        usage=Usage(),
        latency_s=0.1,
        run_id="r2",
    )
    store.save_score("s1", score)
    store.finish_study("s1", None, error="stopped")
    assert store.get_scores("s1") == [score]
    [summary] = store.list_studies()
    assert summary.status == "failed"
    assert store.get_report("s1") is None
    # Runs that belong to a study stay out of the ad-hoc run list.
    assert store.list_research() == []
