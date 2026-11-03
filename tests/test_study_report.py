from datetime import UTC, datetime

import pytest

from app.core.study.render import FAKE_BANNER, render_markdown
from app.core.study.report import build_report
from app.schemas.research import Mode, Usage
from app.schemas.study import (
    Dependency,
    GoldFact,
    GoldSource,
    JudgeLabel,
    JudgeVerdict,
    QuestionScore,
    StudyQuestion,
    StudyReport,
)

pytestmark = pytest.mark.unit

IND, PART, STRONG = Dependency.INDEPENDENT, Dependency.PARTIAL, Dependency.STRONG


def score(
    qid: str,
    mode: Mode,
    dependency: Dependency,
    label: JudgeLabel,
    *,
    tokens: int,
    latency: float,
    precision: float | None = 1.0,
    error: str | None = None,
) -> QuestionScore:
    return QuestionScore(
        question_id=qid,
        mode=mode,
        dependency=dependency,
        fact_recall={"correct": 1.0, "partial": 0.5, "incorrect": 0.0}[label],
        facts_hit=[],
        judge=JudgeVerdict(label=label, reason="test", fake=True),
        citation_precision=precision,
        citation_recall=0.5,
        cited=1,
        supported_rate=None,
        usage=Usage(input_tokens=tokens, output_tokens=0),
        latency_s=latency,
        run_id=f"{qid}-{mode.value}",
        error=error,
    )


def question(qid: str, dependency: Dependency, text: str = "") -> StudyQuestion:
    return StudyQuestion(
        id=qid,
        question=text or f"Question {qid} about the RBI master direction?",
        dependency=dependency,
        topic="test",
        subquestions=["sub"],
        gold_answer="gold",
        facts=[GoldFact(statement="gold", any_of=["gold"])],
        sources=[GoldSource(doc_id="rbi-kyc", passage="a gold passage of twenty chars")],
    )


S, M = Mode.SINGLE, Mode.MULTI
SCORES = [
    score("q001", S, IND, "correct", tokens=100, latency=1.0),
    score("q001", M, IND, "correct", tokens=300, latency=2.0),
    score("q002", S, IND, "incorrect", tokens=100, latency=1.0, precision=None),
    score("q002", M, IND, "correct", tokens=300, latency=2.0),  # multi wins
    score("q003", S, PART, "correct", tokens=100, latency=1.0),
    score("q003", M, PART, "incorrect", tokens=300, latency=2.0),  # multi loses
    score("q004", S, STRONG, "partial", tokens=100, latency=1.0),
    score("q004", M, STRONG, "incorrect", tokens=300, latency=2.0, error="boom"),
    score("q005", S, STRONG, "correct", tokens=100, latency=5.0),  # single only: unpaired
]
QUESTIONS = [
    question("q001", IND),
    question("q002", IND, "Which | pipes\nand newlines survive the table?"),
    question("q003", PART),
    question("q004", STRONG),
    question("q005", STRONG),
]


def report(scores: list[QuestionScore] = SCORES, *, fake: bool = True) -> StudyReport:
    return build_report(
        scores,
        QUESTIONS,
        run_id="r1",
        name="unit",
        created_at=datetime(2026, 11, 3, tzinfo=UTC),
        fake=fake,
        model="fake-single",
        judge_model="fake-judge",
    )


def test_comparisons_are_paired_and_split_by_dependency() -> None:
    by_slice = {c.slice: c for c in report().comparisons}
    assert list(by_slice) == ["all", IND, PART, STRONG]

    everything = by_slice["all"]
    assert (everything.n, everything.multi_wins, everything.single_wins, everything.ties) == (
        4,
        1,
        1,
        2,
    )
    assert everything.accuracy_delta == 0.0
    assert everything.relative_accuracy_change == 0.0
    assert everything.token_ratio == pytest.approx(3.0)
    assert everything.latency_ratio == pytest.approx(2.0)
    assert everything.cost_ratio is None  # nothing was priced

    independent = by_slice[IND]
    assert (independent.n, independent.multi_wins, independent.single_wins) == (2, 1, 0)
    assert independent.accuracy_delta == pytest.approx(0.5)
    assert independent.relative_accuracy_change == pytest.approx(1.0)
    assert independent.accuracy_delta_ci.low <= 0.5 <= independent.accuracy_delta_ci.high

    partial = by_slice[PART]
    assert (partial.single_wins, partial.accuracy_delta) == (1, -1.0)
    assert partial.relative_accuracy_change == pytest.approx(-1.0)

    strong = by_slice[STRONG]
    assert (strong.n, strong.ties, strong.accuracy_delta) == (1, 1, 0.0)
    assert strong.relative_accuracy_change is None  # single accuracy is 0


def test_arm_summaries() -> None:
    result = report()
    assert result.questions == 5
    arms = {(a.mode, a.slice): a for a in result.arms}
    assert len(arms) == 8

    single = arms[(S, "all")]
    assert single.n == 5
    assert single.accuracy == pytest.approx(3 / 5)
    assert single.accuracy_ci.low <= single.accuracy <= single.accuracy_ci.high
    assert single.citation_precision == 1.0  # the None is left out, not counted as 0
    assert single.latency_s_p95 == pytest.approx(4.2)
    assert single.errors == 0

    multi_strong = arms[(M, STRONG)]
    assert (multi_strong.n, multi_strong.accuracy, multi_strong.errors) == (1, 0.0, 1)
    assert multi_strong.tokens_mean == 300


def test_win_and_loss_lists() -> None:
    result = report()
    assert [o.question_id for o in result.multi_wins] == ["q002"]
    assert [o.question_id for o in result.multi_losses] == ["q003"]
    loss = result.multi_losses[0]
    assert (loss.single, loss.multi, loss.single_tokens, loss.multi_tokens) == (
        "correct",
        "incorrect",
        100,
        300,
    )


def test_one_arm_only_has_no_comparisons() -> None:
    result = report([s for s in SCORES if s.mode == S])
    assert result.comparisons == []
    assert result.multi_wins == result.multi_losses == []
    assert "No paired questions" in render_markdown(result)


def test_render_puts_the_fake_banner_first() -> None:
    text = render_markdown(report())
    assert text.startswith(FAKE_BANNER)
    assert "they are not findings" in text
    assert "| all | 4 | 1 | 1 | 2 | +0.0 pts" in text
    assert "| independent | 2 | 1 | 0 | 1 | +50.0 pts" in text
    assert "3.00x" in text
    assert "## Where multi-agent wins" in text
    assert "| q002 | independent | Which \\| pipes and newlines survive the table? |" in text
    assert "| q003 | partial |" in text


def test_render_without_fake_has_no_banner() -> None:
    text = render_markdown(report(fake=False))
    assert FAKE_BANNER not in text
    assert text.startswith("# Study: unit")


def test_render_says_unpriced_instead_of_zero_cost() -> None:
    text = render_markdown(report(fake=False))
    assert "Cost is unpriced" in text
    assert "| unpriced |" in text
    assert "0.0000" not in text
