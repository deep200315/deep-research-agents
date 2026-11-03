"""The study's metrics on hand-checked examples and edge cases (ENGINEERING.md §13). Every expected
number here was worked out by hand from the inputs next to it."""

import pytest

from app.core.study.metrics import (
    bootstrap_ci,
    citation_scores,
    fact_recall,
    paired_bootstrap_ci,
    paired_ratio_ci,
    quantile,
)
from app.core.study.report import compare
from app.schemas.research import Mode
from app.schemas.study import GoldFact, GoldSource, JudgeLabel
from tests.test_study_metrics import MemoryCorpus
from tests.test_study_report import IND, score

pytestmark = pytest.mark.unit

FACTS = [
    GoldFact(statement="two years", any_of=["two years", "2 years"]),
    GoldFact(statement="ten years", any_of=["ten years", "10 years"]),
    GoldFact(statement="₹50,000 cap", any_of=["₹50,000", "Rs. 50,000"]),
]
PASSAGE = "High-risk customers are re-verified at least once every two years."
CORPUS = MemoryCorpus({"doc-a": ["Preamble text that says nothing.", PASSAGE], "doc-b": [PASSAGE]})


def test_fact_recall_hand_checked() -> None:
    assert fact_recall("", FACTS) == 0.0
    assert fact_recall("Every 2 years.", FACTS) == pytest.approx(1 / 3)
    assert fact_recall("Two years, 10 years, and a cap of INR 50,000.", FACTS) == 1.0


def test_citation_scores_hand_checked() -> None:
    gold = [GoldSource(doc_id="doc-a", passage=PASSAGE)]
    assert citation_scores([], gold, CORPUS) == (None, 0.0)  # nothing cited: no precision
    assert citation_scores(["doc-a#0001"], gold, CORPUS) == (1.0, 1.0)
    # One hit and one miss among two citations: precision 1/2, recall 1/1.
    assert citation_scores(["doc-a#0000", "doc-a#0001"], gold, CORPUS) == (0.5, 1.0)
    # The same words in another document do not count: the source names its document.
    assert citation_scores(["doc-b#0000"], gold, CORPUS) == (0.0, 0.0)
    # An unknown chunk id counts as cited and missing.
    assert citation_scores(["doc-z#0000"], gold, CORPUS) == (0.0, 0.0)


def test_an_unresolved_located_source_is_never_hit() -> None:
    located = GoldSource(
        doc_id="doc-a",
        paraphrase="Re-verify high-risk customers every two years.",
        start=0,
        end=10,
        sha256="0" * 64,
    )
    assert citation_scores(["doc-a#0001"], [located], CORPUS) == (0.0, 0.0)


def test_paired_comparison_hand_checked() -> None:
    # single: correct, incorrect, correct, incorrect; multi: correct, correct, incorrect, incorrect
    labels: list[tuple[JudgeLabel, JudgeLabel]] = [
        ("correct", "correct"),
        ("incorrect", "correct"),
        ("correct", "incorrect"),
        ("incorrect", "incorrect"),
    ]
    pairs = [
        (
            score(f"q{i}", Mode.SINGLE, IND, s, tokens=100, latency=1.0),
            score(f"q{i}", Mode.MULTI, IND, m, tokens=300, latency=2.0),
        )
        for i, (s, m) in enumerate(labels)
    ]
    c = compare(IND, pairs)
    assert (c.n, c.multi_wins, c.single_wins, c.ties) == (4, 1, 1, 2)
    assert c.accuracy_delta == 0.0
    assert c.relative_accuracy_change == 0.0
    assert (c.token_ratio, c.latency_ratio) == (3.0, 2.0)
    assert c.cost_ratio is None  # nothing priced: no ratio, not "0x"


def test_ratios_are_undefined_when_the_baseline_is_zero() -> None:
    pairs = [
        (
            score("q1", Mode.SINGLE, IND, "incorrect", tokens=0, latency=1.0),
            score("q1", Mode.MULTI, IND, "correct", tokens=50, latency=1.0),
        )
    ]
    c = compare(IND, pairs)
    assert c.accuracy_delta == 1.0
    assert c.relative_accuracy_change is None  # single was 0% correct
    assert c.token_ratio is None


def test_intervals_on_degenerate_samples() -> None:
    assert (bootstrap_ci([1.0, 1.0, 1.0]).low, bootstrap_ci([1.0, 1.0, 1.0]).high) == (1.0, 1.0)
    ci = paired_bootstrap_ci([1.0, 0.0], [1.0, 0.0])
    assert (ci.low, ci.high) == (0.0, 0.0)  # identical arms: the difference is exactly 0
    assert quantile([4.0], 0.95) == 4.0
    assert quantile([0.0, 10.0], 0.5) == 5.0


def test_paired_ratio_interval_hand_checked() -> None:
    ci = paired_ratio_ci([3.0, 6.0, 9.0], [1.0, 2.0, 3.0])  # every pair is exactly 3x
    assert ci is not None and (ci.low, ci.high) == pytest.approx((3.0, 3.0))
    assert paired_ratio_ci([1.0], [0.0]) is None  # undefined, not infinite
    with pytest.raises(ValueError, match="needs pairs"):
        paired_ratio_ci([1.0], [1.0, 2.0])
