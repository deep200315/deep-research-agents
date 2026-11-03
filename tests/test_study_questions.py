import hashlib
from pathlib import Path

import pytest

from app.core.study.questions import (
    check_questions,
    dependency_counts,
    load_questions,
    resolve_sources,
    select_questions,
)
from app.schemas.study import Dependency, GoldFact, GoldSource, StudyQuestion
from tests.test_study_metrics import MemoryCorpus

pytestmark = pytest.mark.unit

PASSAGE = "Banks shall update the KYC of high-risk customers at least once every two years."


def question(
    qid: str, dependency: Dependency = Dependency.INDEPENDENT, **changes: object
) -> StudyQuestion:
    q = StudyQuestion(
        id=qid,
        question="How often must banks update KYC for high-risk customers?",
        dependency=dependency,
        topic="kyc",
        subquestions=["What is the KYC update period for high-risk customers?"],
        gold_answer="At least once every two years.",
        facts=[GoldFact(statement="every two years", any_of=["every two years", "2 years"])],
        sources=[GoldSource(doc_id="rbi-kyc", passage=PASSAGE)],
    )
    return q.model_copy(update=changes)


def write(path: Path, questions: list[StudyQuestion]) -> None:
    path.write_text("".join(q.model_dump_json() + "\n" for q in questions))


def test_load_questions_reads_files_in_sorted_order(tmp_path: Path) -> None:
    write(tmp_path / "part2.jsonl", [question("q003")])
    write(tmp_path / "part1.jsonl", [question("q002"), question("q001")])
    (tmp_path / "notes.txt").write_text("ignored")
    assert [q.id for q in load_questions(tmp_path)] == ["q002", "q001", "q003"]


def test_load_questions_rejects_duplicate_ids(tmp_path: Path) -> None:
    write(tmp_path / "part1.jsonl", [question("q001")])
    write(tmp_path / "part2.jsonl", [question("q001")])
    with pytest.raises(ValueError, match=r"part2\.jsonl:1: duplicate question id q001"):
        load_questions(tmp_path)


def test_load_questions_names_the_bad_line(tmp_path: Path) -> None:
    (tmp_path / "part1.jsonl").write_text(question("q001").model_dump_json() + "\n\n{}\n")
    with pytest.raises(ValueError, match=r"part1.jsonl:3:"):
        load_questions(tmp_path)


def all_levels(*first: StudyQuestion) -> list[StudyQuestion]:
    return [*first, question("q098", Dependency.PARTIAL), question("q099", Dependency.STRONG)]


def test_check_questions_accepts_a_good_set() -> None:
    corpus = MemoryCorpus({"rbi-kyc": ["Para 38:", PASSAGE.replace(" ", "\n  ", 2)]})
    assert check_questions(all_levels(question("q001")), corpus) == []


def test_check_questions_finds_problems() -> None:
    corpus = MemoryCorpus({"rbi-kyc": ["Banks shall update the KYC of low-risk customers."]})
    bad = [
        question("q001"),
        question("q002", sources=[GoldSource(doc_id="sebi-missing", passage=PASSAGE)]),
        question(
            "q003",
            facts=[GoldFact(statement="ten years", any_of=["ten years", "10 years"])],
        ),
    ]
    problems = check_questions(bad, corpus)
    assert problems == [
        "q001: gold passage not found in rbi-kyc",
        "q002: unknown doc_id sebi-missing",
        "q003: gold passage not found in rbi-kyc",
        "q003: no alternative of fact 'ten years' is in the gold answer",
        "no partial questions",
        "no strong questions",
    ]


def test_passage_match_is_case_sensitive() -> None:
    corpus = MemoryCorpus({"rbi-kyc": [PASSAGE.upper()]})
    assert check_questions([question("q001")], corpus)[0] == (
        "q001: gold passage not found in rbi-kyc"
    )


def test_dependency_counts_include_empty_levels() -> None:
    assert dependency_counts([question("q001"), question("q002")]) == {
        Dependency.INDEPENDENT: 2,
        Dependency.PARTIAL: 0,
        Dependency.STRONG: 0,
    }


def test_select_questions_balances_levels_and_keeps_order() -> None:
    questions = [question(f"q{i:03d}", Dependency.INDEPENDENT) for i in range(1, 7)]
    questions += [question(f"q{i:03d}", Dependency.PARTIAL) for i in range(7, 10)]
    questions += [question("q010", Dependency.STRONG)]
    picked = select_questions(questions, question_ids=None, limit=6)
    assert [q.id for q in picked] == ["q001", "q002", "q003", "q007", "q008", "q010"]
    assert select_questions(questions, question_ids=None, limit=50) == questions


def test_select_questions_alternates_publishers_within_a_level() -> None:
    levels = [Dependency.INDEPENDENT, Dependency.PARTIAL, Dependency.STRONG]
    rbi = [question(f"q{i:03d}", levels[i % 3], topic="rbi-kyc") for i in range(1, 13)]
    sebi = [question(f"q{i:03d}", levels[i % 3], topic="sebi-mf") for i in range(13, 25)]
    picked = select_questions(rbi + sebi, question_ids=None, limit=10)
    publishers = [q.topic.split("-")[0] for q in picked]
    assert (publishers.count("rbi"), publishers.count("sebi")) == (5, 5)
    counts = sorted(sum(q.dependency == d for q in picked) for d in levels)
    assert counts == [3, 3, 4]


def test_select_questions_filters_by_id_then_limits() -> None:
    questions = [question("q001"), question("q002", Dependency.STRONG), question("q003")]
    picked = select_questions(questions, question_ids=["q003", "q002", "q001"], limit=2)
    assert [q.id for q in picked] == ["q001", "q002"]
    assert [q.id for q in select_questions(questions, question_ids=["q003"], limit=None)] == [
        "q003"
    ]
    with pytest.raises(ValueError, match="unknown question ids: q404"):
        select_questions(questions, question_ids=["q001", "q404"], limit=None)


def _located(text: str, passage: str, **changes: object) -> GoldSource:
    norm = " ".join(text.split())
    start = norm.index(passage)
    source = GoldSource(
        doc_id="rbi-kyc",
        paraphrase="High-risk customers' KYC is renewed at least every two years.",
        section="Para 38",
        url="https://www.rbi.org.in/x",
        start=start,
        end=start + len(passage),
        sha256=hashlib.sha256(passage.encode()).hexdigest(),
    )
    return source.model_copy(update=changes)


def test_a_source_is_quoted_or_located() -> None:
    with pytest.raises(ValueError, match="paraphrase with start, end, sha256"):
        GoldSource(doc_id="rbi-kyc", paraphrase="no location")


def test_located_sources_resolve_from_the_corpus() -> None:
    corpus = MemoryCorpus({"rbi-kyc": ["Para 38:", PASSAGE.replace(" ", "\n  ", 2)]})
    text = corpus.text("rbi-kyc")
    q = question("q001", sources=[_located(text, PASSAGE)])
    [resolved], problems = resolve_sources([q], corpus)
    assert problems == []
    assert resolved.sources[0].passage == PASSAGE
    assert q.sources[0].passage is None  # the committed form keeps no words
    assert check_questions(all_levels(q), corpus) == []


def test_a_changed_document_is_reported_not_guessed() -> None:
    corpus = MemoryCorpus({"rbi-kyc": ["Para 38:", PASSAGE]})
    stale = _located(corpus.text("rbi-kyc"), PASSAGE, sha256="0" * 64)
    [resolved], problems = resolve_sources([question("q001", sources=[stale])], corpus)
    assert resolved.sources[0].passage is None
    assert problems and "does not match its sha256" in problems[0]
