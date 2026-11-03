"""Loads the study questions, checks them against the corpus and picks the slice a run uses."""

import hashlib
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from app.core.retrieval.base import CorpusReader
from app.core.study.metrics import fact_hits
from app.schemas.study import Dependency, GoldSource, StudyQuestion


def load_questions(questions_dir: Path) -> list[StudyQuestion]:
    """Every question in `questions_dir/*.jsonl`, files in sorted order, lines in file order."""
    questions: list[StudyQuestion] = []
    seen: set[str] = set()
    for path in sorted(questions_dir.glob("*.jsonl")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                question = StudyQuestion.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(f"{path.name}:{number}: {exc}") from exc
            if question.id in seen:
                raise ValueError(f"{path.name}:{number}: duplicate question id {question.id}")
            seen.add(question.id)
            questions.append(question)
    return questions


def dependency_counts(questions: Sequence[StudyQuestion]) -> dict[Dependency, int]:
    return {d: sum(1 for q in questions if q.dependency == d) for d in Dependency}


def resolve_sources(
    questions: Sequence[StudyQuestion], corpus: CorpusReader
) -> tuple[list[StudyQuestion], list[str]]:
    """Fill in the words of located sources from the local corpus, checked by sha256. Returns the
    questions (sources that cannot be resolved stay as they are) and the problems found."""
    problems: list[str] = []
    texts: dict[str, str] = {}
    resolved: list[StudyQuestion] = []
    for q in questions:
        sources: list[GoldSource] = []
        for source in q.sources:
            if source.passage is not None or corpus.document(source.doc_id) is None:
                sources.append(source)
                continue
            if source.doc_id not in texts:
                texts[source.doc_id] = " ".join(corpus.text(source.doc_id).split())
            words = texts[source.doc_id][source.start : source.end]
            if hashlib.sha256(words.encode()).hexdigest() != source.sha256:
                problems.append(
                    f"{q.id}: located passage in {source.doc_id} does not match its sha256 "
                    "(the document changed, or the corpus is missing: run `make corpus`)"
                )
                sources.append(source)
                continue
            sources.append(source.model_copy(update={"passage": words}))
        resolved.append(q.model_copy(update={"sources": sources}))
    return resolved, problems


def check_questions(questions: Sequence[StudyQuestion], corpus: CorpusReader) -> list[str]:
    """Problems with the question set; an empty list means it is usable."""
    questions, problems = resolve_sources(questions, corpus)
    texts: dict[str, str] = {}
    for q in questions:
        for source in q.sources:
            if corpus.document(source.doc_id) is None:
                problems.append(f"{q.id}: unknown doc_id {source.doc_id}")
                continue
            if source.passage is None:
                continue  # already reported by resolve_sources
            if source.doc_id not in texts:
                texts[source.doc_id] = " ".join(corpus.text(source.doc_id).split())
            if " ".join(source.passage.split()) not in texts[source.doc_id]:
                problems.append(f"{q.id}: gold passage not found in {source.doc_id}")
        hit = set(fact_hits(q.gold_answer, q.facts))
        problems.extend(
            f"{q.id}: no alternative of fact {f.statement!r} is in the gold answer"
            for f in q.facts
            if f.statement not in hit
        )
    problems.extend(
        f"no {dependency.value} questions"
        for dependency, count in dependency_counts(questions).items()
        if count == 0
    )
    return problems


def select_questions(
    questions: Sequence[StudyQuestion], *, question_ids: list[str] | None, limit: int | None
) -> list[StudyQuestion]:
    """Filter by id, then cut to `limit`, taking dependency levels in turn, and within a level the
    publishers (the topic's prefix, e.g. `rbi`, `sebi`) in turn, so a small slice stays balanced
    on both. The result keeps the original order."""
    chosen = list(questions)
    if question_ids is not None:
        unknown = sorted(set(question_ids) - {q.id for q in chosen})
        if unknown:
            raise ValueError(f"unknown question ids: {', '.join(unknown)}")
        wanted = set(question_ids)
        chosen = [q for q in chosen if q.id in wanted]
    if limit is None or limit >= len(chosen):
        return chosen
    levels = [
        _alternate([q for q in chosen if q.dependency == d], start=i)
        for i, d in enumerate(Dependency)
    ]
    picked: set[str] = set()
    for i in range(max(len(level) for level in levels)):
        for level in levels:
            if i < len(level) and len(picked) < limit:
                picked.add(level[i].id)
    return [q for q in chosen if q.id in picked]


def _alternate(questions: list[StudyQuestion], start: int) -> list[StudyQuestion]:
    """Interleave publishers (each in its original order), beginning with publisher `start`, so
    levels taken in turn do not all favour the same one."""
    groups: dict[str, list[StudyQuestion]] = {}
    for q in questions:
        groups.setdefault(q.topic.split("-")[0], []).append(q)
    keys = sorted(groups)
    ordered = (
        [groups[k] for k in keys[start % len(keys) :] + keys[: start % len(keys)]] if keys else []
    )
    longest = max((len(g) for g in ordered), default=0)
    return [g[i] for i in range(longest) for g in ordered if i < len(g)]
