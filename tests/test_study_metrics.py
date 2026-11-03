from datetime import UTC, datetime

import pytest
from pydantic import HttpUrl

from app.core.study.metrics import (
    bootstrap_ci,
    citation_scores,
    covers,
    fact_hits,
    fact_recall,
    normalise,
    paired_bootstrap_ci,
    quantile,
)
from app.schemas.corpus import Chunk, DocKind, DocumentRecord, Publisher
from app.schemas.study import GoldFact, GoldSource

pytestmark = pytest.mark.unit


class MemoryCorpus:
    """A CorpusReader over in-memory documents, each given as its list of chunk texts."""

    def __init__(self, docs: dict[str, list[str]]) -> None:
        self._records: dict[str, DocumentRecord] = {}
        self._texts: dict[str, str] = {}
        self._chunks: dict[str, Chunk] = {}
        for doc_id, parts in docs.items():
            start = 0
            for i, part in enumerate(parts):
                chunk = Chunk(
                    chunk_id=f"{doc_id}#{i:04d}",
                    doc_id=doc_id,
                    ord=i,
                    text=part,
                    start=start,
                    end=start + len(part),
                )
                self._chunks[chunk.chunk_id] = chunk
                start += len(part) + 1
            text = " ".join(parts)
            self._texts[doc_id] = text
            self._records[doc_id] = DocumentRecord(
                doc_id=doc_id,
                url=HttpUrl(f"https://example.org/{doc_id}"),
                publisher=Publisher.RBI,
                kind=DocKind.CIRCULAR,
                title=doc_id,
                fetched_at=datetime(2026, 1, 1, tzinfo=UTC),
                sha256="0" * 64,
                bytes=max(1, len(text)),
                content_type="text/plain",
                raw_path=f"raw/{doc_id}.txt",
                text_path=f"text/{doc_id}.txt",
                text_chars=len(text),
            )

    def documents(self) -> list[DocumentRecord]:
        return list(self._records.values())

    def document(self, doc_id: str) -> DocumentRecord | None:
        return self._records.get(doc_id)

    def text(self, doc_id: str) -> str:
        return self._texts[doc_id]

    def chunks(self) -> list[Chunk]:
        return list(self._chunks.values())

    def chunk(self, chunk_id: str) -> Chunk | None:
        return self._chunks.get(chunk_id)


def fact(*any_of: str) -> GoldFact:
    return GoldFact(statement=any_of[0], any_of=list(any_of))


@pytest.mark.parametrize(
    "spelling", ["Rs. 5 lakh", "Rs 5 lakh", "₹5 lakh", "₹ 5 lakh", "INR 5 lakh", "rs.5  lakh"]
)
def test_rupee_spellings_normalise_the_same(spelling: str) -> None:
    assert normalise(spelling) == "rs 5 lakh"


def test_normalise_leaves_words_containing_rs_alone() -> None:
    assert normalise("Five years, INRA letters") == "five years, inra letters"


def test_normalise_unifies_dashes_quotes_and_whitespace() -> None:
    assert (
        normalise("FY 2023\u201324  and\n\u2018KYC\u2019 \u201cupdate\u201d")
        == "fy 2023-24 and 'kyc' \"update\""
    )


def test_fact_recall_matches_any_alternative_across_spellings() -> None:
    facts = [fact("Rs. 2 lakh", "200000"), fact("Video  KYC"), fact("ten years")]
    answer = "Banks may allow ₹2 lakh a day after video KYC."
    assert fact_hits(answer, facts) == ["Rs. 2 lakh", "Video  KYC"]
    assert fact_recall(answer, facts) == pytest.approx(2 / 3)
    assert fact_recall("", facts) == 0.0


PASSAGE = "alpha bravo charlie delta echo foxtrot golf hotel india juliet"


def test_covers_needs_sixty_percent_of_passage_tokens() -> None:
    assert covers("x alpha bravo charlie delta echo foxtrot y", PASSAGE)  # 6 of 10
    assert not covers("x alpha bravo charlie delta echo y", PASSAGE)  # 5 of 10


def test_covers_counts_repeated_tokens_once_per_occurrence() -> None:
    # 4 of the 5 passage tokens are "bank"; one "bank" in the chunk covers only 2 of 5.
    assert not covers("the bank rate", "bank bank bank bank rate")
    assert covers("bank bank bank rate", "bank bank bank bank rate")


def test_citation_precision_and_recall() -> None:
    corpus = MemoryCorpus(
        {
            "rbi-kyc": [f"intro {PASSAGE} outro", "unrelated text about deposits"],
            "sebi-lodr": [PASSAGE],
        }
    )
    sources = [
        GoldSource(doc_id="rbi-kyc", passage=PASSAGE),
        GoldSource(doc_id="rbi-kyc", passage="kilo lima mike november oscar papa"),
    ]
    cited = ["rbi-kyc#0000", "sebi-lodr#0000", "rbi-kyc#0001", "rbi-kyc#0099"]
    precision, recall = citation_scores(cited, sources, corpus)
    # Only the first chunk hits: the second is the same text from another document.
    assert precision == pytest.approx(1 / 4)
    assert recall == pytest.approx(1 / 2)
    assert citation_scores([], sources, corpus) == (None, 0.0)


def test_quantile_interpolates() -> None:
    assert quantile([5.0, 1.0, 3.0, 2.0, 4.0], 0.95) == pytest.approx(4.8)
    assert quantile([7.0], 0.95) == 7.0


def test_bootstrap_is_deterministic_and_brackets_the_mean() -> None:
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    first = bootstrap_ci(values)
    assert first == bootstrap_ci(values)
    assert first.low <= sum(values) / len(values) <= first.high
    assert first.low < first.high
    assert bootstrap_ci([0.5, 0.5, 0.5]).model_dump() == {"low": 0.5, "high": 0.5}
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_paired_bootstrap_is_over_differences() -> None:
    a = [1.0, 1.0, 0.0, 1.0]
    b = [0.0, 1.0, 0.0, 0.0]
    interval = paired_bootstrap_ci(a, b)
    assert interval == paired_bootstrap_ci(a, b)
    assert interval.low <= 0.5 <= interval.high
    assert paired_bootstrap_ci(a, a).model_dump() == {"low": 0.0, "high": 0.0}
    with pytest.raises(ValueError):
        paired_bootstrap_ci(a, b[:3])
