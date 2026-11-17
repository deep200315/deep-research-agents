"""Hybrid search with stand-in embedders and re-rankers: fusion, re-ranking and the vector cache."""

import asyncio
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from app.core.retrieval.embed import HashingEmbedder
from app.core.retrieval.hybrid import RRF_K, HybridSearch
from app.core.retrieval.search import LocalCorpusSearch
from app.core.retrieval.vector import VectorIndex
from app.schemas.corpus import Chunk, DocKind, DocumentRecord, HitSource, Publisher

pytestmark = pytest.mark.unit


def _doc(doc_id: str, title: str) -> DocumentRecord:
    return DocumentRecord.model_validate(
        {
            "doc_id": doc_id,
            "url": f"https://www.sebi.gov.in/{doc_id}.pdf",
            "publisher": Publisher.SEBI,
            "kind": DocKind.MASTER_CIRCULAR,
            "title": title,
            "issued_on": "2026-06-03",
            "fetched_at": "2026-11-17T00:00:00Z",
            "sha256": "0" * 64,
            "bytes": 1,
            "content_type": "application/pdf",
            "raw_path": f"raw/{doc_id}.pdf",
            "text_path": f"text/{doc_id}.txt",
            "text_chars": 1,
        }
    )


def _chunk(doc_id: str, i: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}#{i:04d}", doc_id=doc_id, ord=i, start=0, end=len(text), text=text
    )


DOCS = [_doc("aif", "Master Circular for AIFs"), _doc("mfs", "Master Circular for Mutual Funds")]
CHUNKS = [
    _chunk("aif", 0, "AIFs may invest overseas subject to an overall limit of USD 1500 million."),
    _chunk("aif", 1, "Category III AIFs may employ leverage up to two times their NAV."),
    _chunk("mfs", 0, "Mutual funds may invest overseas within an industry limit of USD 7 billion."),
    _chunk("mfs", 1, "Scheme categories are defined by asset allocation."),
]


class ByWordReranker:
    """Scores a passage by how many query words it contains, favouring 'leverage'."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        words = set(query.lower().split())
        return [
            sum(w in p.lower() for w in words) + 5 * ("leverage" in p.lower()) for p in passages
        ]


def _hybrid(reranker: ByWordReranker | None = None) -> HybridSearch:
    vector = VectorIndex(HashingEmbedder(), with_title=True)
    vector.upsert(CHUNKS, DOCS)
    return HybridSearch(LocalCorpusSearch(CHUNKS, DOCS), vector, reranker, candidates=4, rerank=4)


def test_fusion_ranks_a_chunk_both_lists_find_first() -> None:
    hits = asyncio.run(_hybrid().search("AIF overseas investment limit", k=4))
    assert hits[0].chunk_id == "aif#0000"
    assert hits[0].via is HitSource.SEARCH
    assert hits[0].score <= 2 / (RRF_K + 1)  # at most first in both lists


def test_the_reranker_reorders_the_fused_pool() -> None:
    plain = asyncio.run(_hybrid().search("AIF overseas leverage", k=4))
    reranked = asyncio.run(_hybrid(ByWordReranker()).search("AIF overseas leverage", k=4))
    assert reranked[0].chunk_id == "aif#0001"
    assert {h.chunk_id for h in plain} == {h.chunk_id for h in reranked}


def test_k_caps_the_hits() -> None:
    assert len(asyncio.run(_hybrid(ByWordReranker()).search("overseas", k=2))) == 2


def test_the_vector_cache_embeds_each_text_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.core.retrieval import dense

    calls: list[list[str]] = []

    class StubModel:
        def __init__(self, **_: object) -> None: ...

        def query_embed(self, texts: list[str]) -> list[np.ndarray]:
            return [np.ones(3, dtype=np.float32) for _ in texts]

        def passage_embed(self, texts: list[str], batch_size: int = 64) -> list[np.ndarray]:
            calls.append(list(texts))
            return [np.full(3, len(t), dtype=np.float32) for t in texts]

    import fastembed

    monkeypatch.setattr(fastembed, "TextEmbedding", StubModel)
    first = dense.FastEmbedder("stub/model", tmp_path / "models", tmp_path / "index")
    assert first.dim == 3
    assert first.embed_passages(["ab", "abc"]) == [[2.0] * 3, [3.0] * 3]
    again = dense.FastEmbedder("stub/model", tmp_path / "models", tmp_path / "index")
    assert again.embed_passages(["abc", "abcd"]) == [[3.0] * 3, [4.0] * 3]
    assert calls == [["ab", "abc"], ["abcd"]]  # the second instance read "abc" from disk


def test_passages_below_the_minimum_score_are_left_out() -> None:
    vector = VectorIndex(HashingEmbedder(), with_title=True)
    vector.upsert(CHUNKS, DOCS)
    strict = HybridSearch(
        LocalCorpusSearch(CHUNKS, DOCS), vector, ByWordReranker(), candidates=4, min_score=6.0
    )
    hits = asyncio.run(strict.search("AIF overseas leverage", k=4))
    assert [h.chunk_id for h in hits] == ["aif#0001"]  # only the leverage passage scores >= 6
    assert asyncio.run(strict.search("zzzz qqqq", k=4)) == []
