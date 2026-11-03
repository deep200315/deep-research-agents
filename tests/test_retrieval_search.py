import asyncio

import pytest

from app.core.retrieval.search import LocalCorpusSearch, WebSearch
from app.core.retrieval.vector import VectorIndex
from app.schemas.corpus import HitSource
from tests.test_retrieval_corpus import AMENDMENT, ORIGINAL, regulatory_corpus

pytestmark = pytest.mark.unit

KYC_QUERY = "How often must KYC be updated for high risk customers?"


def vector_index() -> VectorIndex:
    corpus = regulatory_corpus()
    index = VectorIndex()
    index.upsert(corpus.chunks(), corpus.documents())
    return index


def test_vector_search_ranks_the_relevant_chunk_first() -> None:
    hits = vector_index().search(KYC_QUERY, k=3)
    assert len(hits) == 3
    assert hits[0].chunk_id == "rbi-kyc-master-direction#0000"
    assert hits[0].title == "Master Direction - Know Your Customer (KYC) Direction, 2016"
    assert all(h.via is HitSource.VECTOR for h in hits)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_vector_search_within_given_chunks_only() -> None:
    allowed = {f"{AMENDMENT}#0000", f"{ORIGINAL}#0001"}
    hits = vector_index().search(KYC_QUERY, k=5, chunk_ids=allowed)
    assert {h.chunk_id for h in hits} == allowed
    assert vector_index().search(KYC_QUERY, k=5, chunk_ids=[]) == []


def test_vector_upsert_is_idempotent_and_blank_query_finds_nothing() -> None:
    corpus = regulatory_corpus()
    index = VectorIndex()
    index.upsert(corpus.chunks(), corpus.documents())
    index.upsert(corpus.chunks(), corpus.documents())
    assert len(index) == len(corpus.chunks())
    assert index.search("the of and", k=3) == []


def test_bm25_finds_a_circular_by_its_number() -> None:
    corpus = regulatory_corpus()
    search: WebSearch = LocalCorpusSearch(corpus.chunks(), corpus.documents())
    hits = asyncio.run(search.search("DOR.STR.REC.57/21.06.001/2023-24", k=5))
    assert {h.chunk_id for h in hits} == {f"{ORIGINAL}#0000", f"{AMENDMENT}#0000"}
    assert all(h.via is HitSource.SEARCH and h.score > 0 for h in hits)


def test_bm25_ranks_by_term_weight_and_respects_k() -> None:
    corpus = regulatory_corpus()
    search = LocalCorpusSearch(corpus.chunks(), corpus.documents())
    hits = asyncio.run(search.search(KYC_QUERY, k=2))
    assert len(hits) == 2
    assert hits[0].chunk_id == "rbi-kyc-master-direction#0000"
    assert asyncio.run(search.search("zzzz", k=2)) == []
