import asyncio
from pathlib import Path

import pytest

from app.config import Settings
from app.core.retrieval.base import ResearchTools
from app.core.retrieval.graph import InMemoryGraphStore, populate
from app.core.retrieval.graphrag import GraphRAG
from app.core.retrieval.index import build_indexes, graph_path, load_toolbox
from app.core.retrieval.vector import VectorIndex
from app.schemas.corpus import HitSource
from tests.test_retrieval_corpus import AMENDMENT, ORIGINAL, TinyCorpus, regulatory_corpus

pytestmark = pytest.mark.integration

# The amendment never says "risk weight", "consumer credit" or "personal loans": it only cites the
# original circular by number, so plain vector search cannot find it.
RISK_WEIGHT_QUERY = (
    "How much did RBI increase the risk weight on consumer credit and personal loans?"
)


def graph_rag(corpus: TinyCorpus) -> tuple[VectorIndex, GraphRAG]:
    vector = VectorIndex()
    vector.upsert(corpus.chunks(), corpus.documents())
    graph = InMemoryGraphStore()
    populate(graph, corpus.documents(), corpus.chunks())
    return vector, GraphRAG(vector, graph)


def test_graph_finds_the_amending_circular_that_vector_search_misses() -> None:
    vector, rag = graph_rag(regulatory_corpus())
    plain = [h.chunk_id for h in vector.search(RISK_WEIGHT_QUERY, k=3)]
    hits = rag.search(RISK_WEIGHT_QUERY, k=3)

    assert f"{ORIGINAL}#0000" in plain
    assert f"{AMENDMENT}#0000" not in plain
    via = {h.chunk_id: h.via for h in hits}
    assert via[f"{AMENDMENT}#0000"] is HitSource.GRAPH
    assert via[f"{ORIGINAL}#0000"] is HitSource.VECTOR
    assert len(hits) == 3
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_query_naming_a_circular_ranks_it_and_its_citers_first() -> None:
    _, rag = graph_rag(regulatory_corpus())
    hits = rag.search("What changed in circular DOR.STR.REC.57/21.06.001/2023-24?", k=3)
    assert {h.chunk_id for h in hits[:2]} == {f"{ORIGINAL}#0000", f"{AMENDMENT}#0000"}
    # The rest of the cited circular comes in through the REFERS_TO link.
    assert hits[2].chunk_id == f"{ORIGINAL}#0001"
    assert hits[2].via is HitSource.GRAPH


def test_graph_rag_returns_nothing_for_k_zero() -> None:
    _, rag = graph_rag(regulatory_corpus())
    assert rag.search(RISK_WEIGHT_QUERY, k=0) == []


def test_build_persists_the_graph_and_the_toolbox_serves_all_three_tools(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    corpus = regulatory_corpus()
    stats = build_indexes(settings, corpus)
    assert (stats.documents, stats.chunks, stats.references_linked) == (6, 8, 1)
    assert stats.entities > 0
    assert graph_path(settings).exists()

    tools: ResearchTools = load_toolbox(settings, corpus)
    searched = asyncio.run(tools.web_search("DOR.STR.REC.57/21.06.001/2023-24", k=1))
    assert [h.via for h in searched] == [HitSource.SEARCH]
    found = asyncio.run(tools.graph_rag(RISK_WEIGHT_QUERY, k=3))
    assert f"{AMENDMENT}#0000" in {h.chunk_id for h in found}
    assert len(asyncio.run(tools.graph_rag(RISK_WEIGHT_QUERY, k=500))) == 8  # capped by corpus
    read = asyncio.run(tools.read_chunk(f"{AMENDMENT}#0000"))
    assert read is not None and read.text.startswith("Please refer to paragraph 5")
    assert str(read.url) == f"https://example.org/{AMENDMENT}.pdf"
    assert asyncio.run(tools.read_chunk("missing-doc#0000")) is None


def test_toolbox_builds_the_graph_in_memory_when_none_was_persisted(tmp_path: Path) -> None:
    tools = load_toolbox(Settings(data_dir=tmp_path), regulatory_corpus())
    found = asyncio.run(tools.graph_rag(RISK_WEIGHT_QUERY, k=3))
    assert f"{AMENDMENT}#0000" in {h.chunk_id for h in found}
