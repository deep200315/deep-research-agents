from pathlib import Path

import pytest

from app.core.retrieval.graph import GraphStore, InMemoryGraphStore, populate
from tests.test_retrieval_corpus import AMENDMENT, ORIGINAL, regulatory_corpus

pytestmark = pytest.mark.unit

AMENDED_REF = "dor.str.rec.57/21.06.001/2023-24"
BR_ACT = "banking regulation act 1949"


def built_graph() -> InMemoryGraphStore:
    corpus = regulatory_corpus()
    graph = InMemoryGraphStore()
    populate(graph, corpus.documents(), corpus.chunks())
    return graph


def check_graph(graph: GraphStore) -> None:
    counts = graph.counts()
    assert (counts.documents, counts.chunks, counts.links) == (6, 8, 1)
    # The amendment cites the original by number; the original's own header is not a self-link.
    assert graph.related_documents(AMENDMENT) == [ORIGINAL]
    assert graph.related_documents(ORIGINAL) == [AMENDMENT]
    assert graph.related_documents("rbi-kyc-master-direction") == []
    assert graph.chunks_of(ORIGINAL) == [f"{ORIGINAL}#0000", f"{ORIGINAL}#0001"]
    assert AMENDED_REF in {e.key for e in graph.entities_of(f"{AMENDMENT}#0000")}
    assert graph.entity_doc_freq(AMENDED_REF) == 2
    assert graph.entity_doc_freq(BR_ACT) == 2
    assert graph.entity_doc_freq("unknown") == 0
    mentioning = graph.chunks_mentioning([BR_ACT, AMENDED_REF, "unknown"], limit=1)
    assert mentioning == {BR_ACT: [f"{ORIGINAL}#0001"], AMENDED_REF: [f"{ORIGINAL}#0000"]}


def test_in_memory_graph_links_documents_that_cite_each_other() -> None:
    check_graph(built_graph())


def test_graph_round_trips_through_json(tmp_path: Path) -> None:
    path = tmp_path / "graph.json"
    built_graph().save(path)
    loaded = InMemoryGraphStore.load(path)
    check_graph(loaded)
    assert loaded.counts() == built_graph().counts()
