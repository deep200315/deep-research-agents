"""The Neo4j graph store against a real server. Skipped unless DRA_NEO4J_URI is set.

It writes its own small corpus (ids start with `zz-neo4j-test-`, reference numbers no real
circular uses) and deletes it again afterwards.
"""

import os
from collections.abc import Iterator

import pytest

from app.config import Settings
from app.core.retrieval.entities import extract_entities
from app.core.retrieval.graph import InMemoryGraphStore, populate
from app.core.retrieval.graph_neo4j import Neo4jGraphStore
from tests.test_retrieval_corpus import TinyCorpus, make_chunks, make_doc

# Read at import: the autouse fixture in conftest.py clears DRA_* variables before each test.
NEO4J = {
    name.removeprefix("DRA_").lower(): value
    for name, value in os.environ.items()
    if name.startswith("DRA_NEO4J_")
}
pytestmark = [
    pytest.mark.integration,
    pytest.mark.neo4j,
    pytest.mark.skipif(not NEO4J.get("neo4j_uri"), reason="needs DRA_NEO4J_URI"),
]

CITED, CITING = "zz-neo4j-test-cited", "zz-neo4j-test-citing"
REF = "rbi/1999-00/9999"


def corpus() -> TinyCorpus:
    docs = [
        make_doc(CITED, "Cited circular", "RBI/1999-00/9999"),
        make_doc(CITING, "Citing circular", "RBI/1999-00/9998"),
    ]
    chunks = make_chunks(CITED, ["RBI/1999-00/9999 sets the ZZQX limit.", "Second part."])
    chunks += make_chunks(CITING, ["Please refer to RBI/1999-00/9999 on ZZQX."])
    return TinyCorpus(docs, chunks)


@pytest.fixture
def server() -> Iterator[Neo4jGraphStore]:
    store = Neo4jGraphStore(Settings.model_validate({"graph_backend": "neo4j", **NEO4J}))
    try:
        yield store
    finally:
        store._run(
            "MATCH (d:Document) WHERE d.doc_id IN $ids "
            "OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:Chunk) DETACH DELETE d, c",
            ids=[CITED, CITING],
        )
        keys = [e.key for c in corpus().chunks() for e in extract_entities(c.text)]
        store._run(
            "MATCH (e:Entity) WHERE e.key IN $keys AND NOT EXISTS { (e)<-[:MENTIONS]-() } DELETE e",
            keys=keys,
        )
        store.close()


def test_neo4j_store_matches_the_in_memory_store(server: Neo4jGraphStore) -> None:
    tiny = corpus()
    memory = InMemoryGraphStore()
    populate(memory, tiny.documents(), tiny.chunks())
    populate(server, tiny.documents(), tiny.chunks())
    populate(server, tiny.documents(), tiny.chunks())  # every write is a MERGE: no duplicates

    for doc_id in (CITED, CITING):
        assert server.related_documents(doc_id) == memory.related_documents(doc_id)
        assert server.chunks_of(doc_id) == memory.chunks_of(doc_id)
    for chunk in tiny.chunks():
        assert {e.key for e in server.entities_of(chunk.chunk_id)} == {
            e.key for e in memory.entities_of(chunk.chunk_id)
        }
    assert server.entity_doc_freq(REF) == memory.entity_doc_freq(REF) == 2
    assert server.chunks_mentioning([REF], limit=5) == memory.chunks_mentioning([REF], limit=5)
    assert server.counts().links >= 1
