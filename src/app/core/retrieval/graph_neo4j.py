"""`GraphStore` on a Neo4j server, through the optional `neo4j` driver (`uv sync --extra neo4j`).

Same nodes and edges as the in-memory store; every write is a MERGE, so re-indexing is idempotent.
"""

from collections.abc import Sequence
from typing import Any, LiteralString

from app.config import Settings
from app.core.retrieval.entities import Entity
from app.core.retrieval.graph import GraphCounts
from app.schemas.corpus import Chunk, DocumentRecord

_SCHEMA: tuple[LiteralString, ...] = (
    "CREATE CONSTRAINT IF NOT EXISTS FOR (d:Document) REQUIRE d.doc_id IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.key IS UNIQUE",
)


class Neo4jGraphStore:
    def __init__(self, settings: Settings) -> None:
        from neo4j import GraphDatabase

        if not settings.neo4j_uri:
            raise ValueError("DRA_NEO4J_URI is not set")
        password = settings.neo4j_password.get_secret_value() if settings.neo4j_password else ""
        self._driver = GraphDatabase.driver(
            settings.neo4j_uri, auth=(settings.neo4j_user, password)
        )
        for statement in _SCHEMA:
            self._run(statement)

    def _run(self, cypher: LiteralString, **params: Any) -> list[dict[str, Any]]:
        records, _, _ = self._driver.execute_query(cypher, parameters_=params)
        return [r.data() for r in records]

    def close(self) -> None:
        self._driver.close()

    def add_document(self, doc: DocumentRecord) -> None:
        self._run(
            "MERGE (d:Document {doc_id: $doc_id}) SET d.title = $title, d.reference = $reference",
            doc_id=doc.doc_id,
            title=doc.title,
            reference=doc.reference,
        )

    def add_chunk(self, chunk: Chunk, entities: Sequence[Entity]) -> None:
        self._run(
            "MERGE (d:Document {doc_id: $doc_id}) "
            "MERGE (c:Chunk {chunk_id: $chunk_id}) "
            "MERGE (d)-[:HAS_CHUNK]->(c) "
            "WITH c UNWIND $entities AS e "
            "MERGE (n:Entity {key: e.key}) ON CREATE SET n.label = e.label, n.kind = e.kind "
            "MERGE (c)-[:MENTIONS]->(n)",
            doc_id=chunk.doc_id,
            chunk_id=chunk.chunk_id,
            entities=[e.model_dump(mode="json") for e in entities],
        )

    def link(self, src_doc: str, dst_doc: str) -> None:
        self._run(
            "MATCH (a:Document {doc_id: $src}), (b:Document {doc_id: $dst}) "
            "MERGE (a)-[:REFERS_TO]->(b)",
            src=src_doc,
            dst=dst_doc,
        )

    def entities_of(self, chunk_id: str) -> list[Entity]:
        rows = self._run(
            "MATCH (:Chunk {chunk_id: $chunk_id})-[:MENTIONS]->(e:Entity) "
            "RETURN e.key AS key, e.label AS label, e.kind AS kind ORDER BY key",
            chunk_id=chunk_id,
        )
        return [Entity.model_validate(row) for row in rows]

    def chunks_of(self, doc_id: str) -> list[str]:
        rows = self._run(
            "MATCH (:Document {doc_id: $doc_id})-[:HAS_CHUNK]->(c:Chunk) "
            "RETURN c.chunk_id AS id ORDER BY id",
            doc_id=doc_id,
        )
        return [row["id"] for row in rows]

    def chunks_mentioning(self, entity_keys: Sequence[str], limit: int) -> dict[str, list[str]]:
        rows = self._run(
            "UNWIND $keys AS key "
            "MATCH (c:Chunk)-[:MENTIONS]->(:Entity {key: key}) "
            "WITH key, c.chunk_id AS id ORDER BY id "
            "RETURN key, collect(id)[..$limit] AS ids",
            keys=list(entity_keys),
            limit=limit,
        )
        return {row["key"]: row["ids"] for row in rows}

    def entity_doc_freq(self, key: str) -> int:
        rows = self._run(
            "MATCH (d:Document)-[:HAS_CHUNK]->(:Chunk)-[:MENTIONS]->(:Entity {key: $key}) "
            "RETURN count(DISTINCT d) AS n",
            key=key,
        )
        return int(rows[0]["n"])

    def related_documents(self, doc_id: str) -> list[str]:
        rows = self._run(
            "MATCH (:Document {doc_id: $doc_id})-[:REFERS_TO]-(o:Document) "
            "RETURN DISTINCT o.doc_id AS id ORDER BY id",
            doc_id=doc_id,
        )
        return [row["id"] for row in rows]

    def counts(self) -> GraphCounts:
        rows = self._run(
            "OPTIONAL MATCH (d:Document) WITH count(d) AS documents "
            "OPTIONAL MATCH (c:Chunk) WITH documents, count(c) AS chunks "
            "OPTIONAL MATCH (e:Entity) WITH documents, chunks, count(e) AS entities "
            "OPTIONAL MATCH (:Document)-[r:REFERS_TO]->(:Document) "
            "RETURN documents, chunks, entities, count(r) AS links"
        )
        return GraphCounts.model_validate(rows[0])
