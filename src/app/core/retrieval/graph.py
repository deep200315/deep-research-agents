"""The entity and citation graph.

Nodes: Document, Chunk, Entity. Edges: Document -HAS_CHUNK-> Chunk, Chunk -MENTIONS-> Entity and
Document -REFERS_TO-> Document, the last when a chunk mentions a reference number that matches
another document's `DocumentRecord.reference`.
"""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Protocol

from app.core.retrieval.entities import Entity, EntityKind, extract_entities, reference_keys
from app.schemas.corpus import Chunk, DocumentRecord, Frozen


class GraphCounts(Frozen):
    documents: int
    chunks: int
    entities: int
    links: int  # REFERS_TO edges


class GraphStore(Protocol):
    def add_document(self, doc: DocumentRecord) -> None: ...

    def add_chunk(self, chunk: Chunk, entities: Sequence[Entity]) -> None: ...

    def link(self, src_doc: str, dst_doc: str) -> None:
        """Document `src_doc` -REFERS_TO-> document `dst_doc`."""
        ...

    def entities_of(self, chunk_id: str) -> list[Entity]: ...

    def chunks_of(self, doc_id: str) -> list[str]: ...

    def chunks_mentioning(self, entity_keys: Sequence[str], limit: int) -> dict[str, list[str]]:
        """For each entity key, up to `limit` ids of chunks that mention it."""
        ...

    def entity_doc_freq(self, key: str) -> int:
        """How many documents mention the entity."""
        ...

    def related_documents(self, doc_id: str) -> list[str]:
        """Documents linked to `doc_id` by REFERS_TO, in either direction."""
        ...

    def counts(self) -> GraphCounts: ...


def populate(graph: GraphStore, docs: Sequence[DocumentRecord], chunks: Iterable[Chunk]) -> None:
    """Add every document and chunk with its entities, and link documents that cite each other."""
    by_reference: dict[str, str] = {}
    for doc in docs:
        graph.add_document(doc)
        for key in reference_keys(doc.reference) if doc.reference else []:
            by_reference[key] = doc.doc_id
    for chunk in chunks:
        entities = extract_entities(chunk.text)
        graph.add_chunk(chunk, entities)
        for e in entities:
            target = by_reference.get(e.key) if e.kind is EntityKind.REFERENCE else None
            if target and target != chunk.doc_id:
                graph.link(chunk.doc_id, target)


class GraphSnapshot(Frozen):
    """The in-memory graph as JSON (`data_dir/graph.json`)."""

    documents: list[str]
    chunks: dict[str, str]  # chunk id -> doc id
    entities: list[Entity]
    mentions: dict[str, list[str]]  # chunk id -> entity keys
    refers_to: list[tuple[str, str]]


class InMemoryGraphStore:
    def __init__(self) -> None:
        self._doc_chunks: dict[str, list[str]] = {}
        self._chunk_doc: dict[str, str] = {}
        self._entities: dict[str, Entity] = {}
        self._mentions: dict[str, list[str]] = {}
        self._mentioned_in: dict[str, list[str]] = defaultdict(list)
        self._entity_docs: dict[str, set[str]] = defaultdict(set)
        self._refers_to: set[tuple[str, str]] = set()
        self._related: dict[str, set[str]] = defaultdict(set)

    def add_document(self, doc: DocumentRecord) -> None:
        self._doc_chunks.setdefault(doc.doc_id, [])

    def add_chunk(self, chunk: Chunk, entities: Sequence[Entity]) -> None:
        self._add(chunk.chunk_id, chunk.doc_id, entities)

    def _add(self, chunk_id: str, doc_id: str, entities: Sequence[Entity]) -> None:
        self._doc_chunks.setdefault(doc_id, []).append(chunk_id)
        self._chunk_doc[chunk_id] = doc_id
        self._mentions[chunk_id] = [e.key for e in entities]
        for e in entities:
            self._entities.setdefault(e.key, e)
            self._mentioned_in[e.key].append(chunk_id)
            self._entity_docs[e.key].add(doc_id)

    def link(self, src_doc: str, dst_doc: str) -> None:
        self._refers_to.add((src_doc, dst_doc))
        self._related[src_doc].add(dst_doc)
        self._related[dst_doc].add(src_doc)

    def entities_of(self, chunk_id: str) -> list[Entity]:
        return [self._entities[key] for key in self._mentions.get(chunk_id, [])]

    def chunks_of(self, doc_id: str) -> list[str]:
        return list(self._doc_chunks.get(doc_id, []))

    def chunks_mentioning(self, entity_keys: Sequence[str], limit: int) -> dict[str, list[str]]:
        return {
            key: self._mentioned_in[key][:limit] for key in entity_keys if key in self._entities
        }

    def entity_doc_freq(self, key: str) -> int:
        return len(self._entity_docs.get(key, ()))

    def related_documents(self, doc_id: str) -> list[str]:
        return sorted(self._related.get(doc_id, ()))

    def counts(self) -> GraphCounts:
        return GraphCounts(
            documents=len(self._doc_chunks),
            chunks=len(self._chunk_doc),
            entities=len(self._entities),
            links=len(self._refers_to),
        )

    def save(self, path: Path) -> None:
        snapshot = GraphSnapshot(
            documents=list(self._doc_chunks),
            chunks=self._chunk_doc,
            entities=list(self._entities.values()),
            mentions=self._mentions,
            refers_to=sorted(self._refers_to),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(snapshot.model_dump_json())

    @classmethod
    def load(cls, path: Path) -> "InMemoryGraphStore":
        snapshot = GraphSnapshot.model_validate_json(path.read_text())
        entities = {e.key: e for e in snapshot.entities}
        store = cls()
        store._doc_chunks = {doc_id: [] for doc_id in snapshot.documents}
        for chunk_id, doc_id in snapshot.chunks.items():
            store._add(chunk_id, doc_id, [entities[key] for key in snapshot.mentions[chunk_id]])
        for src, dst in snapshot.refers_to:
            store.link(src, dst)
        return store
