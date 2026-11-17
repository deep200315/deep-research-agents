"""Dense retrieval over chunks with Qdrant in local mode.

An on-disk local Qdrant path is locked to one process, and the API server and the CLI may run at
the same time, so the default is an in-memory collection built from the chunks at load time.
"""

import operator
import uuid
from collections.abc import Collection, Iterable
from itertools import batched
from pathlib import Path
from typing import Any, cast

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.core.retrieval.dense import Embedder
from app.core.retrieval.embed import HashingEmbedder
from app.schemas.corpus import Chunk, DocumentRecord, HitSource, SearchHit

COLLECTION = "chunks"


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def _hit(payload: dict[str, Any] | None, score: float) -> SearchHit:
    return SearchHit.model_validate({**(payload or {}), "score": score, "via": HitSource.VECTOR})


class VectorIndex:
    def __init__(
        self,
        embedder: Embedder | None = None,
        path: Path | None = None,
        *,
        with_title: bool = False,
    ) -> None:
        """`with_title`: embed each chunk with its document's title in front (the hybrid setup;
        the hashing setup embeds the chunk text alone, as the 2026-11-03 study ran)."""
        self.embedder: Embedder = embedder or HashingEmbedder()
        self._with_title = with_title
        self._client = QdrantClient(path=str(path)) if path else QdrantClient(location=":memory:")
        if not self._client.collection_exists(COLLECTION):
            self._client.create_collection(
                COLLECTION,
                vectors_config=VectorParams(size=self.embedder.dim, distance=Distance.COSINE),
            )

    def upsert(self, chunks: Iterable[Chunk], docs: Iterable[DocumentRecord]) -> int:
        """Embed and store chunks (idempotent: the point id is derived from the chunk id)."""
        by_id = {d.doc_id: d for d in docs}
        n = 0
        for batch in batched(chunks, 512):
            texts = [
                f"{by_id[c.doc_id].title}\n{c.text}" if self._with_title else c.text for c in batch
            ]
            vectors = self.embedder.embed_passages(texts)
            points = []
            for c, vector in zip(batch, vectors, strict=True):
                doc = by_id[c.doc_id]
                payload = {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "title": doc.title,
                    "url": str(doc.url),
                    "text": c.text,
                }
                points.append(PointStruct(id=_point_id(c.chunk_id), vector=vector, payload=payload))
            self._client.upsert(COLLECTION, points=points)
            n += len(points)
        return n

    def _text(self, chunk: Chunk, doc: DocumentRecord) -> str:
        return f"{doc.title}\n{chunk.text}" if self._with_title else chunk.text

    def search(
        self, query: str, k: int = 5, chunk_ids: Collection[str] | None = None
    ) -> list[SearchHit]:
        """Top-k chunks by cosine similarity, optionally only among `chunk_ids`."""
        vec = self.embedder.embed_query(query)
        if k <= 0 or not any(vec):
            return []
        if chunk_ids is None:
            points = self._client.query_points(COLLECTION, query=vec, limit=k).points
            return [_hit(p.payload, p.score) for p in points]
        # A point lookup plus a dot product: in local mode a payload filter scans every point.
        records = self._client.retrieve(
            COLLECTION, ids=[_point_id(c) for c in chunk_ids], with_vectors=True
        )
        hits = [
            _hit(r.payload, sum(map(operator.mul, vec, cast(list[float], r.vector))))
            for r in records
        ]
        return sorted(hits, key=lambda h: h.score, reverse=True)[:k]

    def __len__(self) -> int:
        return self._client.count(COLLECTION).count

    def close(self) -> None:
        self._client.close()
