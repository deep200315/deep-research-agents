"""Graph RAG: vector seeds, then one hop through the entity and citation graph.

1. The vector top-k chunks are the seeds (`via=vector`, score = cosine similarity).
2. Each entity named by a seed or by the query gets an anchor score: the best seed that mentions
   it, or 1.0 when the query names it. Each entity also gets a weight from how rare it is,
   `ln(1 + N/df) / ln(1 + N)` over N documents; only the rarer ones are followed.
3. A chunk that mentions a followed entity scores `HOP * anchor * weight`; a chunk of a document
   linked by REFERS_TO (either way) to a seed's document scores `HOP * seed score`. A chunk reached
   several ways keeps its best score; ties go to the chunk closer to the query. A seed keeps the
   better of its cosine and its graph score (so the circular a query names by number ranks high).
4. Seeds and expansions (`via=graph`) are merged and the top k returned.
"""

import math

from app.core.retrieval.entities import extract_entities
from app.core.retrieval.graph import GraphStore
from app.core.retrieval.vector import VectorIndex
from app.schemas.corpus import HitSource, SearchHit

HOP = 0.9  # one hop through the graph costs 10% of the anchor's score
MIN_WEIGHT = 0.5  # entities mentioned in too many documents carry no signal
MAX_ENTITIES = 8
PER_ENTITY = 10
MAX_RELATED = 10


class GraphRAG:
    def __init__(self, vector: VectorIndex, graph: GraphStore) -> None:
        self._vector = vector
        self._graph = graph
        self._n_docs = graph.counts().documents

    def _weight(self, key: str) -> float:
        df = self._graph.entity_doc_freq(key)
        if not df:
            return 0.0
        return math.log(1 + self._n_docs / df) / math.log(1 + self._n_docs)

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        if k <= 0:
            return []
        seeds = self._vector.search(query, k)
        anchors = {e.key: 1.0 for e in extract_entities(query)}
        doc_anchors: dict[str, float] = {}
        for hit in seeds:
            for e in self._graph.entities_of(hit.chunk_id):
                anchors[e.key] = max(anchors.get(e.key, 0.0), hit.score)
            doc_anchors[hit.doc_id] = max(doc_anchors.get(hit.doc_id, 0.0), hit.score)

        scores: dict[str, float] = {}

        def offer(chunk_id: str, score: float) -> None:
            if score > scores.get(chunk_id, 0.0):
                scores[chunk_id] = score

        weights = {key: self._weight(key) for key in anchors}
        rare = sorted(
            (key for key, w in weights.items() if w >= MIN_WEIGHT),
            key=lambda key: anchors[key] * weights[key],
            reverse=True,
        )[:MAX_ENTITIES]
        for key, chunk_ids in self._graph.chunks_mentioning(rare, PER_ENTITY).items():
            for chunk_id in chunk_ids:
                offer(chunk_id, HOP * anchors[key] * weights[key])
        for doc_id, score in doc_anchors.items():
            for other in self._graph.related_documents(doc_id)[:MAX_RELATED]:
                for chunk_id in self._graph.chunks_of(other):
                    offer(chunk_id, HOP * score)

        seed_ids = {hit.chunk_id for hit in seeds}
        seeds = [
            hit.model_copy(update={"score": max(hit.score, scores.get(hit.chunk_id, 0.0))})
            for hit in seeds
        ]
        others = [chunk_id for chunk_id in scores if chunk_id not in seed_ids]
        # Cosine similarity of every candidate, to break ties and to fetch text and provenance.
        candidates = self._vector.search(query, len(others), chunk_ids=others)
        candidates.sort(key=lambda hit: scores[hit.chunk_id], reverse=True)
        expansions = [
            hit.model_copy(update={"score": scores[hit.chunk_id], "via": HitSource.GRAPH})
            for hit in candidates
        ]
        return sorted(seeds + expansions, key=lambda hit: hit.score, reverse=True)[:k]
