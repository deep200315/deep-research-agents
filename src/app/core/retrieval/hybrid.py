"""Hybrid search: BM25 and dense vectors fused by reciprocal rank, then re-ranked.

1. BM25 (`LocalCorpusSearch`) and the dense index each return their top `candidates` chunks.
2. Reciprocal rank fusion: a chunk scores `sum(1 / (RRF_K + rank))` over the lists it is in, so a
   chunk both find ranks high and neither scale has to be calibrated against the other.
3. The fused top `rerank` chunks are scored by the cross-encoder on the query and the chunk (with
   its document's title) together, and the top k returned with the cross-encoder's score, leaving
   out any below `min_score` (unrelated text). Without a re-ranker the fused order and score are
   returned.
"""

from collections import defaultdict

from app.core.retrieval.dense import Reranker
from app.core.retrieval.search import LocalCorpusSearch
from app.core.retrieval.vector import VectorIndex
from app.schemas.corpus import HitSource, SearchHit

RRF_K = 60


class HybridSearch:
    def __init__(
        self,
        bm25: LocalCorpusSearch,
        vector: VectorIndex,
        reranker: Reranker | None = None,
        *,
        candidates: int = 50,
        rerank: int = 30,
        min_score: float | None = None,
    ) -> None:
        self._bm25 = bm25
        self._vector = vector
        self._reranker = reranker
        self._candidates = candidates
        self._rerank = rerank
        self._min_score = min_score

    def fused(self, query: str) -> list[SearchHit]:
        """BM25 and dense candidates in reciprocal-rank-fusion order."""
        lexical = self._bm25.hits(query, self._candidates)
        dense = self._vector.search(query, self._candidates)
        scores: dict[str, float] = defaultdict(float)
        hits: dict[str, SearchHit] = {}
        for ranked in (lexical, dense):
            for rank, hit in enumerate(ranked, start=1):
                scores[hit.chunk_id] += 1.0 / (RRF_K + rank)
                hits.setdefault(hit.chunk_id, hit)
        order = sorted(scores, key=lambda c: scores[c], reverse=True)
        return [
            hits[c].model_copy(update={"score": scores[c], "via": HitSource.SEARCH}) for c in order
        ]

    async def search(self, query: str, k: int = 5) -> list[SearchHit]:
        fused = self.fused(query)
        if self._reranker is None or not fused:
            return fused[:k]
        pool = fused[: self._rerank]
        scores = self._reranker.score(query, [f"{h.title}\n{h.text}" for h in pool])
        ranked = sorted(zip(pool, scores, strict=True), key=lambda p: p[1], reverse=True)
        if self._min_score is not None:
            ranked = [(h, s) for h, s in ranked if s >= self._min_score]
        return [h.model_copy(update={"score": s}) for h, s in ranked[:k]]
