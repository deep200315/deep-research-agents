"""The web-search interface, and its local implementation: BM25 over the corpus chunks.

A hosted web-search API needs a key the owner has not given, so `LocalCorpusSearch` is the only
implementation for now. Anything that satisfies `WebSearch` can replace it.
"""

import heapq
import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Protocol

from app.core.retrieval.embed import tokenize
from app.schemas.corpus import Chunk, DocumentRecord, HitSource, SearchHit


class WebSearch(Protocol):
    async def search(self, query: str, k: int = 5) -> list[SearchHit]: ...


class LocalCorpusSearch:
    """Okapi BM25 over each chunk's text plus its document's title."""

    def __init__(
        self,
        chunks: Iterable[Chunk],
        docs: Iterable[DocumentRecord],
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        self._docs = {d.doc_id: d for d in docs}
        self._chunks: list[Chunk] = []
        self._lengths: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, c in enumerate(chunks):
            tokens = tokenize(f"{self._docs[c.doc_id].title} {c.text}")
            self._chunks.append(c)
            self._lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self._postings[term].append((i, tf))
        self._avg_len = sum(self._lengths) / len(self._lengths) if self._lengths else 0.0
        self._k1 = k1
        self._b = b

    def _rank(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        n = len(self._chunks)
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            postings = self._postings.get(term, [])
            idf = math.log(1 + (n - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, tf in postings:
                norm = self._k1 * (1 - self._b + self._b * self._lengths[i] / self._avg_len)
                scores[i] += idf * tf * (self._k1 + 1) / (tf + norm)
        top = heapq.nlargest(max(k, 0), scores.items(), key=lambda item: item[1])
        return [(self._chunks[i], score) for i, score in top]

    def hits(self, query: str, k: int = 5) -> list[SearchHit]:
        hits = []
        for c, score in self._rank(query, k):
            doc = self._docs[c.doc_id]
            hits.append(
                SearchHit(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    title=doc.title,
                    url=doc.url,
                    text=c.text,
                    score=score,
                    via=HitSource.SEARCH,
                )
            )
        return hits

    async def search(self, query: str, k: int = 5) -> list[SearchHit]:
        return self.hits(query, k)
