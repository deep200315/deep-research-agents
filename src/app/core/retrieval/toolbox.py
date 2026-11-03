"""The research tools every agent gets: web search, Graph RAG and reading a chunk by id."""

from app.core.retrieval.base import CorpusReader
from app.core.retrieval.graphrag import GraphRAG
from app.core.retrieval.search import WebSearch
from app.schemas.corpus import HitSource, SearchHit

MAX_K = 20  # a tool call never returns more passages than this


class Toolbox:
    """Implements `ResearchTools`. The work is CPU-only and fast, so it runs inline."""

    def __init__(self, corpus: CorpusReader, search: WebSearch, graphrag: GraphRAG) -> None:
        self._corpus = corpus
        self._search = search
        self._graphrag = graphrag

    async def web_search(self, query: str, k: int = 5) -> list[SearchHit]:
        return await self._search.search(query, min(max(k, 1), MAX_K))

    async def graph_rag(self, query: str, k: int = 5) -> list[SearchHit]:
        return self._graphrag.search(query, min(max(k, 1), MAX_K))

    async def read_chunk(self, chunk_id: str) -> SearchHit | None:
        chunk = self._corpus.chunk(chunk_id)
        doc = self._corpus.document(chunk.doc_id) if chunk else None
        if chunk is None or doc is None:
            return None
        return SearchHit(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            title=doc.title,
            url=doc.url,
            text=chunk.text,
            score=1.0,
            via=HitSource.READ,
        )
