"""Interfaces between the corpus, retrieval and the agents.

`CorpusReader` is implemented by `core.corpus.store.CorpusStore`. `ResearchTools` is the whole tool
surface an agent sees; every arm (single agent, subagents, citation agent) gets the same one.
"""

from typing import Protocol

from app.schemas.corpus import Chunk, DocumentRecord, SearchHit


class CorpusReader(Protocol):
    def documents(self) -> list[DocumentRecord]: ...

    def document(self, doc_id: str) -> DocumentRecord | None: ...

    def text(self, doc_id: str) -> str: ...

    def chunks(self) -> list[Chunk]: ...

    def chunk(self, chunk_id: str) -> Chunk | None: ...


class ResearchTools(Protocol):
    async def web_search(self, query: str, k: int = 5) -> list[SearchHit]:
        """Search behind the web-search interface (local-corpus search by default)."""
        ...

    async def graph_rag(self, query: str, k: int = 5) -> list[SearchHit]:
        """Graph RAG: vector search, then expand through the entity/citation graph."""
        ...

    async def read_chunk(self, chunk_id: str) -> SearchHit | None:
        """The full text of one chunk, with provenance."""
        ...
