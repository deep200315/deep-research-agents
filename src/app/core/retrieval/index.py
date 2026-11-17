"""Build and load the retrieval indexes from any `CorpusReader`.

`build_indexes` persists the graph (memory backend: `data_dir/graph.json`; neo4j backend: the
server). `load_toolbox` builds the in-memory Qdrant collection and the BM25 index from the chunks
at load time, and loads the graph.
"""

import time
from pathlib import Path

from app.config import Settings
from app.core.retrieval.base import CorpusReader
from app.core.retrieval.graph import GraphStore, InMemoryGraphStore, populate
from app.core.retrieval.graphrag import GraphRAG
from app.core.retrieval.hybrid import HybridSearch
from app.core.retrieval.search import LocalCorpusSearch
from app.core.retrieval.toolbox import Toolbox
from app.core.retrieval.vector import VectorIndex
from app.schemas.corpus import Frozen


class IndexStats(Frozen):
    documents: int
    chunks: int
    entities: int
    references_linked: int
    seconds: float


def graph_path(settings: Settings) -> Path:
    return settings.data_dir / "graph.json"


def build_indexes(settings: Settings, corpus: CorpusReader) -> IndexStats:
    start = time.perf_counter()
    if settings.graph_backend == "neo4j":
        from app.core.retrieval.graph_neo4j import Neo4jGraphStore

        server = Neo4jGraphStore(settings)
        try:
            populate(server, corpus.documents(), corpus.chunks())
            counts = server.counts()
        finally:
            server.close()
    else:
        memory = InMemoryGraphStore()
        populate(memory, corpus.documents(), corpus.chunks())
        memory.save(graph_path(settings))
        counts = memory.counts()
    return IndexStats(
        documents=counts.documents,
        chunks=counts.chunks,
        entities=counts.entities,
        references_linked=counts.links,
        seconds=round(time.perf_counter() - start, 3),
    )


def load_graph(settings: Settings, corpus: CorpusReader) -> GraphStore:
    """The persisted graph; with the memory backend and no `graph.json` yet, built in memory."""
    if settings.graph_backend == "neo4j":
        from app.core.retrieval.graph_neo4j import Neo4jGraphStore

        return Neo4jGraphStore(settings)
    path = graph_path(settings)
    if path.exists():
        return InMemoryGraphStore.load(path)
    memory = InMemoryGraphStore()
    populate(memory, corpus.documents(), corpus.chunks())
    return memory


def load_toolbox(settings: Settings, corpus: CorpusReader) -> Toolbox:
    docs = corpus.documents()
    chunks = corpus.chunks()
    bm25 = LocalCorpusSearch(chunks, docs)
    if settings.retrieval == "v1":
        vector = VectorIndex()
        vector.upsert(chunks, docs)
        return Toolbox(corpus, bm25, GraphRAG(vector, load_graph(settings, corpus)))
    hybrid, vector = load_hybrid(settings, corpus, bm25)
    return Toolbox(corpus, hybrid, GraphRAG(vector, load_graph(settings, corpus)))


def load_hybrid(
    settings: Settings, corpus: CorpusReader, bm25: LocalCorpusSearch | None = None
) -> tuple[HybridSearch, VectorIndex]:
    """The hybrid search and its dense index (the models download once into data/models/)."""
    from app.core.retrieval.dense import CrossEncoderReranker, FastEmbedder

    docs = corpus.documents()
    chunks = corpus.chunks()
    models = settings.data_dir / "models"
    embedder = FastEmbedder(settings.dense_model, models, settings.data_dir / "index")
    vector = VectorIndex(embedder, with_title=True)
    vector.upsert(chunks, docs)
    reranker = (
        CrossEncoderReranker(settings.reranker_model, models) if settings.reranker_model else None
    )
    hybrid = HybridSearch(
        bm25 or LocalCorpusSearch(chunks, docs),
        vector,
        reranker,
        candidates=settings.retrieval_candidates,
        rerank=settings.rerank_top,
        min_score=settings.rerank_min_score,
    )
    return hybrid, vector
