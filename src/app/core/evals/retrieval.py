"""The free search test: how often each search method finds the study's gold passages.

No model is called. For every study question, each method is asked the question itself and each
of its sub-questions (the queries an agent would send); a gold source counts as found at k when a
chunk in the top k of any of those queries is from the source's document and covers its passage
(`covers`, the rule citation recall uses). Per question and method the run records:

- `recall@5`, `recall@10`: the share of the question's gold sources found;
- `all@10`: 1 when every gold source is found in the top 10;
- `rr@10`: 1 / the best rank at which any gold source appears (0 when none in the top 10).

runlog's summary gives each metric's mean and 95% bootstrap interval per method.
"""

import asyncio
import hashlib
import json
from collections.abc import Callable, Coroutine, Sequence
from pathlib import Path
from typing import Any

from runlog import SCHEMA_VERSION, DatasetInfo, ItemRecord, start_run
from runlog import Budget as LedgerBudget

from app.config import Settings
from app.core.corpus.store import CorpusStore
from app.core.retrieval.graph import InMemoryGraphStore, populate
from app.core.retrieval.graphrag import GraphRAG
from app.core.retrieval.index import load_hybrid
from app.core.retrieval.search import LocalCorpusSearch
from app.core.retrieval.vector import VectorIndex
from app.core.study.metrics import bootstrap_ci, covers, paired_bootstrap_ci
from app.core.study.questions import load_questions, resolve_sources
from app.schemas.corpus import SearchHit
from app.schemas.study import StudyQuestion

EXPERIMENT = "retrieval"
K = 10
Search = Callable[[str, int], Coroutine[Any, Any, list[SearchHit]]]


def methods(settings: Settings, corpus: CorpusStore) -> dict[str, Search]:
    """v1's two tools as the agents had them, then the hybrid search's stages."""
    docs, chunks = corpus.documents(), corpus.chunks()
    bm25 = LocalCorpusSearch(chunks, docs)
    graph = InMemoryGraphStore()
    populate(graph, docs, chunks)
    hashed = VectorIndex()
    hashed.upsert(chunks, docs)
    graph_v1 = GraphRAG(hashed, graph)
    hybrid, dense = load_hybrid(settings, corpus, bm25)
    graph_dense = GraphRAG(dense, graph)

    async def sync(hits: list[SearchHit]) -> list[SearchHit]:
        return hits

    return {
        "v1-bm25": bm25.search,
        "v1-graph": lambda q, k: sync(graph_v1.search(q, k)),
        "dense": lambda q, k: sync(dense.search(q, k)),
        "graph-dense": lambda q, k: sync(graph_dense.search(q, k)),
        "hybrid-fused": lambda q, k: sync(hybrid.fused(q)[:k]),
        "hybrid-reranked": hybrid.search,
    }


def score(
    question: StudyQuestion, ranked: Sequence[Sequence[SearchHit]], corpus: CorpusStore
) -> dict[str, float | int | bool | None]:
    """`ranked`: one hit list per query, best first."""
    sources = [s for s in question.sources if s.passage is not None]

    def found_at(source_index: int) -> int | None:
        s = sources[source_index]
        best = None
        for hits in ranked:
            for rank, hit in enumerate(hits[:K], start=1):
                chunk = corpus.chunk(hit.chunk_id)
                if chunk and chunk.doc_id == s.doc_id and covers(chunk.text, s.passage or ""):
                    best = rank if best is None else min(best, rank)
                    break
        return best

    ranks = [found_at(i) for i in range(len(sources))]
    n = len(sources) or 1
    first = min((r for r in ranks if r is not None), default=None)
    return {
        "recall@5": sum(r is not None and r <= 5 for r in ranks) / n,
        "recall@10": sum(r is not None for r in ranks) / n,
        "all@10": float(bool(sources) and all(r is not None for r in ranks)),
        "rr@10": 1.0 / first if first else 0.0,
    }


def run_retrieval_eval(settings: Settings, run_id: str | None = None) -> Path:
    corpus = CorpusStore(settings.corpus_dir)
    questions, problems = resolve_sources(load_questions(settings.questions_dir), corpus)
    if problems:
        raise ValueError(f"gold sources do not resolve: {problems[:3]}")
    search = methods(settings, corpus)
    files = sorted(settings.questions_dir.glob("*.jsonl"))
    digest = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()
    with start_run(
        root=settings.runs_dir,
        project="06-deep-research-agents",
        experiment=EXPERIMENT,
        run_id=run_id,
        config={
            "k": K,
            "methods": list(search),
            "dense_model": settings.dense_model,
            "reranker_model": settings.reranker_model,
            "retrieval_candidates": settings.retrieval_candidates,
            "rerank_top": settings.rerank_top,
            "rerank_min_score": settings.rerank_min_score,
            "corpus_documents": len(corpus.documents()),
            "corpus_chunks": len(corpus.chunks()),
        },
        seed=0,
        dataset=DatasetInfo(
            name="dra-questions",
            version="+".join(f.stem for f in files),
            sha256=digest,
            item_count=len(questions),
        ),
        models={},
        budget=LedgerBudget(hard_limit=0, note="search only: no model calls"),
    ) as run:
        for q in questions:
            queries = [q.question, *q.subquestions]
            for name, fn in search.items():
                ranked: list[list[SearchHit]] = [asyncio.run(fn(query, K)) for query in queries]
                run.add_item(
                    ItemRecord(
                        schema_version=SCHEMA_VERSION,
                        item_id=f"{q.id}/{q.dependency}",
                        arm=name,
                        input=q.question,
                        citations=list(dict.fromkeys(h.chunk_id for hits in ranked for h in hits)),
                        metrics=score(q, ranked, corpus),
                    )
                )
        return run.dir


BEGIN, END = "<!-- retrieval:begin -->", "<!-- retrieval:end -->"
NAMES = {
    "v1-bm25": "v1 keyword search (BM25)",
    "v1-graph": "v1 graph search (hashing vectors + graph)",
    "dense": "Dense vectors (bge-small-en-v1.5)",
    "graph-dense": "Graph search on dense vectors",
    "hybrid-fused": "Hybrid: BM25 + dense, rank fusion",
    "hybrid-reranked": "Hybrid + cross-encoder re-rank (default)",
}


def per_question(run_dir: Path) -> dict[str, dict[str, dict[str, float]]]:
    """method -> question -> metrics, from a committed run's items."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for line in (run_dir / "items.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        out.setdefault(item["arm"], {})[item["item_id"]] = item["metrics"]
    return out


def retrieval_table(run_dir: Path) -> str:
    """The EVALS.md search-test table: each method's means with 95% bootstrap intervals, then
    the default against v1's keyword search, paired by question."""
    data = per_question(run_dir)
    short = run_dir.name

    def cell(values: list[float]) -> str:
        ci = bootstrap_ci(values)
        return f"{sum(values) / len(values):.1%} [{ci.low:.1%}, {ci.high:.1%}]"

    rows = [
        "| Method | n | Recall@5 (95% CI) | Recall@10 (95% CI) | All sources in top 10 (95% CI) "
        "| MRR@10 | Run |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for method, name in NAMES.items():
        q = data[method]
        col = {k: [m[k] for m in q.values()] for k in ("recall@5", "recall@10", "all@10", "rr@10")}
        mrr = sum(col["rr@10"]) / len(col["rr@10"])
        rows.append(
            f"| {name} | {len(q)} | {cell(col['recall@5'])} | {cell(col['recall@10'])} "
            f"| {cell(col['all@10'])} | {mrr:.3f} | {short} |"
        )
    base, new = data["v1-bm25"], data["hybrid-reranked"]
    ids = sorted(new)
    for metric, label in (("recall@5", "Recall@5"), ("all@10", "All sources in top 10")):
        a = [new[i][metric] for i in ids]
        b = [base[i][metric] for i in ids]
        diff = sum(x - y for x, y in zip(a, b, strict=True)) / len(ids)
        ci = paired_bootstrap_ci(a, b)
        rows.append(
            f"| Default minus v1 keyword search: {label} | {len(ids)} paired | "
            f"{diff:+.1%} [{ci.low:+.1%}, {ci.high:+.1%}] | | | | {short} |"
        )
    return "\n".join(rows)


def embedded_table(evals_md: Path) -> str | None:
    text = evals_md.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text:
        return None
    return text.split(BEGIN, 1)[1].split(END, 1)[0].strip()
