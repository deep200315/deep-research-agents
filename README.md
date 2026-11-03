# Deep Research: orchestrator-worker agents over RBI and SEBI documents

A deep-research system for Indian finance and regulation, and an honest study of when a
multi-agent setup beats a single agent. A lead agent plans, runs 3–5 subagents in parallel (each
with its own context window), and a separate citation agent checks every claim against the passage
it cites before the answer is returned. A single-agent baseline gets the same tools, the same
budget and the same citation check. Both answer the same 100 questions, labelled by how much their
subtasks depend on each other, and the report shows where multi-agent wins, where it loses, and
what it costs.

> **Status.** Everything runs on this Mac with a deterministic fake LLM. The real-model study is
> ready behind a hard call cap (`DRA_HARD_LIMIT=0`) and has **not been run yet**: it needs the
> owner to pick a model and agree a call count. Numbers from fake runs test the pipeline; they are
> not findings, and none of them appear in the résumé bullet.

<!-- STATUS-NUMBERS -->

## Architecture

```
data/sources.yaml ──► corpus ingester ──► data/corpus/{raw,text}/, manifest.jsonl (URL, date, sha256)
                      (robots.txt, 1 req/3 s,          │
                       honest UA, < 1 GB)              ▼
                                             chunks.jsonl
                     ┌─────────────────────────────┼──────────────────────────────┐
                     ▼                             ▼                              ▼
          Qdrant (local mode)          entity/citation graph             BM25 local search
          hashing embeddings           in-memory | Neo4j                 (the web-search interface)
                     └──────────── Graph RAG ──────┘                              │
                                      ▼                                           ▼
                     Toolbox: graph_rag(query) · web_search(query) · read_chunk(id)
                                      │  (same tools for every arm)
          ┌───────────────────────────┴───────────────────────────┐
          ▼ multi                                                 ▼ single
   lead: plan 3–5 subtasks                                 one agent, one context:
   ├─ subagent s1 ┐                                        plans its own sub-questions,
   ├─ subagent s2 ├ asyncio.gather, own histories          compacts old tool results
   └─ subagent s3 ┘ (round 2 for gaps / dependent steps)   (history processor)
   lead: synthesise claims                                        │
          └──────────────────────► citation agent ◄───────────────┘
                                   checks each claim against its cited chunks;
                                   unsupported claims are dropped
                                         ▼
                        ResearchResult (claims, checks, usage, trace id)
                                         │
              SQLite (runs, study scores) · OTel spans → data/traces/spans.jsonl (+ Langfuse)
                                         │
                     FastAPI /api/v1 (SSE live stream) · React dashboard
```

Every model call goes through one `ModelFactory`: a PydanticAI `FunctionModel` running each
role's fake by default, or an OpenAI-compatible chat model whose HTTP transport takes one call from
the `HARD_LIMIT` ledger before sending and stops for good on 401/403/429.

<!-- DETAILS -->
