# Deep Research: orchestrator-worker agents over RBI and SEBI documents

A deep-research system for Indian finance and regulation, and an honest study of when a
multi-agent setup beats a single agent. A lead agent plans, runs 3–5 subagents in parallel (each
with its own context window), and a separate citation agent checks every claim against the passage
it cites before the answer is returned. A single-agent baseline gets the same tools, the same
budget and the same citation check. Both answer the same 100 questions, labelled by how much their
subtasks depend on each other, and the report shows where multi-agent wins, where it loses, and
what it costs.

> **Result.** On the 100-question study (Azure gpt-4o for every research role, DeepSeek-V4-Pro as
> judge, the same 40-request budget per answer for both arms), the orchestrator-worker system beat
> the single agent on **independent** questions, **+24 points** (35% → 59%, 95% CI +3 to +44), and
> lost on **strongly dependent** ones, **−28 points** (44% → 16%, CI −50 to −6), at **1.68×** the
> tokens. Overall the two are level: −5 points (CI −17 to +6). Details in
> [the study section](#100-question-study-azure-2026-11-03); the scorecard, eval sets, threats to
> validity and the regression gate (`make eval-gate`) are in [EVALS.md](EVALS.md).

## Architecture

```
data/sources.yaml ──► corpus ingester ──► data/corpus/{raw,text}/, manifest.jsonl (URL, date, sha256)
                      (robots.txt, 1 req/3 s,          │
                       honest UA, < 1 GB)              ▼
                                             chunks.jsonl
                     ┌─────────────────────────────┼──────────────────────────────┐
                     ▼                             ▼                              ▼
          Qdrant (local mode)          entity/citation graph             hybrid local search: BM25
          bge-small-en-v1.5 vectors    in-memory | Neo4j                 + vectors, fused, re-ranked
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

| Layer | Where | What it does |
| --- | --- | --- |
| Corpus | `core/corpus/` | Fetches each source in `data/sources.yaml`: robots.txt per host, one request per host every 3 s, an honest user agent, a 60 MB per-file and 1 GB total cap, and a refusal (never a workaround) when a bot challenge comes back. Extracts HTML/PDF text, chunks it (750–1,500 characters at paragraph/sentence ends) and writes a manifest line per document with URL, fetch time, SHA-256, size and paths. |
| Retrieval | `core/retrieval/` | Since 2026-11-17 (`DRA_RETRIEVAL=hybrid`, the default): the web-search interface (`WebSearch`, local corpus only) is a hybrid search, BM25 and `BAAI/bge-small-en-v1.5` vectors (fastembed, on the CPU; each chunk embedded with its document's title, vectors cached in `data/index/`) fused by reciprocal rank, then the top 30 re-ranked by the `Xenova/ms-marco-MiniLM-L-6-v2` cross-encoder, dropping passages it scores below -2 so unrelated text never reaches an agent; the models download once into `data/models/`. `DRA_RETRIEVAL=v1` keeps the setup the 2026-11-03 study ran: Qdrant in local mode over feature-hashing embeddings and BM25; regex entities (circular numbers, regulation titles, acronyms) in a graph of documents, chunks and entities, with REFERS_TO edges when one document cites another by number. Graph RAG = vector seeds → shared rare entities and cited documents → re-ranked hits. The graph sits behind a `GraphStore` interface: in-memory, the default and what every run here used; `Neo4jGraphStore` when `DRA_GRAPH_BACKEND=neo4j` (written, its test skipped without a server; no Neo4j server is installed, owner decision 2026-11-03). |
| Agents | `core/agents/`, `core/research_service.py` | PydanticAI agents. Multi: lead plans (clamped to 3–5 subtasks) → subagents run with `asyncio.gather`, each a separate `agent.run` with a fresh message history → the lead may run a second round for gaps or steps that needed earlier answers → the lead synthesises claims (citations to chunks not retrieved in this run are dropped) → the citation agent checks each claim against the cited chunk text. Single: one agent with the same tools and budget, a history processor that compacts tool results once seen, then the same citation check. |
| Models | `core/llm/` | One `ModelFactory`. Fake (`FunctionModel` per role) by default; `azure` or any OpenAI-compatible server otherwise. Every real HTTP request takes one call from a file ledger before it is sent (`HARD_LIMIT`, default 0), the SDK's retries are off, and the first 401/403/429 stops the provider for good. |
| Tracing | `core/tracing.py` | OpenTelemetry: a `research.run` span per answer, `lead.plan`, `subagent`, `lead.synthesize`, `citation.check`, and PydanticAI's own `invoke_agent`, `chat <model>` (with `gen_ai.usage.input_tokens`/`output_tokens`) and `execute_tool` spans, written to `data/traces/spans.jsonl`. An OTLP exporter to Langfuse switches on only when both Langfuse keys are set, given directly or read from `DRA_LANGFUSE_ENV_FILE` (the self-hosted Langfuse in `../00-observability`, `http://localhost:3000` by default); each trace is named, tagged single/multi and real/fake, and carries the question and the answer. |
| Study | `core/study/`, `core/study_service.py` | Runs both arms on the questions, scores each answer and writes `results/study/<run_id>/` (`config.json`, `answers.jsonl`, `scores.jsonl`, `report.json`, `report.md`). |
| API, UI | `api/v1/`, `web/` | FastAPI (ask, live SSE stream, runs with spans, study runs, questions, corpus, budget) and a React + TypeScript dashboard served at `/`. |

### Why PydanticAI and not LangGraph

Fan-out here is `asyncio.gather` over independent `agent.run` calls, and each call starts with its
own message history, which is exactly "subagents with their own context windows". Outputs are
Pydantic models, as the rest of the project is. `FunctionModel` gives every role a deterministic
fake, so the whole system runs and is tested without a model, and PydanticAI's built-in
OpenTelemetry spans carry token counts. LangGraph's `Send` fan-out would add a graph runtime and
state reducers without making the parallel step any simpler.

### Keeping the comparison fair

- Same corpus, same three tools, same retrieval settings.
- Same per-answer budget (requests, tool calls, tokens; `DRA_BUDGET_*`). The multi-agent arm
  splits it: the lead gets `max_rounds + 2` requests, the citation check 2, and each round's
  subagents share the rest equally. The single agent gets the whole budget minus the same citation
  share.
- Same citation agent on both arms, so the arms differ only in orchestration.
- Same judge for both arms. With Azure, the judge is a different model family from the answering
  model, so it is not grading its own model's style.
- Errors are counted, not hidden: a failed answer is scored "incorrect" and listed in `errors`.

### Questions and metrics

100 questions (`data/study/questions/part1.jsonl` RBI, `part2.jsonl` SEBI), each with a gold
decomposition, a gold answer, atomic gold facts with spelling variants, and its source passages.
SEBI passages are quoted. RBI passages are located instead of quoted (RBI's terms forbid copies): a
short paraphrase, the section, the URL, and the passage's offsets in the document's whitespace-
normalised text with a sha256, from which the words are recovered from the local corpus before a
study runs. `uv run dra study check` resolves and verifies every passage and checks every fact is
in its gold answer. Dependency labels:

- **independent**: the sub-questions can all run at once (breadth).
- **partial**: at least one sub-question needs another's answer first.
- **strong**: a chain; each step needs the previous step's answer.

Per answer: fact recall (normalised substring match, ₹/Rs./INR treated alike), a judge verdict
(correct / partial / incorrect; rule-based when the LLM is fake), citation precision and recall
against the gold passages (a cited chunk hits a gold passage when it is from the same document and
holds ≥ 60% of the passage's words), the citation agent's supported rate, tokens, cost and latency.
The report gives each arm's accuracy with a 95% bootstrap interval, the paired multi − single
accuracy difference with its interval, wins/losses/ties, and token, cost and latency ratios, for
all questions and per dependency level, plus the lists of questions where multi-agent won and lost.

### Where it stands

| What | Result | How to reproduce |
| --- | --- | --- |
| Question set | 100 questions (34 independent, 34 partial, 32 strong; 50 RBI, 50 SEBI), every passage verified in its document | `uv run dra study check` |
| Pipeline check, fake LLM | 200 answers (100 questions × 2 arms) scored and reported in 46 s on this Mac, 0 errors; a fresh clone produces the identical report | `uv run dra study run --name fake-full` |
| Azure endpoints | 2 real calls, both HTTP 200: gpt-4o (lead) and DeepSeek-V4-Pro (judge) | `DRA_LLM_PROVIDER=azure DRA_HARD_LIMIT=1 uv run dra smoke --role lead` |
| 10-question pilot, Azure | 326 real calls, all HTTP 200; `runlog validate` ok; results below | `results/single-vs-multi/a8cf7b81-687b-44e1-b910-133b97b46680/`, `results/study-reports/a8cf7b81-687b-44e1-b910-133b97b46680/` |
| 100-question study, Azure | 3,643 real calls, all HTTP 200; real calls = ledger delta; `runlog validate` ok; results below | `results/single-vs-multi/3eb86321-4c31-4204-8bd2-ccfcbb97dc1f/`, `results/study-reports/3eb86321-4c31-4204-8bd2-ccfcbb97dc1f/` |

The fake LLM picks sentences by word overlap and the fake judge counts gold facts, so its
accuracy, token and latency figures say nothing about multi- versus single-agent research; they are
deliberately left out of this README.

### 100-question study (Azure, 2026-11-03)

Run `3eb86321-4c31-4204-8bd2-ccfcbb97dc1f` (23 minutes): all 100 questions, both arms, gpt-4o for the lead, subagents, single
agent and citation checker, DeepSeek-V4-Pro as judge, the default budget of 40 requests per answer
for both arms, 4 answers at a time, at most 8 real requests in flight per deployment, payloads
logged. Accuracy is the share of answers the judge marked correct; intervals are 95% bootstrap
intervals (paired for the difference). Sources: `results/study-reports/3eb86321-4c31-4204-8bd2-ccfcbb97dc1f/report.json` and
`results/single-vs-multi/3eb86321-4c31-4204-8bd2-ccfcbb97dc1f/summary.json`.

| questions | n | single | multi | multi − single | multi won / single won / tie | tokens multi ÷ single | latency multi ÷ single |
| --- | --- | --- | --- | --- | --- | --- | --- |
| independent | 34 | 35% [21, 50] | 59% [41, 76] | **+23.5 pts [+2.9, +44.1]** | 11 / 3 / 20 | 1.67× | 1.60× |
| partial | 34 | 41% [24, 59] | 29% [15, 44] | −11.8 pts [−26.5, +2.9] | 2 / 6 / 26 | 1.92× | 1.62× |
| strong | 32 | 44% [28, 62] | 16% [3, 28] | **−28.1 pts [−50.0, −6.2]** | 3 / 12 / 17 | 1.51× | 1.34× |
| all | 100 | 40% [31, 49] | 35% [26, 45] | −5.0 pts [−17, +6] | 16 / 21 / 63 | 1.68× | 1.51× |

| | single | multi |
| --- | --- | --- |
| fact recall | 58% | 59% |
| citation precision / recall | 76% / 66% | 74% / 72% |
| claims the citation agent marked supported | 82% | 90% |
| real calls | 1,308 (agent 1,118, citation 95, judge 95) | 2,335 (lead 265, subagents 1,874, citation 98, judge 98) |
| tokens in / cached / out / reasoning | 4,935,672 / 2,497,152 / 97,614 / 0 | 8,174,576 / 3,257,856 / 248,348 / 0 |
| tokens per answer, research only (mean) | 49,478 | 83,325 |
| answer latency p50 / p95 | 19.5 s / 30.6 s | 31.3 s / 44.3 s |
| call latency p50 / p95 | 1.32 s / 3.14 s | 2.11 s / 4.67 s |
| answers that hit the request budget | 1 / 100 | 69 / 100 |
| cost | unpriced | unpriced |

Calls: ledger 328 → 3,971, so 3,643 real calls, equal to the run's real call records; all HTTP
200, no errors, no 429s, every judge reply parsed. Answers with no kept claims were not judged
(5 single, 2 multi), hence fewer judge calls than answers.

**Where multi-agent wins and loses.** It wins on breadth questions, whose parts can be researched
at once, and loses on chains, with partial dependence in between. The lead did run a second,
informed round on most chain questions (24 of 32 strong, 24 of 34 partial, 17 of 34 independent;
from the plans in the run's local `results/study/<run>/answers.jsonl`), so the loss is not a missing second round. A likely reason, not
measured separately: a chain split across subagents loses the intermediate answers that the single
agent keeps in one context, and little budget is left for the later steps (next point).

**Read with care.**
- The multi arm used up its 40-request budget on 69 of 100 answers (the single agent on 1), so at
  equal budget the orchestration is budget-bound; a larger budget for both arms may change the
  partial and strong results.
- One model family answers (gpt-4o) and one model judges (DeepSeek-V4-Pro); the judge was not
  calibrated against human grades. Fact recall, a model-free check, moves with the judge: equal
  overall, higher for multi on independent questions, lower on strong.
- 32–34 questions per dependency level: the independent and strong differences exclude zero, the
  partial and overall ones do not.
- The run read the question files as they were before RBI passages were located
  (`part1.verbatim.jsonl`, sha256 `c0aa3896…`, kept local; the manifest's dataset hash covers it
  with `part2.jsonl`); the committed `part1.jsonl` resolves to the same passages, word for word.
- Committed exports drop question, gold and answer text (RBI's terms); the full record is in
  `runs/` locally.

### 10-question pilot (not the study)

Run `a8cf7b81-687b-44e1-b910-133b97b46680`, 2026-11-03: 10 questions chosen by `--limit 10`
(4 independent, 3 partial, 3 strong; 5 RBI, 5 SEBI), both arms, gpt-4o for the lead, subagents,
single agent and citation checker, DeepSeek-V4-Pro as judge, a 24-request budget per answer, 2
answers at a time and at most 4 real requests in flight per deployment. Numbers come from
`results/study-reports/<run>/report.json` (accuracy, by dependency) and
`results/single-vs-multi/<run>/summary.json` (runlog: calls, tokens, call latency).

| arm | slice | n | accuracy (95% CI) | citation precision | citation recall |
| --- | --- | --- | --- | --- | --- |
| single | all | 10 | 50% [20, 80] | 79% | 87% |
| multi | all | 10 | 40% [10, 70] | 88% (9 answers cited) | 62% |
| single | independent | 4 | 75% [25, 100] | 92% | 100% |
| multi | independent | 4 | 75% [25, 100] | 100% | 94% |
| single | partial | 3 | 33% [0, 100] | 83% | 83% |
| multi | partial | 3 | 33% [0, 100] | 78% | 36% |
| single | strong | 3 | 33% [0, 100] | 58% | 73% |
| multi | strong | 3 | 0% [0, 0] | 80% | 44% |

Multi − single accuracy: −10 points [−40, +20] overall (multi won 1, single won 2, 7 ties);
0 on independent and partial, −33 points [−100, 0] on strong.

| | single | multi |
| --- | --- | --- |
| real calls | 131 (agent 111, citation 10, judge 10) | 195 (lead 27, subagents 150, citation 9, judge 9) |
| tokens in / cached / out / reasoning (all calls) | 490,180 / 273,536 / 10,404 / 0 | 628,815 / 245,504 / 21,128 / 0 |
| tokens per answer, research only (mean) | 49,148 | 64,179 (1.31×) |
| answer latency p50 / p95 | 20.1 s / 28.4 s | 30.1 s / 39.1 s |
| call latency p50 / p95 | 1.35 s / 3.15 s | 2.06 s / 4.54 s |
| cost | unpriced | unpriced |
| answers that hit the request budget | 0 / 10 | 6 / 10 |

Calls: ledger 2 → 328 (326 real calls, equal to the real call records); no errors, no 429s, every
judge reply parsed. One multi answer kept no claims, so it was not judged (hence 9 judge calls).

What the pilot does and does not show: with n = 10 every interval spans tens of points, so it
says nothing about which arm is better. It does show that the 24-request budget binds the
multi-agent arm (6 of 10 answers ran out, the single agent never did), so the full study should
use the default 40; and that Azure's rate-limit headroom was large (gpt-4o never below ~15M
tokens or 90k requests remaining), so the in-flight cap of 4 only added latency to the multi arm
and can be raised.

Known limits: PDF text extraction splits some words ("sett lement"), so passages and retrieval see
the split forms; one SEBI master circular is only its cover letter (its settlement chapter is a
separate document); some RBI pages glue footnote numbers onto figures, so questions avoid those
figures; hashing embeddings are lexical, not semantic (no model download); the citation agent and
the judge are only as good as the models behind them, which is what the real-model study measures.

## Run it

Ports: API **8006**, dashboard dev server **5106**.

```bash
make install
```

```bash
make corpus
```

Fetches the 73 documents in `data/sources.yaml` (about 4 minutes at one request every 3 seconds).
A second run skips what is already there.

```bash
make index
```

```bash
uv run dra ask "What is the periodicity of updating KYC for high-risk customers, and for low-risk customers?" --mode multi
```

```bash
uv run dra ask "What is the periodicity of updating KYC for high-risk customers, and for low-risk customers?" --mode single
```

```bash
uv run dra study check
```

```bash
uv run dra study run --name fake-full
```

```bash
make web-build
```

```bash
make run
```

Then open http://127.0.0.1:8006 for the dashboard (API docs at `/docs`). For dashboard development, `make web` serves
it on http://localhost:5106 with `/api` proxied to 8006.

```bash
make test lint typecheck
```

### Real models (behind the cap)

The owner's Azure AI Foundry endpoints are read only from `../.env.azure` (path:
`DRA_AZURE_ENV_FILE`), as `SecretStr`; nothing prints, logs or commits them. Each role picks a
deployment: `DRA_AZURE_LEAD`, `_SUBAGENT`, `_SINGLE`, `_CITATION`, `_JUDGE` (one of
`deepseek-v4-pro`, `gpt-4o`, `gpt-6-luna`, `gpt-6.1-sol`). The ledger in `data/llm_ledger.json` is
cumulative, so `DRA_HARD_LIMIT` is the total number of real calls ever allowed.

One call, to check the endpoint:

```bash
DRA_LLM_PROVIDER=azure DRA_HARD_LIMIT=1 uv run dra smoke --role lead
```

The 10-question pilot, as run on 2026-11-03 after the owner's yes ("up to 500"). Each answer is
capped at 24 requests, so its ceiling was 10 × (24 + 24 + 2 judge calls) = 500 calls on top of the
2 the ledger already showed; it used 326. `DRA_LOG_PAYLOADS=true` keeps redacted request and
response bodies in `runs/` (local only):

```bash
DRA_LLM_PROVIDER=azure DRA_BUDGET_REQUESTS=24 DRA_HARD_LIMIT=502 DRA_LOG_PAYLOADS=true uv run dra study run --name pilot-azure --limit 10 --concurrency 2
```

```bash
uv run dra budget
```

A self-hosted open model on vast.ai is the other path: `gpu/vastai.toml` (stage `study`) serves a
tool-calling model with vLLM inside `vllm/vllm-openai:v0.33.0`, runs the study against it and
brings back `results/gpu/`; `gpu/run_study.sh` refuses to start while `DRA_HARD_LIMIT` is 0. Load
the results here with `uv run dra study import results/gpu/study/<run_id>`. Only the owner rents.

## Corpus and site terms

73 documents: 43 RBI HTML pages from `www.rbi.org.in` (KYC, NBFC and bank credit including digital
lending, cards, NBFC scale-based regulation, payments, seven Monetary Policy Committee resolutions
and three policy statements, five Annual Report 2025-26 chapters, and since 2026-11-17 the FEMA
Overseas Investment Rules and Regulations 2022 and the Master Direction on Overseas Investment) and
30 SEBI PDFs (mutual funds, listing obligations and related-party transactions, T+1/T+0 settlement,
stock brokers, foreign portfolio investors, the Annual Report 2025-26, and since 2026-11-17 the
Master Circular for AIFs as updated on 2026-11-05). 5,551 chunks; the graph has 3,710 entities and
23 document-to-document citations. The 2026-11-03 study ran on the first 69 documents (5,242
chunks); chunk ids are per document, so adding documents leaves its citations unchanged.

- **RBI.** `rbidocs.rbi.org.in` answers every request with an F5 bot challenge, so its PDFs are not
  used. `www.rbi.org.in` serves its HTML pages to an honest client but not its robots.txt. RBI's
  Disclaimer (`www.rbi.org.in/Scripts/Disclaimer.aspx`) prohibits caching of, linking to and
  framing the site without permission. Until the owner decides, RBI copies stay local (git-ignored;
  only the manifest of URLs and hashes is committed) and RBI URLs are shown as plain text, never as
  links, in this README, the API (`link_allowed: false` on documents, hits and citations) and the
  dashboard. SEBI links stay clickable. Every question's `topic` starts with `rbi-` or `sebi-`, so a
  SEBI-only study is one filter away.
- **RBI text in this repository.** The question set locates RBI gold passages instead of quoting
  them (the verbatim file stays local). Some of our own questions and gold answers still repeat
  RBI's long instrument titles and some factual phrasing (12-word runs); the next version of the
  question set rephrases them, and this study's data stays as it ran (owner decision, 2026-11-03).
  Earlier commits (from `55ac0b3`) quoted RBI passages; [PUBLISHING.md](PUBLISHING.md) removes them
  from history right before publication, keeping a private backup bundle. The procedure was run end
  to end on a throwaway clone on 2026-11-03; the commit hashes recorded in `results/*/*/manifest.json`
  are the pre-rewrite ones, mapped in `publishing/commit-map.txt` once it has run.
- **SEBI.** robots.txt allows everything but `/js` and `/css`. The
  [Website Policy](https://www.sebi.gov.in/website-policy.html) allows reproduction after asking
  permission by email, with the source acknowledged; direct links need no permission; no framing.

## Tests

`make test` runs the Python suite (no network, no model: fakes, mock transports and temp
databases) and the dashboard's vitest suite. Highlights: subagents provably run concurrently (a
tool waits until all are in flight); each subagent's history holds only its own subtask; citations
to chunks nobody retrieved are dropped; unsupported claims are dropped but kept in `checks`; both
arms stay inside the same budget; with `HARD_LIMIT=0` nothing is sent and the ledger shows 0
calls; the smoke test spends exactly one call; Graph RAG finds a circular that amends another only
by number, which plain vector search misses; the API test drives the whole stack (corpus →
retrieval → fake agents → SQLite → SSE) through FastAPI. The Neo4j adapter's test is skipped unless
`DRA_NEO4J_URI` points at a server.

## Résumé bullet

"Ran a 100-question single- vs multi-agent study on an orchestrator-worker deep-research system
over RBI/SEBI documents (PydanticAI, 3–5 parallel subagents, a citation-checking agent, Graph RAG
over Qdrant, OpenTelemetry): multi-agent raised answer accuracy by 24 points on independent
questions (35% → 59%, 95% CI +3 to +44) but cut it by 28 points on strongly dependent ones (44% →
16%, CI −50 to −6), at 1.68× the tokens."

Every number traces to a row of the results table in [EVALS.md](EVALS.md) (run
`3eb86321-4c31-4204-8bd2-ccfcbb97dc1f`, Azure, 2026-11-03): 35% → 59% and +24 points [+3, +44]
are row A1, 44% → 16% and −28 points [−50, −6] are row A3, 1.68× the tokens is row S6. The gate
(`make eval-gate`) re-scores those rows from the committed records.

The PRD's template, "improved answer accuracy by [X]% over a single-agent baseline at [Y]x token
cost", filled literally from the `all` comparison gives **X = −12.5%** (relative; −5 points, CI −17
to +6) and **Y = 1.68**: overall the multi-agent system did not improve accuracy, so the bullet
above states the measured split instead. By dependency, the relative change is +66.7%
(independent), −28.6% (partial) and −64.3% (strong).
