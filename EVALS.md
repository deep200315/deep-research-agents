# EVALS: how good is it?

The scorecard for project A (ENGINEERING.md §13). Every number below is measured, comes from a
committed run, and is re-checked by `make eval-gate` (part of `make check` and CI): the gate
re-scores the committed study from its runlog records, requires this file's results table to equal
`uv run dra eval-scorecard`, and runs an offline fixture study against fixed expected numbers.

## What "good" means here

The question this project answers, in the PRD's words: where a multi-agent setup wins, where it
loses, and what it costs in tokens, split by how much the subtasks depend on each other.

- **Primary: answer accuracy by dependency level, multi-agent vs single-agent**, with paired 95%
  intervals. Accuracy is the share of answers the judge marks *correct* against the gold answer and
  gold facts. It is the right primary metric because the claim under test is about getting answers
  right, and splitting it by dependency is the point of the study (breadth vs chains).
- **Secondary:**
  - citation precision and recall against the gold source passages: are answers grounded in the
    right places?
  - the citation agent's supported-claim rate: how much of what the agents wrote survived the check?
  - fact recall: a model-free cross-check on the judge, by substring match of the gold facts;
  - the share of answers that ran out of budget;
  - tokens and latency per answer, as multi ÷ single ratios: what the multi-agent setup costs.

Metric code exists once: `src/app/core/study/metrics.py` (fact recall, citation coverage, bootstrap
intervals, paired ratio interval) and `src/app/core/study/report.py` (accuracy, paired comparisons).
Hand-checked examples and edge cases are in `tests/test_eval_metric_edges.py`, `test_study_metrics.py`
and `test_study_report.py`.

## Eval sets

| Set | Size | Source | Licence | Version (sha256) | Built |
| --- | --- | --- | --- | --- | --- |
| Study questions | 100: 34 independent, 34 partial, 32 strong; 50 RBI, 50 SEBI | `data/study/questions/part1.jsonl` (RBI), `part2.jsonl` (SEBI), over the 69-document corpus | Our own questions and answers. SEBI passages are quoted with the source named. RBI passages are located, not quoted, per RBI's terms. | `part1` `19e203c4…` (committed, located), `part1.verbatim` `c0aa3896…` (local; what the study read), `part2` `30c454e9…`; run manifest dataset hash `380c4860…` | see below |
| Corpus | 69 documents (40 RBI HTML pages, 29 SEBI PDFs), 5,242 chunks, for the study; 73 documents and 5,551 chunks since 2026-11-17 (the search test) | `data/sources.yaml`, fetched 2026-11-03 | Not redistributed: raw and text stay local; URLs and hashes are committed | `data/corpus/manifest.jsonl` `1ea756ce…`, one sha256 per document | `make corpus` |
| Fixture set (offline gate) | 6 synthetic documents, 9 questions (3 per level) | `evals/fixtures/` | Ours, fictional regulator | `questions/fixture.jsonl` `6df2f1c2…`, `corpus/manifest.jsonl` `f977c3eb…` | Written for the gate |

How the study questions were built: written for this project from the corpus texts, one half per
publisher. Each has a gold decomposition into sub-questions, a 1–4 sentence gold answer, 2–5
atomic gold facts with accepted spellings (₹/Rs./INR, number and date formats), and a supporting
passage for every fact. Passages were cut from the document texts by script, never retyped. Each
question carries a dependency label:
- **independent:** the sub-questions can all be answered at once;
- **partial:** some need another's answer first;
- **strong:** a chain, where each step needs the previous one.

`uv run dra study check` verifies every passage against its document (RBI passages by offsets and
sha256) and that every fact appears in its gold answer; it passes. Five random questions per half
were re-read against the sources.

Leakage checks: the gold answers are never shown to the answering agents, only to the judge. 59
of the 100 questions rest only on documents issued after 2024-11-20, the date of the answering
model version (`gpt-4o-2024-11-20`), so they cannot be answered from training memory. The other
41 could be in part; a closed-book baseline would measure that (not yet measured, below).

## Baselines

- **Single-agent baseline** (the comparison every primary number makes): one agent, one context,
  with the multi-agent arm's tools (web search over the local corpus, Graph RAG, chunk reads), its
  budget (40 requests, 24 tool calls, 150,000 tokens per answer), its model and its citation check.
  The arms differ only in orchestration.
- **Fake pipeline baseline:** the deterministic fake LLM on the fixture set. It is a regression
  check of the pipeline, not a quality baseline: its numbers are fixed in
  `evals/expected/fixture_report.json`.
- Not measured yet: closed-book (no retrieval), and other model families (below).

## Results

Run `3eb86321-4c31-4204-8bd2-ccfcbb97dc1f` (`runs/single-vs-multi/…`, committed export in `results/single-vs-multi/3eb86321-4c31-4204-8bd2-ccfcbb97dc1f/`),
2026-11-03, 100 questions × 2 arms:
- **answering:** Azure `gpt-4o` (served as `gpt-4o-2024-11-20`) for lead, subagents, single agent
  and citation checker;
- **judge:** Azure `DeepSeek-V4-Pro`;
- **budget:** 40 requests per answer, both arms.

Intervals are 95% percentile bootstrap intervals (2,000 resamples, seed 0); "multi vs single" is
paired over questions. n is questions (or answers, where an arm skipped some). Generated by
`uv run dra eval-scorecard`.

<!-- scorecard:begin -->
| ID | Metric | Questions | n | Single (95% CI) | Multi (95% CI) | Multi vs single (95% CI) | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | Answer accuracy (judge: correct) | independent | 34 | 35.3% [20.6, 50.0] | 58.8% [41.2, 76.5] | +23.5 pts [+2.9, +44.1] | 3eb86321 |
| A2 | Answer accuracy (judge: correct) | partial | 34 | 41.2% [23.5, 58.8] | 29.4% [14.7, 44.1] | -11.8 pts [-26.5, +2.9] | 3eb86321 |
| A3 | Answer accuracy (judge: correct) | strong | 32 | 43.8% [28.1, 62.5] | 15.6% [3.1, 28.1] | -28.1 pts [-50.0, -6.2] | 3eb86321 |
| A4 | Answer accuracy (judge: correct) | all | 100 | 40.0% [31.0, 49.0] | 35.0% [26.0, 45.0] | -5.0 pts [-17.0, +6.0] | 3eb86321 |
| S1 | Citation precision (answers that cited) | all | 95 / 98 (93 paired) | 76.3% [70.5, 82.1] | 74.3% [68.9, 79.7] | -2.3 pts [-9.7, +4.9] | 3eb86321 |
| S2 | Citation recall | all | 100 / 100 | 65.8% [58.9, 72.4] | 71.7% [65.2, 77.8] | +5.9 pts [-2.0, +13.1] | 3eb86321 |
| S3 | Supported-claim rate (citation agent) | all | 95 / 98 (93 paired) | 82.0% [77.8, 86.4] | 89.6% [85.3, 93.5] | +8.4 pts [+2.4, +14.2] | 3eb86321 |
| S4 | Fact recall (no model) | all | 100 / 100 | 58.2% [52.1, 64.3] | 58.6% [52.2, 64.8] | +0.5 pts [-7.3, +7.9] | 3eb86321 |
| S5 | Budget exhausted (share of answers) | all | 100 / 100 | 1.0% [0.0, 3.0] | 69.0% [60.0, 78.0] | +68.0 pts [+58.0, +77.0] | 3eb86321 |
| S6 | Tokens per answer, research | all | 100 | 49,478 [44,952, 54,345] | 83,325 [78,817, 87,595] | multi / single 1.68x [1.53, 1.86] | 3eb86321 |
| S7 | Answer latency | all | 100 | 20.4 s [19.4, 21.4] | 30.8 s [29.3, 32.3] | multi / single 1.51x [1.42, 1.60] | 3eb86321 |
<!-- scorecard:end -->

Also from this run:
- **Calls:** 3,643 real calls, all HTTP 200, equal to the ledger delta (328 → 3,971; the gate
  checks this).
- **Tokens:** 13,110,248 in (5,755,008 cached), 345,962 out, 0 reasoning.
- **Cost:** unpriced, because no Azure prices are configured.
- **Model-free cross-check:** fact recall moves with the judge by level: independent 55.8% →
  71.0%, strong 59.8% → 48.2% (single → multi), from `report.json` `arms`.

The 10-question pilot (`a8cf7b81-687b-44e1-b910-133b97b46680`, 24-request budget) is superseded by
this run and kept only as a record; the gate re-scores it too.

### Search test (no model calls)

Run `20261117T122903Z-retrieval-5a6a` (`dra retrieval-eval`, committed in
[`results/retrieval/`](results/retrieval/)), 2026-11-17, on the 73-document corpus. Each of the
100 study questions is searched with the question itself and each of its sub-questions, the
queries an agent would send. A gold source is found at k when a chunk in the top k of any of those
queries is from its document and covers its passage, the rule citation recall uses. Recall is the
share of a question's sources found; "all sources" counts the questions whose every source is
found; MRR@10 is 1 / the best rank of any gold source. Intervals are 95% bootstrap intervals over
questions (2,000 resamples, seed 0), paired by question for the difference rows. The default is
what the agents get since 2026-11-17: hybrid search re-ranked by the cross-encoder, leaving out
passages it scores below -2 (calibrated the same day: every study question's best passage scores
0.33 or more, and 9 of 10 off-topic probes score below -2).

<!-- retrieval:begin -->
| Method | n | Recall@5 (95% CI) | Recall@10 (95% CI) | All sources in top 10 (95% CI) | MRR@10 | Run |
| --- | --- | --- | --- | --- | --- | --- |
| v1 keyword search (BM25) | 100 | 85.7% [81.2%, 89.6%] | 92.8% [89.5%, 95.6%] | 78.0% [70.0%, 86.0%] | 0.944 | 20261117T122903Z-retrieval-5a6a |
| v1 graph search (hashing vectors + graph) | 100 | 70.4% [64.3%, 76.5%] | 76.7% [70.4%, 82.4%] | 54.0% [44.0%, 64.0%] | 0.846 | 20261117T122903Z-retrieval-5a6a |
| Dense vectors (bge-small-en-v1.5) | 100 | 84.9% [80.0%, 89.3%] | 91.2% [87.2%, 94.5%] | 76.0% [67.0%, 84.0%] | 0.919 | 20261117T122903Z-retrieval-5a6a |
| Graph search on dense vectors | 100 | 84.7% [79.7%, 89.2%] | 91.4% [87.5%, 94.7%] | 77.0% [68.0%, 85.0%] | 0.919 | 20261117T122903Z-retrieval-5a6a |
| Hybrid: BM25 + dense, rank fusion | 100 | 88.4% [84.6%, 91.9%] | 93.5% [90.5%, 96.2%] | 79.0% [70.0%, 87.0%] | 0.968 | 20261117T122903Z-retrieval-5a6a |
| Hybrid + cross-encoder re-rank (default) | 100 | 91.2% [87.8%, 94.2%] | 96.0% [93.6%, 98.0%] | 86.0% [79.0%, 92.0%] | 0.965 | 20261117T122903Z-retrieval-5a6a |
| Default minus v1 keyword search: Recall@5 | 100 paired | +5.6% [+2.3%, +9.1%] | | | | 20261117T122903Z-retrieval-5a6a |
| Default minus v1 keyword search: All sources in top 10 | 100 paired | +8.0% [+1.0%, +16.0%] | | | | 20261117T122903Z-retrieval-5a6a |
<!-- retrieval:end -->

What it says:
- **The graph tool was the weak one.** v1's graph search found every source for 54 of 100
  questions; on dense vectors it finds 77, and the re-ranked hybrid 86.
- **Re-ranking adds most of the gain over keyword search** (79% fused, 86% re-ranked), and the
  gain is on questions whose parts depend on each other; independent ones were already found.
- **Search is not the main reason answers are wrong.** Asked with the study's own questions, even
  v1's keyword search finds every source for 78 questions, while the agents answered 40%
  (single) and 35% (multi) correctly. The answers' accuracy with the new search is not measured
  yet (below).

## Not yet measured

| What | Needs | Real calls |
| --- | --- | --- |
| **Judge calibration**: agreement (accuracy, Cohen's κ) of the DeepSeek-V4-Pro judge with human labels on a stratified subset of 60 existing answers (30 per arm, 20 per dependency level, mixed verdicts) | The owner (or a domain expert) labels the 60 answers with the same rubric; the answers, gold and verdicts already exist in `runs/` | 0 (human labels only); +60 to add a second judge on the same subset |
| Closed-book baseline: gpt-4o answers with no retrieval, judged the same way | Owner's approval | 200 (100 answers + 100 judge calls) |
| Budget sensitivity: both arms at 80 requests per answer | Owner's approval | ceiling 16,200 |
| A second answering model family (e.g. DeepSeek-V4-Pro or gpt-6.1-sol for every research role) | Owner's approval | ceiling 8,200 |
| Run-to-run variance: the same study repeated | Owner's approval | ceiling 8,200 per repeat |
| Answer accuracy with the hybrid search, the four added documents and the same-entity citing rule | A re-run of the study (100 questions x 2 arms) or a 30-question subset; the owner's approval of the call count | about 3,600 for the full study (the 2026-11-03 run used 3,643); about 1,100 for 30 questions |
| Cost per answer | Azure prices (`DRA_MODEL_PRICES`) from the owner | 0 |

## Reproduce

Offline first, with no network and no model:

```bash
make install
```

```bash
make eval-gate
```

```bash
uv run dra eval-scorecard
```

The fake study on the real corpus (fetches the corpus once, about 4 minutes, polite):

```bash
make corpus
```

```bash
make index
```

```bash
uv run dra study run --name fake-full
```

Real mode, after the owner agrees the count. This run used 3,643 calls (ceiling 100 × (40 + 40 +
2) = 8,200), 13.1M input and 0.35M output tokens, unpriced:

```bash
DRA_LLM_PROVIDER=azure DRA_HARD_LIMIT=<ledger now + 8200> DRA_LOG_PAYLOADS=true DRA_MAX_INFLIGHT=8 uv run dra study run --name full-azure --concurrency 4
```

Then `uv run runlog validate runs/single-vs-multi/<run>`,
`uv run runlog export runs/single-vs-multi/<run> results --drop-text`, and copy
`results/study/<run>/report.{json,md}` to `results/study-reports/<run>/`.

## Threats to validity

- **One uncalibrated judge.** A single model (DeepSeek-V4-Pro) grades every answer and has not been
  checked against human labels (calibration is listed above). The model-free fact recall moves the
  same way by dependency level, which supports the direction but not the size of the effect.
- **One answering model family.** Every research role is gpt-4o; another model may orchestrate
  differently.
- **The budget binds the multi-agent arm.** 69% of multi-agent answers ran out of the shared
  40-request budget, against 1% of single-agent answers (S5). The result holds at equal budget; a
  larger budget may change the partial and strong results.
- **Small n per level.** 32–34 questions per level. The independent and strong differences exclude
  zero; the partial and overall ones do not.
- **The question set was written by the project, not by independent experts.** Neither the
  questions nor the dependency labels have been reviewed by a second annotator.
- **Training memory.** 41 questions draw on documents from before the answering model's version
  date; there is no closed-book baseline yet.
- **Gold answers overlap RBI wording.** Some gold answers repeat RBI's long instrument titles and
  some factual phrasing. This doesn't bias the comparison, since both arms are graded against the
  same text, and the next question-set version rephrases them.
- **Answer length.** Multi-agent answers keep slightly more claims (3.8 vs 3.5 on average). The
  judge was told extra correct detail is fine, but a length effect has not been measured.
- **Corpus drift.** RBI pages are updated in place. The study is tied to the fetch of 2026-11-03 by
  per-document sha256.
