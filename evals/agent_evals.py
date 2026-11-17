"""Free agent/RAG evals over a finished study run, read from its items and the trace file.

No model is called. For every item it rebuilds the trajectory (every tool call and result, from
`data/traces/spans.jsonl`), writes it as markdown, and scores it:

- context_recall (RAGAS-style): share of the gold facts whose wording appears in the passages the
  agent retrieved. Low = search/reading failure.
- context_precision: share of distinct retrieved chunks from a gold document.
- answer_recall: gold facts present in the final answer (the study's fact_recall).
- faithfulness: the citation checker's supported_rate.
- tool efficiency (DeepEval step-efficiency style): tool calls, repeated identical calls, calculate
  calls on questions with no arithmetic, budget exhaustion.
- bucket: not_retrieved | retrieved_not_used | answered (wrong or partial) | correct.

Usage: python evals/agent_evals.py RUN_DIR [RUN_DIR ...]   (writes RUN_DIR/trajectories/, agent_evals.json)
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPANS = ROOT / "data/traces/spans.jsonl"


def questions() -> dict[str, dict]:
    out = {}
    for f in (ROOT / "data/study/questions").glob("*.jsonl"):
        for line in f.read_text().splitlines():
            q = json.loads(line)
            out[q["id"]] = q
    return out


def load_spans(t0: str, t1: str) -> dict[str, list[dict]]:
    by_trace: dict[str, list[dict]] = defaultdict(list)
    with SPANS.open() as fh:
        for line in fh:
            s = json.loads(line)
            if t0 <= s["start"] <= t1:
                by_trace[s["trace_id"]].append(s)
    return by_trace


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower())


def trajectory(spans: list[dict]) -> list[dict]:
    steps = []
    for s in sorted(spans, key=lambda s: s["start"]):
        a = s["attributes"]
        if s["name"].startswith("execute_tool"):
            try:
                res = json.loads(a.get("gen_ai.tool.call.result", "null"))
            except ValueError:
                res = a.get("gen_ai.tool.call.result")
            steps.append(
                {
                    "tool": a.get("gen_ai.tool.name"),
                    "args": a.get("gen_ai.tool.call.arguments"),
                    "result": res,
                    "ms": s["duration_ms"],
                }
            )
    return steps


def chunks_of(res) -> list[dict]:
    items = res if isinstance(res, list) else [res]
    return [i for i in items if isinstance(i, dict) and "chunk_id" in i]


def score(item: dict, q: dict, steps: list[dict]) -> dict:
    seen: dict[str, str] = {}
    for st in steps:
        for c in chunks_of(st["result"]):
            seen[c["chunk_id"]] = c.get("text", "")
    blob = norm(" ".join(seen.values()))
    ans = norm(item["output"] or "")
    facts = q["facts"]
    in_ctx = [any(norm(w) in blob for w in f["any_of"]) for f in facts]
    in_ans = [any(norm(w) in ans for w in f["any_of"]) for f in facts]
    gold = {s["doc_id"] for s in q["sources"]}
    docs = {cid.split("#")[0] for cid in seen}
    prec = sum(1 for cid in seen if cid.split("#")[0] in gold) / len(seen) if seen else 0.0
    calls = [(st["tool"], st["args"]) for st in steps]
    verdict = item["judge"]["verdict"]
    if verdict == "correct":
        bucket = "correct"
    elif not all(in_ctx) and sum(in_ctx) < len(facts):
        bucket = "not_retrieved" if sum(in_ctx) < len(facts) / 2 else "partly_retrieved"
    elif sum(in_ans) < sum(in_ctx):
        bucket = "retrieved_not_used"
    else:
        bucket = "answered_wrong_or_partial"
    return {
        "item_id": item["item_id"],
        "dependency": q["dependency"],
        "verdict": verdict,
        "bucket": bucket,
        "context_recall": sum(in_ctx) / len(facts),
        "context_precision": round(prec, 3),
        "answer_recall": sum(in_ans) / len(facts),
        "faithfulness": item["metrics"].get("supported_rate"),
        "gold_docs_reached": len(gold & docs) / len(gold),
        "tool_calls": len(calls),
        "repeated_calls": len(calls) - len(set(calls)),
        "calculate_calls": sum(1 for t, _ in calls if t == "calculate"),
        "budget_exhausted": item["metrics"]["budget_exhausted"],
    }


def render(item: dict, steps: list[dict], sc: dict) -> str:
    out = [f"# {item['item_id']} ({sc['dependency']}) - {sc['verdict']} - {sc['bucket']}\n"]
    out += [f"**Question:** {item['input']}\n", f"**Gold:** {item['reference']}\n"]
    out.append(f"**Judge:** {item['judge']['rationale']}\n\n## Tool calls\n")
    for i, st in enumerate(steps, 1):
        hits = chunks_of(st["result"])
        ids = ", ".join(c["chunk_id"] for c in hits) or json.dumps(st["result"])[:200]
        out.append(f"{i}. `{st['tool']}` {st['args']} ({st['ms']:.0f} ms) -> {ids}")
    out += ["\n## Answer\n", (item["output"] or f"(no answer: {item['error']})"), f"\nCitations: {item['citations']}\n"]
    return "\n".join(out)


def main(run_dir: Path) -> None:
    man = json.loads((run_dir / "manifest.json").read_text())
    qs = questions()
    items = [json.loads(line) for line in (run_dir / "items.jsonl").read_text().splitlines()]
    traces = load_spans(man["started_at"], man["ended_at"])
    roots = {}
    for tid, sp in traces.items():
        for s in sp:
            if s["name"] == "research.run":
                roots[norm(s["attributes"]["question"])] = sp
    (run_dir / "trajectories").mkdir(exist_ok=True)
    rows = []
    for it in items:
        sp = roots.get(norm(it["input"]))
        if sp is None:
            print("no trace for", it["item_id"])
            continue
        steps = trajectory(sp)
        sc = score(it, qs[it["item_id"]], steps)
        rows.append(sc)
        (run_dir / "trajectories" / f"{it['item_id']}.md").write_text(render(it, steps, sc))
    (run_dir / "agent_evals.json").write_text(json.dumps(rows, indent=1))
    n = len(rows)
    mean = lambda k: sum(r[k] for r in rows) / n  # noqa: E731
    print(run_dir.name, n, "items")
    for k in ("context_recall", "context_precision", "answer_recall", "gold_docs_reached", "tool_calls", "repeated_calls", "calculate_calls"):
        print(f"  {k:18} {mean(k):.3f}")
    buckets: dict[str, int] = defaultdict(int)
    for r in rows:
        buckets[r["bucket"]] += 1
    print("  buckets", dict(buckets))


if __name__ == "__main__":
    for d in sys.argv[1:]:
        main(Path(d))
