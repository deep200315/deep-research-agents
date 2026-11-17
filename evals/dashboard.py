"""Builds evals/dashboard.html: one standalone page with every number and trajectory of the A/B runs.

Reads the four run folders (items.jsonl, manifest.json), the trace file and ragas_deepeval.json.
No model is called.  Usage: python evals/dashboard.py
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import agent_evals as A

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/single-vs-multi"
VERSIONS = [
    ("base", "Baseline", "2370ce15-d0d4-4984-b2aa-00587324be3c", "Before 2026-11-17: BM25 search, old prompts"),
    ("cur", "2026-11-17", "91d6559a-2054-4b41-b35f-c2f9aa027afd", "Hybrid search, calculator, new prompt rules"),
    ("narrow", "Narrowed", "b68f2cdc-e196-445a-bed9-dcf078ad69af", "Calculator and its rules only for arithmetic questions"),
    ("revise", "Narrowed + revise", "bd41e756-4be7-4718-9d42-6c8de3bfc289", "Plus a tool-free pass that checks the draft against the passages"),
]
METRICS = ["correct", "fact_recall", "citation_precision", "citation_recall"]


def ci(values: list[float], seed: int = 0) -> list[float]:
    rnd = random.Random(seed)
    n = len(values)
    means = sorted(sum(rnd.choice(values) for _ in range(n)) / n for _ in range(2000))
    return [round(means[50], 3), round(means[1949], 3)]


def main() -> None:
    qs = A.questions()
    loaded = {}
    for key, _, run, _ in VERSIONS:
        d = RUNS / run
        man = json.loads((d / "manifest.json").read_text())
        items = {r["item_id"]: r for r in map(json.loads, (d / "items.jsonl").read_text().splitlines())}
        traces = A.load_spans(man["started_at"], man["ended_at"])
        roots = {A.norm(s["attributes"]["question"]): sp for sp in traces.values() for s in sp if s["name"] == "research.run"}
        loaded[key] = (items, roots)
    ids = sorted(loaded["revise"][0])
    versions, per_q = [], {i: {"id": i, "dep": qs[i]["dependency"], "question": qs[i]["question"], "gold": qs[i]["gold_answer"], "runs": {}} for i in ids}
    for key, label, run, desc in VERSIONS:
        items, roots = loaded[key]
        rows = []
        for i in ids:
            it = items[i]
            steps = A.trajectory(roots[A.norm(it["input"])])
            sc = A.score(it, qs[i], steps)
            rows.append(sc)
            per_q[i]["runs"][key] = {
                "verdict": it["judge"]["verdict"],
                "rationale": it["judge"]["rationale"],
                "answer": it["output"] or f"(no answer: {it['error']})",
                "bucket": sc["bucket"],
                "calls": it["n_calls"],
                "latency_s": round(it["latency_ms"] / 1000, 1),
                "steps": [
                    {"tool": s["tool"], "args": s["args"], "chunks": [c["chunk_id"] for c in A.chunks_of(s["result"])], "ms": round(s["ms"])}
                    for s in steps
                ],
            }
        agg: dict = {"key": key, "label": label, "run": run, "desc": desc, "n": len(ids), "metrics": {}, "by_dep": {}}
        for m in METRICS:
            v = [float(items[i]["metrics"][m]) for i in ids if items[i]["metrics"][m] is not None]
            agg["metrics"][m] = {"mean": round(sum(v) / len(v), 3), "ci": ci(v), "n": len(v)}
        for dep in ("independent", "partial", "strong"):
            v = [float(items[i]["metrics"]["correct"]) for i in ids if qs[i]["dependency"] == dep]
            agg["by_dep"][dep] = {"mean": round(sum(v) / len(v), 3), "n": len(v)}
        for k in ("context_recall", "context_precision", "answer_recall", "tool_calls", "repeated_calls", "calculate_calls"):
            agg[k] = round(sum(r[k] for r in rows) / len(rows), 3)
        agg["calls"] = round(sum(items[i]["n_calls"] for i in ids) / len(ids), 1)
        agg["latency_s"] = round(sum(items[i]["latency_ms"] for i in ids) / len(ids) / 1000, 1)
        agg["errors"] = sum(1 for i in ids if items[i]["error"])
        agg["buckets"] = {b: sum(1 for r in rows if r["bucket"] == b) for b in ("correct", "answered_wrong_or_partial", "retrieved_not_used", "partly_retrieved", "not_retrieved")}
        versions.append(agg)
    paired = []
    base_items = loaded["base"][0]
    for key, label, _, _ in VERSIONS[1:]:
        items = loaded[key][0]
        for ref_key, ref_label in (("base", "Baseline"),) + tuple((k, l) for k, l, _, _ in VERSIONS[1:-1] if k != key and k in ("cur",)):
            d = [float(items[i]["metrics"]["correct"]) - float(loaded[ref_key][0][i]["metrics"]["correct"]) for i in ids]
            paired.append({"a": label, "b": ref_label, "diff": round(sum(d) / len(d), 3), "ci": ci(d)})
    rd = []
    p = RUNS / VERSIONS[3][2] / "ragas_deepeval.json"
    if p.exists():
        rd = json.loads(p.read_text())
    data = {"versions": versions, "questions": [per_q[i] for i in ids], "paired": paired, "ragas_deepeval": rd, "ledger": json.loads((ROOT / "data/llm_ledger.json").read_text())["calls_used"]}
    html = (Path(__file__).parent / "dashboard.template.html").read_text().replace("__DATA__", json.dumps(data))
    out = Path(__file__).parent / "dashboard.html"
    out.write_text(html)
    print("wrote", out, len(html) // 1024, "KB")


if __name__ == "__main__":
    main()
