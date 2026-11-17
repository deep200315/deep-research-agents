"""Copies the trajectories of the real-model study runs into another trace file, so the Portfolio
Lab's copy of project A can show them (the Lab keeps its own data/traces/spans.jsonl).

Long attributes (the full message history, tool schemas) are cut; tool arguments and results stay.
Traces already in the destination are skipped.   Usage:
  python evals/export_study_traces.py ../12-portfolio-lab/.lab/data/a/data/traces/spans.jsonl
"""

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUT = 12_000


def main(dest: Path) -> None:
    db = sqlite3.connect(ROOT / "data/dra.db")
    rows = db.execute(
        "select r.result from research_runs r join study_runs s on s.run_id = r.study_run_id "
        "where s.fake = 0"
    ).fetchall()
    wanted = {json.loads(r[0]).get("trace_id") for r in rows} - {None}
    have: set[str] = set()
    if dest.exists():
        with dest.open() as f:
            have = {json.loads(line)["trace_id"] for line in f if line.strip()}
    dest.parent.mkdir(parents=True, exist_ok=True)
    added = 0
    with (ROOT / "data/traces/spans.jsonl").open() as src, dest.open("a") as out:
        for line in src:
            span = json.loads(line)
            tid = span["trace_id"]
            if tid not in wanted or tid in have:
                continue
            for k, v in span["attributes"].items():
                if isinstance(v, str) and len(v) > CUT:
                    span["attributes"][k] = v[:CUT] + " …(cut)"
            out.write(json.dumps(span) + "\n")
            added += 1
    print(f"{len(wanted - have)} traces, {added} spans written to {dest}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
