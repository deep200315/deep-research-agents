"""Removes RBI page text from this repository's history, at publish time (PUBLISHING.md).

The filter-repo callback is `file_info_callback.body` (a function body, not a module).
`prepare` writes the rewrite spec to a path outside the repository: the current question file (RBI
passages located, not quoted), which replaces every past version that quoted them, and the
test-fixture rewording of the commit "Test fixtures in our own words", applied to every past
version of those files. `verify` scans every blob in history for runs of 12 words that also occur
in the local RBI corpus and fails on any outside the known, allowed places.

Standard library only; run from the repository root.
"""

import argparse
import fnmatch
import json
import re
import subprocess
import sys
from pathlib import Path

QUESTIONS = "data/study/questions/part1.jsonl"
FIXTURE_COMMIT_SUBJECT = "Test fixtures in our own words"
# The files whose fixture text followed RBI's wording (52df689 also reworded their assertions).
FIXTURES = [
    "tests/test_agents_fixtures.py",
    "tests/test_agents_text.py",
    "tests/test_api.py",
    "tests/test_corpus_extract.py",
]
N = 12
# Where 12-word RBI runs are expected and allowed: document titles (metadata a citation needs),
# and our own questions and gold answers, which repeat some titles and phrasing until the next
# version of the question set rephrases them (owner decision, 2026-11-03).
ALLOWED = [
    "data/corpus/manifest.jsonl",
    "data/sources.yaml",
    QUESTIONS,
    "results/study-reports/*/report.json",
    "results/study-reports/*/report.md",
]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def fixture_pairs() -> dict[str, list[tuple[str, str]]]:
    """Each changed block of the fixture-rewording commit: (old lines, new lines) per file."""
    [commit] = git("log", "--format=%H", f"--grep={FIXTURE_COMMIT_SUBJECT}").split()
    pairs: dict[str, list[tuple[str, str]]] = {}
    path = ""
    old: list[str] = []
    new: list[str] = []

    def flush() -> None:
        if old:
            pairs.setdefault(path, []).append(("".join(old), "".join(new)))
        old.clear()
        new.clear()

    for line in git("diff", "-U0", f"{commit}^", commit, "--", *FIXTURES).splitlines():
        if line.startswith("+++ b/"):
            flush()
            path = line.removeprefix("+++ b/")
        elif line.startswith("@@"):
            flush()
        elif line.startswith("-") and not line.startswith("---"):
            old.append(line[1:] + "\n")
        elif line.startswith("+") and not line.startswith("+++"):
            new.append(line[1:] + "\n")
    flush()
    return pairs


def prepare(spec_path: Path) -> None:
    if git("status", "--porcelain").strip():
        sys.exit("the working tree must be clean")
    located = Path(QUESTIONS).read_text(encoding="utf-8")
    for line in located.splitlines():
        for source in json.loads(line)["sources"]:
            if source["doc_id"].startswith("rbi-") and source.get("passage"):
                sys.exit(f"{QUESTIONS} at HEAD still quotes an RBI passage")
    pairs = fixture_pairs()
    spec = {"questions_path": QUESTIONS, "located_questions": located, "fixture_pairs": pairs}
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    versions = git("log", "--format=%h", "--", QUESTIONS).split()
    print(f"spec: {spec_path}")
    print(f"{QUESTIONS}: {len(versions)} version(s) in history; quoted ones become HEAD's")
    for path, blocks in pairs.items():
        print(f"{path}: {len(blocks)} reworded block(s)")


def _words(text: str) -> list[str]:
    return re.sub(r"[^\w%₹.]+", " ", text.lower()).split()


def verify(corpus: Path) -> None:
    grams: set[tuple[str, ...]] = set()
    for line in (corpus / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["publisher"] == "rbi":
            words = _words((corpus / record["text_path"]).read_text(encoding="utf-8"))
            grams.update(tuple(words[i : i + N]) for i in range(len(words) - N + 1))
    if not grams:
        sys.exit(f"no RBI texts under {corpus}: run `make corpus` first")
    failures: list[str] = []
    allowed: dict[str, int] = {}
    seen: set[str] = set()
    for entry in git("rev-list", "--objects", "--all").splitlines():
        blob, _, path = entry.partition(" ")
        if not path or blob in seen or git("cat-file", "-t", blob).strip() != "blob":
            continue
        seen.add(blob)
        raw = subprocess.run(["git", "cat-file", "blob", blob], capture_output=True, check=True)
        try:
            text = raw.stdout.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if path == QUESTIONS:
            for line in text.splitlines():
                for source in json.loads(line).get("sources", []) if line.strip() else []:
                    if source.get("doc_id", "").startswith("rbi-") and source.get("passage"):
                        failures.append(f"{path} ({blob[:10]}): quotes an RBI passage")
                        break
        words = _words(text)
        hits = sum(1 for i in range(len(words) - N + 1) if tuple(words[i : i + N]) in grams)
        if not hits:
            continue
        if any(fnmatch.fnmatch(path, pattern) for pattern in ALLOWED):
            allowed[path] = allowed.get(path, 0) + hits
        else:
            failures.append(f"{path} ({blob[:10]}): {hits} run(s) of {N} RBI words")
    for path, hits in sorted(allowed.items()):
        print(f"allowed: {path}: {hits} run(s) across its versions")
    for failure in failures:
        print(f"FAIL: {failure}")
    print(f"{len(seen)} blobs scanned, {len(failures)} failure(s)")
    if failures:
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--spec", type=Path, required=True, help="spec path, outside the repository")
    v = sub.add_parser("verify")
    v.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.spec)
    else:
        verify(args.corpus)


if __name__ == "__main__":
    main()
