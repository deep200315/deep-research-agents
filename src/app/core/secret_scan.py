"""Finds secrets in files: the real Azure keys and endpoint hosts, and generic key patterns.

Reports file paths and the kind of finding only, never the matched text.
"""

import re
import subprocess
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict

GENERIC = {
    "private-key": re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "openai-style-key": re.compile(rb"\bsk-[A-Za-z0-9_-]{20,}"),
    "aws-access-key": re.compile(rb"\bAKIA[0-9A-Z]{16}\b"),
    "azure-host": re.compile(
        rb"[a-z0-9-]+\.(?:openai\.azure\.com|services\.ai\.azure\.com|cognitiveservices\.azure\.com)"
    ),
}
# Generated, vendored or public-document folders: large and never written by our code.
SKIP_PARTS = frozenset(
    {".git", ".venv", "node_modules", "__pycache__", ".mypy_cache", "raw", "text"}
)


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    kind: str


def env_secrets(env_file: Path) -> list[bytes]:
    """The values that must never appear anywhere: API keys and the endpoint URLs and hosts."""
    if not env_file.is_file():
        return []
    secrets: set[str] = set()
    for name, value in dotenv_values(env_file).items():
        if not value:
            continue
        if name.endswith("_API_KEY"):
            secrets.add(value)
        elif name.endswith("_BASE_URL"):
            secrets.add(value)
            if host := urlsplit(value).hostname:
                secrets.add(host)
    return sorted((s.encode() for s in secrets if len(s) >= 8), key=len, reverse=True)


def files_to_scan(root: Path, extra_dirs: Iterable[Path]) -> list[Path]:
    tracked = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True
    ).stdout.split(b"\0")
    paths = {root / p.decode() for p in tracked if p}
    for folder in extra_dirs:
        if folder.is_dir():
            paths.update(p for p in folder.rglob("*") if p.is_file())
        elif folder.is_file():
            paths.add(folder)
    return sorted(p for p in paths if p.is_file() and not SKIP_PARTS & set(p.parts))


def scan(paths: Iterable[Path], secrets: list[bytes], root: Path) -> list[Finding]:
    findings = []
    for path in paths:
        data = path.read_bytes()
        rel = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
        if any(secret in data for secret in secrets):
            findings.append(Finding(path=rel, kind="azure-env-value"))
        findings += [Finding(path=rel, kind=k) for k, rx in GENERIC.items() if rx.search(data)]
    return findings
