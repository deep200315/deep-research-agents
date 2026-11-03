"""Read access to the ingested corpus (`manifest.jsonl`, `text/`, `chunks.jsonl`), loaded lazily."""

import os
from collections import Counter
from collections.abc import Iterable
from functools import cached_property
from pathlib import Path

from pydantic import BaseModel

from app.schemas.corpus import Chunk, CorpusStats, DocumentRecord


def read_jsonl[M: BaseModel](path: Path, model: type[M]) -> list[M]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [model.model_validate_json(line) for line in lines if line.strip()]


def write_jsonl(path: Path, items: Iterable[BaseModel]) -> None:
    """Write the whole file at once, so a crash never leaves half a manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(item.model_dump_json() + "\n" for item in items), encoding="utf-8")
    os.replace(tmp, path)


def read_text(path: Path) -> str:
    """Exactly the characters written: chunk offsets index into this string."""
    return path.read_bytes().decode("utf-8") if path.exists() else ""


class CorpusStore:
    """Implements `CorpusReader`. A missing corpus reads as empty."""

    def __init__(self, corpus_dir: Path) -> None:
        self.corpus_dir = corpus_dir
        self._texts: dict[str, str] = {}

    @cached_property
    def _documents(self) -> dict[str, DocumentRecord]:
        return {r.doc_id: r for r in read_jsonl(self.corpus_dir / "manifest.jsonl", DocumentRecord)}

    @cached_property
    def _chunks(self) -> dict[str, Chunk]:
        return {c.chunk_id: c for c in read_jsonl(self.corpus_dir / "chunks.jsonl", Chunk)}

    def documents(self) -> list[DocumentRecord]:
        return list(self._documents.values())

    def document(self, doc_id: str) -> DocumentRecord | None:
        return self._documents.get(doc_id)

    def text(self, doc_id: str) -> str:
        if doc_id not in self._texts:
            record = self._documents.get(doc_id)
            self._texts[doc_id] = read_text(self.corpus_dir / record.text_path) if record else ""
        return self._texts[doc_id]

    def chunks(self) -> list[Chunk]:
        return list(self._chunks.values())

    def chunk(self, chunk_id: str) -> Chunk | None:
        return self._chunks.get(chunk_id)

    def stats(self) -> CorpusStats:
        documents = self.documents()
        return CorpusStats(
            documents=len(documents),
            chunks=len(self._chunks),
            bytes=sum(d.bytes for d in documents),
            by_publisher=dict(Counter(d.publisher for d in documents)),
        )
