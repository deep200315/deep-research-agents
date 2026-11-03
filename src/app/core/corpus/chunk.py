"""Split a document's text into chunks of about 750-1500 characters, at paragraph boundaries where
possible, then sentences, then spaces. No overlap; `text == doc_text[start:end]`.

Paragraphs are first cut into pieces of at most half the chunk size and then packed greedily, so
every chunk but the last is about half the maximum or longer."""

import re
from collections.abc import Iterator

from app.schemas.corpus import Chunk

MAX_CHARS = 1500
_LINE = re.compile(r"\S(?:[^\n]*\S)?")  # one paragraph, without its surrounding spaces
_SENTENCE_END = re.compile(r"[.!?;:](?=\s)")


def chunk_text(doc_id: str, text: str, *, max_chars: int = MAX_CHARS) -> list[Chunk]:
    spans: list[tuple[int, int]] = []
    start = end = -1
    for piece_start, piece_end in _pieces(text, max_chars // 2):
        if start >= 0 and piece_end - start > max_chars:
            spans.append((start, end))
            start = -1
        if start < 0:
            start = piece_start
        end = piece_end
    if start >= 0:
        spans.append((start, end))
    return [
        Chunk(chunk_id=f"{doc_id}#{i:04d}", doc_id=doc_id, ord=i, text=text[s:e], start=s, end=e)
        for i, (s, e) in enumerate(spans)
    ]


def _pieces(text: str, max_chars: int) -> Iterator[tuple[int, int]]:
    """Paragraph spans; paragraphs longer than `max_chars` are cut at sentence ends or spaces."""
    for match in _LINE.finditer(text):
        start, end = match.span()
        while end - start > max_chars:
            window = text[start : start + max_chars]
            ends = [m.end() for m in _SENTENCE_END.finditer(window)]
            cut = ends[-1] if ends and ends[-1] > max_chars // 2 else window.rfind(" ")
            if cut <= 0:
                cut = max_chars
            yield start, start + len(window[:cut].rstrip())
            start += cut
            while text[start].isspace():
                start += 1
        yield start, end
